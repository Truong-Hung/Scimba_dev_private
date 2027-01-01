"""DSGNAR: Doubly-Sketched Gauss-Newton with Adaptive Ratio steps.

Webb, Jerad, Cartis, arXiv:2607.02194. A trust-region Levenberg-Marquardt
method on the core ``B = S_L J S_R^T`` (CountSketch left, SRCT right).
"""

from __future__ import annotations

import copy
import warnings
from typing import Any, Callable, Iterator

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import SAMPLE_TYPE
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import Evaluator
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    COMBINE_FUNCTION_TYPE,
    PARTITION_FUNCTION_TYPE,
    default_combine,
    default_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    ProjectorLosses,
    ScimbaMSE,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractPhysicInformedGradientDescent,
    _frozen_precomputed,
    _mse_row_scale,
    scaled_system,
)

NDARRAY_TYPE = scimba.xp.ndarray

# An SRCT is fully described by (signs, permutation, kept indices).
SRCT_TYPE = tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]


def _make_srct(
    key: NDARRAY_TYPE,
    n_params: int,
    parameter_sketch: int,
    dtype: Any = scimba.xp.float64,
) -> SRCT_TYPE:
    """Draw a Subsampled Randomized Cosine Transform over the parameters."""
    k_signs, k_perm, k_idx = scimba.random.split(key, 3)
    signs = scimba.random.choice(
        k_signs, scimba.xp.array([-1.0, 1.0], dtype=dtype), shape=(n_params,)
    )
    perm = scimba.random.permutation(k_perm, n_params)
    indices = scimba.random.choice(
        k_idx, n_params, shape=(parameter_sketch,), replace=False
    )
    return signs, perm, indices


def _dct2_ortho(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Orthonormal DCT-II along the last axis, by one real FFT (Makhoul, 1980)."""
    n = x.shape[-1]
    v = scimba.xp.concatenate(
        [x[..., ::2], scimba.xp.flip(x[..., 1::2], axis=-1)], axis=-1
    )
    half = scimba.xp.fft.rfft(v, axis=-1)  # V_k for k = 0 .. n // 2
    re, im = scimba.xp.real(half), scimba.xp.imag(half)
    k_lo = scimba.xp.arange(n // 2 + 1)
    k_hi = scimba.xp.arange(n // 2 + 1, n)
    angle_lo = scimba.xp.pi * k_lo / (2 * n)
    angle_hi = scimba.xp.pi * k_hi / (2 * n)
    # X_k = 2 Re(exp(-i angle_k) V_k), and V_k = conj(V_{n-k}) above n / 2,
    # where n - k runs over (n-1)//2 .. 1: a reversed slice.
    re_hi = scimba.xp.flip(re[..., 1 : (n - 1) // 2 + 1], axis=-1)
    im_hi = scimba.xp.flip(im[..., 1 : (n - 1) // 2 + 1], axis=-1)
    low = re * scimba.xp.cos(angle_lo) + im * scimba.xp.sin(angle_lo)
    high = re_hi * scimba.xp.cos(angle_hi) - im_hi * scimba.xp.sin(angle_hi)
    out = 2.0 * scimba.xp.concatenate([low, high], axis=-1)
    k = scimba.xp.arange(n)
    return out * scimba.xp.where(
        k == 0, scimba.xp.sqrt(1.0 / (4 * n)), scimba.xp.sqrt(1.0 / (2 * n))
    )


def _apply_srct(mat: NDARRAY_TYPE, srct: SRCT_TYPE) -> NDARRAY_TYPE:
    """Apply the right sketch to a matrix: signs -> permute -> DCT -> subsample."""
    signs, perm, indices = srct
    mat = mat * signs[None, :]
    mat = mat[:, perm]
    return _dct2_ortho(mat)[:, indices]


def _lift_update(y: NDARRAY_TYPE, srct: SRCT_TYPE, n_params: int) -> NDARRAY_TYPE:
    """Apply the adjoint right sketch: from sketch space back to parameters."""
    signs, perm, indices = srct
    v = scimba.at(scimba.xp.zeros((n_params,), dtype=y.dtype))[indices].set(y)
    v = scimba.scipy.fft.idct(v, type=2, norm="ortho")
    v_full = scimba.at(scimba.xp.zeros_like(v))[perm].set(v)
    return v_full * signs


def _count_sketch(
    jac: NDARRAY_TYPE,
    res: NDARRAY_TYPE,
    residual_sketch: int,
    n_hashes: int,
    key: NDARRAY_TYPE,
    row_scale: NDARRAY_TYPE | None = None,
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """Apply the left sketch, compressing residual rows into buckets."""
    n_rows = jac.shape[0]

    def _draw(h_key):
        k_s, k_b = scimba.random.split(h_key)
        signs = scimba.random.rademacher(k_s, shape=(n_rows,), dtype=jac.dtype)
        buckets = scimba.random.randint(
            k_b, shape=(n_rows,), minval=0, maxval=residual_sketch
        )
        return signs, buckets

    signs, buckets = scimba.vmap(_draw)(scimba.random.split(key, n_hashes))
    signed = signs * (1.0 / scimba.xp.sqrt(n_hashes))
    if row_scale is not None:
        signed = signed * row_scale[None, :]
    buckets = buckets.reshape(-1)
    sketched_jac = scimba.ops.segment_sum(
        (signed[:, :, None] * jac[None]).reshape(-1, jac.shape[1]),
        buckets,
        residual_sketch,
    )
    sketched_res = scimba.ops.segment_sum(
        (signed * res[None]).reshape(-1), buckets, residual_sketch
    )
    return sketched_jac, sketched_res


def _ratio(num: NDARRAY_TYPE, denom: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``num / denom``, zero where ``num`` is zero."""
    zero = num == 0.0
    return scimba.xp.where(zero, 0.0, num / scimba.xp.where(zero, 1.0, denom))


def _solve_secular(
    sing_vals: NDARRAY_TYPE,
    grad: NDARRAY_TYPE,
    target_radii: NDARRAY_TYPE,
    n_iters: int,
) -> NDARRAY_TYPE:
    """Find the LM regularizers lambda_i putting the step on each radius."""
    finfo = scimba.xp.finfo(sing_vals.dtype)
    sing_vals_sq = scimba.xp.square(sing_vals)
    lam = scimba.xp.zeros_like(target_radii)

    def _newton(_, lam):
        denom = sing_vals_sq[None, :] + lam[:, None]
        p = _ratio(grad[None, :], denom)
        p_norm = scimba.xp.linalg.norm(p, axis=1)
        phi = p_norm - target_radii
        d_phi = -scimba.xp.sum(scimba.xp.square(p) / (denom + finfo.tiny), axis=1) / (
            p_norm + finfo.tiny
        )
        return scimba.xp.maximum(lam - phi / (d_phi + finfo.tiny), 0.0)

    # A loop, not an unrolled graph.
    return scimba.lax.fori_loop(0, n_iters, _newton, lam)


def _core_decomposition(
    core: NDARRAY_TYPE, res_sketch: NDARRAY_TYPE, solver: str
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
    """``S``, ``V^T`` and ``S U^T r`` from the core ``B``."""
    if solver == "svd":
        u, sing_vals, right_vecs = scimba.xp.linalg.svd(core, full_matrices=False)
        return sing_vals, right_vecs, sing_vals * (u.T @ res_sketch)

    n_rows, n_cols = core.shape
    by_cols = n_rows >= n_cols
    gram = core.T @ core if by_cols else core @ core.T
    eigvals, vecs = scimba.xp.linalg.eigh(gram)
    eigvals, vecs = eigvals[::-1], vecs[:, ::-1]
    finfo = scimba.xp.finfo(eigvals.dtype)
    alive = eigvals > max(n_rows, n_cols) * finfo.eps * eigvals[0]
    sing_vals = scimba.xp.where(
        alive, scimba.xp.sqrt(scimba.xp.where(alive, eigvals, 1.0)), 0.0
    )
    if by_cols:
        # B = U S V^T: V are the eigenvectors, S U^T r = V^T B^T r
        right_vecs = vecs.T
        grad = scimba.xp.where(alive, vecs.T @ (core.T @ res_sketch), 0.0)
    else:
        # U are the eigenvectors, V^T = S^-1 U^T B
        inv = scimba.xp.where(alive, 1.0 / scimba.xp.where(alive, sing_vals, 1.0), 0.0)
        right_vecs = inv[:, None] * (vecs.T @ core)
        grad = sing_vals * (vecs.T @ res_sketch)
    return sing_vals, right_vecs, grad


def _step_and_pred(
    sing_vals: NDARRAY_TYPE,
    right_vecs: NDARRAY_TYPE,
    grad: NDARRAY_TYPE,
    lam: NDARRAY_TYPE,
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """Read one LM step and its predicted decrease off the core's SVD."""
    denom = scimba.xp.square(sing_vals) + lam
    step = -(right_vecs.T @ _ratio(grad, denom))
    pred = scimba.xp.sum(
        _ratio(
            scimba.xp.square(grad) * (scimba.xp.square(sing_vals) + 2.0 * lam), denom**2
        )
    )
    return step, pred


def _pchip(x: NDARRAY_TYPE, y: NDARRAY_TYPE, xq: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Interpolate with a monotonicity-preserving cubic (Fritsch-Carlson)."""
    finfo = scimba.xp.finfo(x.dtype)
    hk = x[1:] - x[:-1]
    dk = (y[1:] - y[:-1]) / (hk + finfo.tiny)

    def _slope(d1, d2, h1, h2):
        w1, w2 = 2.0 * h2 + h1, h2 + 2.0 * h1
        mono = (scimba.xp.sign(d1) * scimba.xp.sign(d2)) > 0
        val = (w1 + w2) / (w1 / (d1 + finfo.tiny) + w2 / (d2 + finfo.tiny))
        return scimba.xp.where(mono, val, 0.0)

    def _boundary(d_e, d_n, h_e, h_n):
        val = ((2.0 * h_e + h_n) * d_e - h_e * d_n) / (h_e + h_n)
        return scimba.xp.where(scimba.xp.sign(val) == scimba.xp.sign(d_e), val, 0.0)

    d_mid = scimba.vmap(_slope)(dk[:-1], dk[1:], hk[:-1], hk[1:])
    m_s = _boundary(dk[0], dk[1], hk[0], hk[1])
    m_e = _boundary(dk[-1], dk[-2], hk[-1], hk[-2])
    derivs = scimba.xp.concatenate(
        [scimba.xp.atleast_1d(m_s), d_mid, scimba.xp.atleast_1d(m_e)]
    )

    idx = scimba.xp.clip(scimba.xp.searchsorted(x, xq) - 1, 0, x.shape[0] - 2)
    h = x[idx + 1] - x[idx]
    t = (xq - x[idx]) / (h + finfo.tiny)
    t2, t3 = t * t, t * t * t
    y0, y1 = y[idx], y[idx + 1]
    m0, m1 = derivs[idx], derivs[idx + 1]

    return (
        (2 * t3 - 3 * t2 + 1) * y0
        + (t3 - 2 * t2 + t) * h * m0
        + (-2 * t3 + 3 * t2) * y1
        + (t3 - t2) * h * m1
    )


class DSGNAROptimizer(AbstractPhysicInformedGradientDescent):
    """Doubly-Sketched Gauss-Newton with Adaptive Ratio steps.

    Uses none of the inherited Gram or line search machinery. The defaults
    are the reference's ``RunConfig``; override the sketch sizes for small PINNs.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        residual_sketch (int): rows of the CountSketch, i.e. how many buckets
            the residual rows are compressed into. Defaults to 2000.
        parameter_sketch (int): columns kept by the SRCT. Silently clamped to
            ``n_theta``. Defaults to 2000.
        n_hashes (int): hash functions summed in the CountSketch. Defaults to 4.
        batch_size (int): macro-batch size of the Jacobian scan (bounds the
            memory). Defaults to 1024.
        probe_batch_size (int): batch size for probe evaluation. Defaults to 128.
        n_probes (int): candidate radii evaluated per step. Defaults to 24.
        window_scale (float): the probe window spans ``[r/scale, r*scale]``.
            Defaults to 3.0.
        min_radius (float): lower bound on the radius. Defaults to 1e-8.
        max_radius (float): upper bound on the radius. Defaults to 1e3.
        pchip_grid (int): fine-grid size for the crossing search. Defaults to 512.
        newton_iters (int): Newton iterations for the secular equation
            (no convergence test). Defaults to 80.
        initial_radius (float): the starting trust-region radius. Defaults to 1.0.
        target_rho (float): the reduction ratio the radius search aims at.
            Defaults to 0.075.
        auto_adjust (bool): rebalance the loss weights every step via
            ``ProjectorLosses.reweight``. Defaults to True.
        alpha (float): the reweighting exponent. Defaults to 0.05.
        solver (str): ``"gram"`` (default, float64 only) or ``"svd"``; see
            ``_core_decomposition``.
        seed (int): seeds the optimizer's own PRNG key. Defaults to 0.
        key (NDARRAY_TYPE): the PRNG key itself, overriding ``seed``.

    Raises:
        NotImplementedError: when intermediate values.

    Note:
        The reference's ``sub_batch_size`` has no analogue here.
    """

    lhs_rhs_function: Callable
    weights: dict[str, NDARRAY_TYPE]
    radius: NDARRAY_TYPE
    rho: NDARRAY_TYPE
    lam: NDARRAY_TYPE
    target_rho: NDARRAY_TYPE
    key: NDARRAY_TYPE
    residual_sketch: int
    parameter_sketch: int
    n_hashes: int
    batch_size: int
    probe_batch_size: int
    n_probes: int
    window_scale: float
    min_radius: float
    max_radius: float
    pchip_grid: int
    newton_iters: int
    auto_adjust: bool
    alpha: float
    solver: str

    def __init__(
        self,
        space: AbstractApproxSpace,
        losses_function: Callable,
        evaluator: Evaluator,
        losses: ProjectorLosses,
        partition: PARTITION_FUNCTION_TYPE = default_partition,
        combine: COMBINE_FUNCTION_TYPE = default_combine,
        **kwargs,
    ):
        super().__init__(
            space, losses_function, evaluator, losses, partition, combine, **kwargs
        )

        # The unweighted lhs/rhs assembly; DSGNAR applies its own traced weights.
        self.lhs_rhs_function = kwargs["lhs_rhs_function"]

        # Gauss-Newton: quadratic losses only.
        assert all(
            isinstance(loss, ScimbaMSE)
            for label_losses in self.losses.losses.values()
            for loss in label_losses
        ), "DSGNAR is a Gauss-Newton method: it requires ScimbaMSE losses."

        self.residual_sketch = int(kwargs.get("residual_sketch", 2000))
        # Clamped to n_theta (the SRCT subsamples without replacement).
        parameter_sketch = int(kwargs.get("parameter_sketch", 2000))
        if parameter_sketch > self.n_theta:
            warnings.warn(
                f"parameter_sketch={parameter_sketch} exceeds the number of "
                f"parameters ({self.n_theta}); clamping to {self.n_theta}. "
                "The DSGNAR defaults are tuned for much larger networks.",
                stacklevel=2,
            )
            parameter_sketch = self.n_theta
        self.parameter_sketch = parameter_sketch
        self.n_hashes = int(kwargs.get("n_hashes", 4))
        self.batch_size = int(kwargs.get("batch_size", 1024))
        self.probe_batch_size = int(kwargs.get("probe_batch_size", 128))
        self.n_probes = int(kwargs.get("n_probes", 24))
        self.window_scale = float(kwargs.get("window_scale", 3.0))
        self.min_radius = float(kwargs.get("min_radius", 1e-8))
        self.max_radius = float(kwargs.get("max_radius", 1e3))
        self.pchip_grid = int(kwargs.get("pchip_grid", 512))
        self.newton_iters = int(kwargs.get("newton_iters", 80))
        self.auto_adjust = bool(kwargs.get("auto_adjust", True))
        self.alpha = float(kwargs.get("alpha", 0.05))
        self.solver = kwargs.get("solver", "gram")
        assert self.solver in ("svd", "gram"), (
            f"solver must be 'svd' or 'gram', got {self.solver!r}"
        )

        self.radius = scimba.xp.asarray(float(kwargs.get("initial_radius", 1.0)))
        self.rho = scimba.xp.asarray(1.0)
        self.lam = scimba.xp.asarray(1.0)
        self.target_rho = scimba.xp.asarray(float(kwargs.get("target_rho", 0.075)))
        self.key = kwargs.get("key", scimba.random.key(int(kwargs.get("seed", 0))))

        # The live (traced) loss weights; `self.losses` is only a template.
        self.weights = {
            label: self.losses.get_weights(label) for label in self.losses.losses
        }

        # TODO(intermediate-values): no per-chunk intermediate-values term yet.
        int_values_shapes = space.get_intermediate_values_shapes()
        if len(int_values_shapes) > 0:
            raise NotImplementedError(
                "DSGNAR does not yet support intermediate values."
            )

    def _live_losses(self) -> ProjectorLosses:
        """The losses carrying the *current* (traced) weights."""
        return self.losses.set_weights(self.weights)

    def _residual_scale(self, label: str, n_colloc: int, size: int) -> NDARRAY_TYPE:
        """Per-component factor making ``||scale * r||^2`` this label's loss."""
        return _mse_row_scale(self.weights[label], n_colloc, size)

    def _iter_labels(self) -> Iterator[tuple[str, bool]]:
        # Yield every residual label and whether it is a data residual.
        for label in self.evaluator.physical_model.physical_residuals:
            yield label, False
        for label in self.evaluator.physical_model.data_residuals:
            yield label, True

    def _label_parts(
        self,
        label: str,
        is_data: bool,
        sample_dict: SAMPLE_TYPE,
        precomputed: dict | None = None,
    ) -> tuple[tuple[NDARRAY_TYPE, ...], Callable, int, int]:
        """Split one label's sample into the pieces the scan needs."""
        if is_data:
            # the data residual's target rides in the last slot
            args = sample_dict[label][:-1]
            fused = self.evaluator._value_and_jactheta_data_residuals[label]
            size = self.evaluator.physical_model.data_residuals[label].size
            n_colloc = sample_dict[label][0].shape[0]
        else:
            args = sample_dict[label]
            fused = self.evaluator.value_and_jactheta_function(label, precomputed)
            size = self.evaluator.physical_model.physical_residuals[label].size
            n_colloc = 1 if len(args) == 0 else args[0].shape[0]
        return args, fused, n_colloc, size

    def _label_rhs(
        self, label: str, is_data: bool, sample_dict: SAMPLE_TYPE
    ) -> NDARRAY_TYPE:
        # The target values of one label, for the whole sample.
        if is_data:
            return sample_dict[label][-1]
        return self.evaluator.evaluate_rhs_physical_residual(label, *sample_dict[label])

    def _kernel_sketch(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        label: str,
        is_data: bool,
        srct: SRCT_TYPE | None,
        key: NDARRAY_TYPE,
        precomputed: dict | None = None,
        srct_per_chunk: bool = True,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Accumulate one label's doubly-sketched system over macro-batches."""
        args, fused, n_colloc, size = self._label_parts(
            label, is_data, sample_dict, precomputed
        )
        rhs = self._label_rhs(label, is_data, sample_dict)
        scale = self._residual_scale(label, n_colloc, size)
        # Intermediate values are unbatched: closed over, not chunked.
        int_values = space.get_intermediate_values()

        # The chunk shrinks to the sample when it has fewer points.
        chunk = min(self.batch_size, n_colloc)
        assert n_colloc % chunk == 0, (
            f"label {label!r}: n_colloc ({n_colloc}) must be divisible by "
            f"batch_size ({chunk})"
        )
        n_chunks = n_colloc // chunk

        def _reshape(arr):
            return arr.reshape(n_chunks, chunk, *arr.shape[1:])

        batched_args = tuple(_reshape(a) for a in args)
        batched_rhs = _reshape(scimba.xp.broadcast_to(rhs, (n_colloc, size)))

        dtype = scimba.xp.zeros(()).dtype
        per_chunk = srct is not None and srct_per_chunk
        init = (
            scimba.xp.zeros(
                (
                    self.residual_sketch,
                    self.parameter_sketch if per_chunk else self.n_theta,
                ),
                dtype,
            ),
            scimba.xp.zeros((self.residual_sketch,), dtype),
            key,
        )
        # The rows' loss scale, folded into the CountSketch signs.
        row_scale = scimba.xp.tile(scale, chunk)

        def _body(carry, batch):
            jac_acc, res_acc, step_key = carry
            chunk_args, chunk_rhs = batch
            step_key, sketch_key = scimba.random.split(step_key)

            lhs, jac = fused(space, *(tuple(chunk_args) + int_values))
            rows = jac.reshape(chunk * size, self.n_theta)
            res = (lhs.reshape(chunk, size) - chunk_rhs).reshape(-1)
            if per_chunk:
                rows = _apply_srct(rows, srct)

            d_jac, d_res = _count_sketch(
                rows,
                res,
                self.residual_sketch,
                self.n_hashes,
                sketch_key,
                row_scale=row_scale,
            )
            return (jac_acc + d_jac, res_acc + d_res, step_key), None

        (sketched_jac, sketched_res, _), _ = scimba.lax.scan(
            _body, init, (batched_args, batched_rhs)
        )
        return sketched_jac, sketched_res

    def _sketch_system(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        srct: SRCT_TYPE | None,
        key: NDARRAY_TYPE,
        precomputed: dict | None = None,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Assemble the whole doubly-sketched Gauss-Newton system."""
        n_rows = 0
        for label, is_data in self._iter_labels():
            _, _, n_colloc, size = self._label_parts(label, is_data, sample_dict)
            n_rows += n_colloc * size
        srct_per_chunk = n_rows < self.residual_sketch

        core = res = None
        for label, is_data in self._iter_labels():
            key, label_key = scimba.random.split(key)
            d_core, d_res = self._kernel_sketch(
                space,
                sample_dict,
                label,
                is_data,
                srct,
                label_key,
                precomputed,
                srct_per_chunk,
            )
            core = d_core if core is None else core + d_core
            res = d_res if res is None else res + d_res

        if srct is not None and not srct_per_chunk:
            core = _apply_srct(core, srct)
        return core, res

    def _unsketched_system(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        precomputed: dict | None = None,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """The same system, assembled densely and without either sketch.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.
            precomputed: unused (``scaled_system`` computes the frozen values).

        Returns:
            ``(A, b)`` scaled by the live weights.
        """
        del precomputed
        return scaled_system(self, space, sample_dict, losses=self._live_losses())

    def _eval_at_steps(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        steps: NDARRAY_TYPE,
        live_losses: ProjectorLosses,
    ) -> NDARRAY_TYPE:
        """Evaluate the true total loss at each candidate step."""
        active_params, frozen_params = self.partition(space)
        theta, unravel = scimba.ravel(active_params)

        def _one(step):
            trial = self.combine(unravel(theta + step), frozen_params)
            return live_losses(self.lhs_rhs_function(trial, sample_dict))["total"]

        n_probes = steps.shape[0]
        chunk = min(self.probe_batch_size, n_probes)
        if n_probes % chunk != 0:
            return scimba.lax.map(_one, steps)

        chunked = steps.reshape(n_probes // chunk, chunk, steps.shape[-1])
        return scimba.lax.map(scimba.vmap(_one), chunked).reshape(n_probes)

    def _with_state(
        self,
        radius: NDARRAY_TYPE,
        rho: NDARRAY_TYPE,
        lam: NDARRAY_TYPE,
        weights: dict[str, NDARRAY_TYPE],
        key: NDARRAY_TYPE,
    ) -> DSGNAROptimizer:
        """A copy of self carrying new trust-region state."""
        # Fields replaced by name on a copy.
        new = copy.copy(self)
        new.radius, new.rho, new.lam = radius, rho, lam
        new.weights, new.key = weights, key
        return new

    def update(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> tuple[Any, AbstractApproxSpace, DSGNAROptimizer]:
        """Apply one DSGNAR step.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.

        Returns:
            the (losses, new approximation space, new optimizer).
        """
        active_params, frozen_params = self.partition(space)
        theta, unravel = scimba.ravel(active_params)
        finfo = scimba.xp.finfo(theta.dtype)
        live_losses = self._live_losses()

        key, subkey = scimba.random.split(self.key)
        subkey, srct_key = scimba.random.split(subkey)
        # A full-width SRCT is only a rotation: skipped.
        srct = (
            None
            if self.parameter_sketch == self.n_theta
            else _make_srct(srct_key, self.n_theta, self.parameter_sketch, theta.dtype)
        )

        # 1. the doubly-sketched core, and the loss it is a model of
        # The residuals read the same frozen pre-computed values as the loss.
        precomputed = _frozen_precomputed(
            self.evaluator.physical_model, space, sample_dict
        )
        core, res_sketch = self._sketch_system(
            space, sample_dict, srct, subkey, precomputed
        )
        cur_losses = live_losses(self.lhs_rhs_function(space, sample_dict))
        current_loss = cur_losses["total"]

        # 2. one decomposition; every candidate step is read off it
        sing_vals, right_vecs, grad = _core_decomposition(core, res_sketch, self.solver)

        # 3. probe a geometric window of radii around the current one
        cur_radius = scimba.xp.clip(self.radius, self.min_radius, self.max_radius)
        r_lo = scimba.xp.maximum(cur_radius / self.window_scale, self.min_radius)
        r_hi = scimba.xp.minimum(cur_radius * self.window_scale, self.max_radius)
        probe_radii = scimba.xp.geomspace(r_lo, r_hi, self.n_probes)

        probe_lams = _solve_secular(sing_vals, grad, probe_radii, self.newton_iters)
        probe_steps, probe_preds = scimba.vmap(
            _step_and_pred, in_axes=(None, None, None, 0)
        )(sing_vals, right_vecs, grad, probe_lams)
        probe_full_steps = (
            probe_steps
            if srct is None
            else scimba.vmap(_lift_update, in_axes=(0, None, None))(
                probe_steps, srct, self.n_theta
            )
        )

        probe_losses = self._eval_at_steps(
            space, sample_dict, probe_full_steps, live_losses
        )
        probe_rhos = (current_loss - probe_losses) / (probe_preds + finfo.tiny)

        # 4. the largest radius whose monotonized, interpolated rho meets the target
        safe_rhos = scimba.xp.minimum.accumulate(scimba.xp.clip(probe_rhos, -1.0, 1.0))
        log_radii = scimba.xp.log(probe_radii)
        fine_log_radii = scimba.xp.linspace(
            scimba.xp.log(r_lo), scimba.xp.log(r_hi), self.pchip_grid
        )
        fine_rhos = _pchip(log_radii, safe_rhos, fine_log_radii)

        is_above = fine_rhos >= self.target_rho
        crossings = is_above[:-1] & ~is_above[1:]
        has_crossing = scimba.xp.any(crossings)
        last_idx = scimba.xp.max(
            scimba.xp.where(crossings, scimba.xp.arange(self.pchip_grid - 1), -1)
        )
        crossing_radius = scimba.xp.exp(
            0.5 * (fine_log_radii[last_idx] + fine_log_radii[last_idx + 1])
        )
        fallback_radius = scimba.xp.where(scimba.xp.all(is_above), r_hi, r_lo)
        final_radius = scimba.xp.where(has_crossing, crossing_radius, fallback_radius)

        # 5. recompute the step at the chosen radius and measure it for real
        final_lam = _solve_secular(
            sing_vals, grad, scimba.xp.atleast_1d(final_radius), self.newton_iters
        )[0]
        final_step, final_pred = _step_and_pred(sing_vals, right_vecs, grad, final_lam)
        step = (
            final_step if srct is None else _lift_update(final_step, srct, self.n_theta)
        )
        trial_space = self.combine(unravel(theta + step), frozen_params)
        trial_losses = live_losses(self.lhs_rhs_function(trial_space, sample_dict))
        final_rho = (current_loss - trial_losses["total"]) / (final_pred + finfo.tiny)

        # 6. accept, and pick the next radius
        rho_too_high = ~scimba.xp.isnan(final_rho) & (final_rho > self.target_rho + 0.1)
        rho_positive = ~scimba.xp.isnan(final_rho) & (final_rho > 0.0)
        accepted = rho_positive

        new_space = self.combine(
            unravel(
                theta + scimba.xp.where(accepted, step, scimba.xp.zeros_like(step))
            ),
            frozen_params,
        )
        new_losses = scimba.tree_util.tree_map(
            lambda trial, cur: scimba.xp.where(accepted, trial, cur),
            trial_losses,
            cur_losses,
        )

        # The `rho_too_high` arm is unreachable, as in the reference (kept).
        next_radius = scimba.xp.clip(
            scimba.xp.where(
                accepted, final_radius, scimba.xp.where(rho_too_high, r_hi, r_lo)
            ),
            self.min_radius,
            self.max_radius,
        )

        # 7. rebalance the loss terms for the next step
        if self.auto_adjust:
            rebalanced = live_losses.reweight(new_losses, self.alpha)
            new_weights = {
                label: rebalanced.get_weights(label) for label in rebalanced.losses
            }
        else:
            new_weights = self.weights

        new_optimizer = self._with_state(
            next_radius,
            final_rho,
            scimba.xp.where(accepted, final_lam, self.lam),
            new_weights,
            key,
        )
        return new_losses, new_space, new_optimizer
