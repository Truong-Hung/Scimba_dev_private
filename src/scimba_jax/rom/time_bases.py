"""Reduced bases of time-dependent problems (phase T1): POD, nested, greedy, DMD.

Every builder takes the :class:`~scimba_jax.rom.time_snapshots.TimeSnapshots`
of the FOM and returns the existing
:class:`~scimba_jax.rom.basis.ReducedBasis` (orthonormal in the product of
the space, the L2 mass by default), so that the models of phases A, B and T1
read it unchanged. :class:`DMD` and :class:`ParametricDMD` return the basis
and a linear reduced field.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.linalg

import scimba
from scimba_jax.rom.basis import (
    POD,
    ReducedBasis,
    _orthonormalise,
    energy_rank,
)
from scimba_jax.rom.snapshots import Snapshots
from scimba_jax.rom.time_snapshots import TimeSnapshots, trajectories_batch
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "DMD",
    "LinearReducedField",
    "NestedPOD",
    "ParametricDMD",
    "ParametricLinearField",
    "PODGreedy",
    "TimePOD",
    "discrete_trajectories",
]


def _pooled(snapshots: Any, pool: str) -> Any:
    if isinstance(snapshots, TimeSnapshots):
        return snapshots.to_snapshots(pool)
    return snapshots


class TimePOD(POD):
    """``POD(pool="time_parameter")``: the POD of every ``(mu, t)`` state pooled.

    The same builder as :class:`~scimba_jax.rom.basis.POD` (same arguments,
    same ``r``, ``tol``, ``r_max``), fed with the time snapshots: every
    state of every trajectory is one column.

    Args:
        r: Number of modes, or None (then ``tol``).
        tol: Relative discarded energy.
        inner_product: See :class:`~scimba_jax.rom.basis.AbstractBasisBuilder`.
        space: The FE/DG variables.
        pool: ``"time_parameter"``.
        **options: The other arguments of ``POD``.

    Raises:
        ValueError: For another pooling.
    """

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        inner_product: Any = None,
        space: Any = None,
        pool: str = "time_parameter",
        **options: Any,
    ):
        super().__init__(r, tol, inner_product, space, **options)
        if pool != "time_parameter":
            raise ValueError(f"pool={pool!r}: only 'time_parameter'")
        self.pool = pool

    def build(self, snapshots: Any, **kwargs: Any) -> Any:
        """The basis of the pooled time snapshots.

        Args:
            snapshots: A :class:`TimeSnapshots` (or the pooled ``Snapshots``).
            **kwargs: See :meth:`POD.build`.

        Returns:
            The :class:`~scimba_jax.rom.basis.ReducedBasis`.
        """
        return super().build(_pooled(snapshots, self.pool), **kwargs)


class NestedPOD(POD):
    """POD in time of each trajectory, then POD of the parameters' modes.

    Step 1: the POD of every trajectory (``r_time`` modes or ``tol_time``,
    the largest rank over the parameters). Step 2: the POD of the weighted
    modes ``sigma_i u_i`` of all the trajectories.

    Args:
        r: Number of modes of the second POD, or None (then ``tol``).
        tol: Relative discarded energy of the second POD.
        r_time: Number of modes of each trajectory, or None (``tol_time``).
        tol_time: Relative discarded energy of each trajectory.
        inner_product: See :class:`~scimba_jax.rom.basis.AbstractBasisBuilder`.
        space: The FE/DG variables.
        **options: The other arguments of ``POD``.

    Raises:
        ValueError: With neither ``r_time`` nor ``tol_time``.
    """

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        r_time: int | None = None,
        tol_time: float | None = None,
        inner_product: Any = None,
        space: Any = None,
        **options: Any,
    ):
        super().__init__(r, tol, inner_product, space, **options)
        if (r_time is None) == (tol_time is None):
            raise ValueError("give exactly one of r_time and tol_time")
        self.r_time = r_time
        self.tol_time = tol_time

    def build(self, snapshots: Any, **kwargs: Any) -> Any:
        """The nested basis.

        Args:
            snapshots: The :class:`TimeSnapshots`.
            **kwargs: See :meth:`POD.build`.

        Returns:
            The :class:`~scimba_jax.rom.basis.ReducedBasis`.
        """
        parts = [
            self.decompose(snapshots.trajectory(j))
            for j in range(snapshots.n_parameters)
        ]
        if self.r_time is not None:
            k = int(self.r_time)
        else:
            k = max(energy_rank(s, self.tol_time) for _, s in parts)
        weighted = scimba.xp.concatenate(
            [modes[:, :k] * s[None, :k] for modes, s in parts], axis=1
        )
        second = Snapshots(weighted, scimba.xp.zeros_like(weighted), snapshots.spaces)
        return super().build(second, **kwargs)


class PODGreedy(POD):
    """POD-greedy (Haasdonk-Ohlberger) over the parameters of the trajectories.

    At each step: the parameter whose trajectory is worst approximated by the
    current basis (the ``X``-error summed over its times), then the dominant
    POD mode(s) of that trajectory's projection residual, orthonormalised
    against the basis. The modes are nested (``truncate`` works); ``selected``
    holds the parameter picked at each step and ``errors`` its error.

    Args:
        r: Number of modes, or None (then ``tol``).
        tol: Stop when the worst trajectory error falls below ``tol`` times
            the largest trajectory norm.
        inner_product: See :class:`~scimba_jax.rom.basis.AbstractBasisBuilder`.
        space: The FE/DG variables.
        modes_per_step: Modes added per pick.
        r_cap: With ``tol`` only, the largest number of modes.
    """

    _MASKABLE = False

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        inner_product: Any = None,
        space: Any = None,
        modes_per_step: int = 1,
        r_cap: int = 64,
    ):
        super().__init__(r, tol, inner_product, space)
        self.modes_per_step = int(modes_per_step)
        self.r_cap = int(r_cap)

    def build(self, snapshots: Any, **kwargs: Any) -> ReducedBasis:
        """The POD-greedy basis.

        Args:
            snapshots: The :class:`TimeSnapshots`.
            **kwargs: Unused.

        Returns:
            The :class:`~scimba_jax.rom.basis.ReducedBasis`.

        Raises:
            NotImplementedError: For a structured (multi-block) space.
            ValueError: When no mode is above the tolerance.
        """
        n = int(snapshots.states.shape[-1])
        layouts = self._layouts(n, snapshots.spaces)
        if len(layouts) != 1 or layouts[0].components != 1:
            raise NotImplementedError("T1: PODGreedy on one scalar block")
        ip = self._products(layouts)[0]
        space = self._block_spaces(layouts, snapshots.spaces)[0]
        rest = [snapshots.trajectory(j) for j in range(snapshots.n_parameters)]
        x_rest = [ip.apply(e) for e in rest]
        q_cols, xq_cols, picks, errors = [], [], [], []
        limit = self.r if self.r is not None else self.r_cap
        scale = None
        while len(q_cols) < limit:
            e2 = scimba.xp.stack(
                [scimba.xp.maximum((e * xe).sum(), 0.0) for e, xe in zip(rest, x_rest)]
            )
            if scale is None:
                scale = float(scimba.xp.sqrt(e2.max()))
            j = int(scimba.xp.argmax(e2))
            err = float(scimba.xp.sqrt(e2[j]))
            if self.tol is not None and err <= self.tol * scale:
                break
            if err <= 1e-14 * scale:
                break
            modes, _ = self.decompose(rest[j])
            for i in range(self.modes_per_step):
                if len(q_cols) >= limit:
                    break
                cand = modes[:, i : i + 1]
                q, xq = _orthonormalise(cand, ip.apply(cand), q_cols, xq_cols)
                q, xq = q[:, 0], xq[:, 0]
                q_cols.append(q)
                xq_cols.append(xq)
                picks.append(j)
                errors.append(err)
                for b in range(len(rest)):
                    c = xq @ rest[b]
                    rest[b] = rest[b] - q[:, None] * c[None, :]
                    x_rest[b] = x_rest[b] - xq[:, None] * c[None, :]
        if not q_cols:
            raise ValueError("PODGreedy: no mode above the tolerance")
        return ReducedBasis(
            scimba.xp.stack(q_cols, axis=1),
            ip,
            selected=scimba.xp.asarray(picks),
            errors=scimba.xp.asarray(errors),
            space=space,
            kind=layouts[0].kind,
            components=1,
        )


def _generator(a: Any, dt: float) -> Any:
    """``log(A) / dt``, real part (offline, scipy)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a fast mode makes A nearly singular
        log = scipy.linalg.logm(np.asarray(a, dtype=complex)) / dt
    return np.real(log)


class _MapStep(ScimbaPytree):
    """``step(t, z, mu) -> A(mu) z``, the discrete DMD map (a rollout step).

    Args:
        field: A :class:`LinearReducedField` or :class:`ParametricLinearField`.
    """

    def __init__(self, field: Any):
        self.field = field

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """One step ``A(mu) z``.

        Args:
            t: Unused (autonomous).
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return self.field.step_matrix(mu) @ z


class LinearReducedField(ScimbaPytree):
    """``z' = L z`` (the DMD generator) and its exact discrete map ``A = exp(L dt)``.

    Callable ``(t, z, mu)``: the ``vector_field`` of any flow with
    ``state_var="z"``; :meth:`discrete_step` is the map of one ``dt``, a
    rollout step.

    Args:
        generator: ``(n, n)``, the continuous generator ``L``.
        step: ``(n, n)``, the discrete map ``A`` of the fitted ``dt``.
        dt: The ``dt`` of the snapshots.
    """

    def __init__(self, generator: Any, step: Any, dt: float):
        self.generator = generator
        self.step = step
        self.dt = scimba.xp.asarray(dt, dtype=float)

    def __call__(self, t: Any, z: Any, mu: Any = None) -> Any:
        """The right-hand side ``L z``.

        Args:
            t: Unused.
            z: ``(n,)``.
            mu: Unused.

        Returns:
            ``(n,)``.
        """
        return self.generator @ z

    def step_matrix(self, mu: Any = None) -> Any:
        """The discrete map ``A``.

        Args:
            mu: Unused.

        Returns:
            ``(n, n)``.
        """
        return self.step

    def discrete_step(self) -> _MapStep:
        """The rollout step ``z -> A z``.

        Returns:
            The step.
        """
        return _MapStep(self)


def _features(mu: Any, degree: int) -> Any:
    """Monomials of ``mu`` up to ``degree`` (constant first)."""
    mu = scimba.xp.atleast_1d(mu)
    out = [scimba.xp.ones(())]
    current = [scimba.xp.ones(())]
    for _ in range(degree):
        current = [c * m for c in current for m in mu]
        out += current
    return scimba.xp.stack(out)


class ParametricLinearField(ScimbaPytree):
    """``z' = L(mu) z``, ``L(mu) = sum_m phi_m(mu) C_m`` (polynomial in ``mu``).

    Args:
        coefficients: ``(n_features, n, n)``, the matrices ``C_m``.
        dt: The ``dt`` of the snapshots.
        degree: The polynomial degree (static).
        columns: The entries of ``mu`` used (all if None; static).
    """

    def __init__(
        self, coefficients: Any, dt: float, degree: int, columns: tuple | None = None
    ):
        self.coefficients = coefficients
        self.dt = scimba.xp.asarray(dt, dtype=float)
        self.degree = int(degree)
        self.columns = columns

    def generator(self, mu: Any) -> Any:
        """``L(mu)``.

        Args:
            mu: The parameter.

        Returns:
            ``(n, n)``.
        """
        if self.columns is not None:
            mu = mu[scimba.xp.asarray(self.columns)]
        return scimba.xp.einsum(
            "m,mij->ij", _features(mu, self.degree), self.coefficients
        )

    def step_matrix(self, mu: Any) -> Any:
        """``exp(L(mu) dt)``.

        Args:
            mu: The parameter.

        Returns:
            ``(n, n)``.
        """
        return scimba.scipy.linalg.expm(self.generator(mu) * self.dt)

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The right-hand side ``L(mu) z``.

        Args:
            t: Unused.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return self.generator(mu) @ z

    def discrete_step(self) -> _MapStep:
        """The rollout step ``z -> exp(L(mu) dt) z``.

        Returns:
            The step.
        """
        return _MapStep(self)


def _coefficient_pairs(basis: ReducedBasis, tsnap: TimeSnapshots, j: int) -> tuple:
    """``(Z0, Z1)``: reduced states at ``t_k`` and ``t_{k+1}`` of trajectory ``j``."""
    z = basis.coefficients(tsnap.states[j].T)  # (n, T)
    return z[:, :-1], z[:, 1:]


class DMD(TimePOD):
    """Dynamic mode decomposition: a POD basis and a linear reduced field.

    The basis is the POD of the pooled states; the discrete map is the least
    squares ``A = Z_1 Z_0^+`` of the reduced states at ``t_{k+1}`` on those at
    ``t_k`` (exact DMD projected on the POD modes, Tu et al.). The continuous
    generator is ``log(A) / dt``. A linear autonomous reduced field: for a
    system affine in the state (a source) augment the problem, or use the
    projected model of :class:`~scimba_jax.rom.dynamics.ReducedModel`.

    Args:
        r: Number of modes, or None (then ``tol``).
        tol: Relative discarded energy.
        inner_product: See :class:`~scimba_jax.rom.basis.AbstractBasisBuilder`.
        space: The FE/DG variables.
        method: ``"exact"`` (the only one of T1; optimized DMD is not done).
        **options: The other arguments of ``POD``.

    Raises:
        NotImplementedError: For ``method="optimized"``.
    """

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        inner_product: Any = None,
        space: Any = None,
        method: str = "exact",
        **options: Any,
    ):
        if method != "exact":
            raise NotImplementedError("T1: exact DMD only (optimized DMD not done)")
        super().__init__(r, tol, inner_product, space, **options)
        self.dmd_method = method

    def fit(self, snapshots: TimeSnapshots) -> tuple:
        """The basis and the reduced field.

        Args:
            snapshots: The :class:`TimeSnapshots` (a common ``dt``; every
                trajectory is a pair sequence of the same linear map).

        Returns:
            ``(basis, LinearReducedField)``.
        """
        basis = self.build(snapshots)
        dt = float(snapshots.times[1] - snapshots.times[0])
        pairs = [
            _coefficient_pairs(basis, snapshots, j)
            for j in range(snapshots.n_parameters)
        ]
        z0 = scimba.xp.concatenate([p[0] for p in pairs], axis=1)
        z1 = scimba.xp.concatenate([p[1] for p in pairs], axis=1)
        a = np.asarray(z1) @ np.linalg.pinv(np.asarray(z0), rcond=1e-12)
        field = LinearReducedField(
            scimba.xp.asarray(_generator(a, dt)), scimba.xp.asarray(a), dt
        )
        return basis, field


class ParametricDMD(TimePOD):
    """DMD of each parameter in a common basis, the generator interpolated in ``mu``.

    The POD basis is that of all the pooled states, the generator
    ``L_j = log(A_j) / dt`` of every training parameter is fitted in it, and
    ``L(mu)`` is the least-squares polynomial of degree ``degree`` of the
    ``L_j``.

    Args:
        r: Number of modes, or None (then ``tol``).
        tol: Relative discarded energy.
        inner_product: See :class:`~scimba_jax.rom.basis.AbstractBasisBuilder`.
        space: The FE/DG variables.
        degree: The polynomial degree in ``mu``.
        columns: The entries of ``mu`` the generator depends on (all if None).
        **options: The other arguments of ``POD``.
    """

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        inner_product: Any = None,
        space: Any = None,
        degree: int = 2,
        columns: tuple | None = None,
        **options: Any,
    ):
        super().__init__(r, tol, inner_product, space, **options)
        self.degree = int(degree)
        self.columns = None if columns is None else tuple(int(c) for c in columns)

    def fit(self, snapshots: TimeSnapshots) -> tuple:
        """The basis and the parametric reduced field.

        Args:
            snapshots: The :class:`TimeSnapshots` of the training parameters.

        Returns:
            ``(basis, ParametricLinearField)``.

        Raises:
            ValueError: With fewer parameters than monomials.
        """
        basis = self.build(snapshots)
        dt = float(snapshots.times[1] - snapshots.times[0])
        generators = []
        for j in range(snapshots.n_parameters):
            z0, z1 = _coefficient_pairs(basis, snapshots, j)
            a = np.asarray(z1) @ np.linalg.pinv(np.asarray(z0), rcond=1e-12)
            generators.append(_generator(a, dt))
        mus = snapshots.mus
        if self.columns is not None:
            mus = mus[:, list(self.columns)]
        feats = np.stack([np.asarray(_features(mu, self.degree)) for mu in mus])
        if feats.shape[0] < feats.shape[1]:
            raise ValueError(
                f"{feats.shape[0]} parameters for {feats.shape[1]} monomials: "
                "lower the degree"
            )
        gens = np.stack(generators).reshape(feats.shape[0], -1)
        coeffs = np.linalg.lstsq(feats, gens, rcond=None)[0]
        n = int(generators[0].shape[0])
        field = ParametricLinearField(
            scimba.xp.asarray(coeffs.reshape(feats.shape[1], n, n)),
            dt,
            self.degree,
            self.columns,
        )
        return basis, field


def discrete_trajectories(
    field: Any, mus: Any, z0: Any, t0: float, dt: float, n: int, keep: Any = "all"
) -> Any:
    """The batched trajectories of the discrete DMD map (the rollout engine).

    Args:
        field: A :class:`LinearReducedField` or :class:`ParametricLinearField`.
        mus: ``(B, p)``.
        z0: ``(B, n)``.
        t0: The initial time.
        dt: The time increment.
        n: The number of steps.
        keep: ``"all"`` or an int.

    Returns:
        ``(B, T, n)``.
    """
    return trajectories_batch(
        field.discrete_step(),
        z0,
        scimba.xp.asarray([t0], dtype=float),
        scimba.xp.asarray(dt, dtype=float),
        scimba.xp.asarray(mus),
        n,
        keep,
    )
