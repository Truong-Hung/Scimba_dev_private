"""ANaGRAM and RATATAM: loss-scaled rows, and the Gram route to the SVD.

- the rows are the LOSS's: ``||b||^2`` is the weighted loss and ``2 A^T b``
  its gradient, whatever the weights -- the boundary weight enters the
  direction, not only the line search;
- ``solver="gram"`` (eigendecomposition of ``A^T A``) gives the direction of
  ``solver="svd"``, on both sides (more rows than parameters, or fewer):
  ANaGRAM, RATATAM (proximal block included), RATATAM-LM;
- ``cutoff_rank`` keeps that many singular values, in both routes.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.nonlinear_approximation.optimizers.anagram import (
    GRAM_TOLERANCE,
    _static_solver,
    _truncated_pseudo_inverse,
)
from scimba_jax.nonlinear_approximation.optimizers.ratatam import (
    _parameter_side_svd,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

# More rows than parameters (37), as in any PINN: the Gram is then definite.
N_COLLOC = 60
N_BC_COLLOC = 60


def _f_rhs(xy):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def _projector(optimizer, **kwargs):
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
    key = scimba.random.key(0)

    net = MLP(in_size=2, out_size=1, hidden_sizes=[4, 4], key=key)
    space = ApproximationSpace({"x": 2}, [(net, "scalar", None)], model_type="x")
    model = LaplacianDirichletND(
        domain, lambda *args: _f_rhs(*args), bc="weak", model_type="x"
    )
    labels = list(model.physical_residuals)
    # distinct weights, so that a missing one shows
    weights = {label: [1.0 + 6.0 * i] for i, label in enumerate(labels)}
    projector = Projector(
        model, space, sampler, optimizer=optimizer, weights=weights, **kwargs
    )
    _, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
    return projector, space, sample_dict


def test_gram_route_gives_the_svd_direction():
    projector, space, sample_dict = _projector("ANaGRAM")
    rows, residual = projector.optimizer._system(space, sample_dict)
    n_params = rows.shape[1]
    for kwargs in (
        # The Gram route loses ~eps (s_max / s_cut)^2: measured 7e-5 relative
        # at a cutoff of 1e-6 s_max, 8e-9 at 1e-4 (cond(A) = 3e7 here).
        dict(threshold=1e-4, relative=True, cutoff_rank=None),
        dict(threshold=0.0, relative=False, cutoff_rank=n_params // 3),
    ):
        by_svd = _truncated_pseudo_inverse(rows, residual, solver="svd", **kwargs)
        by_gram = _truncated_pseudo_inverse(rows, residual, solver="gram", **kwargs)
        assert _relative_gap(by_gram, by_svd) < 1e-6
    # the full rank is the least-squares solution
    full = _truncated_pseudo_inverse(
        rows, residual, 0.0, False, "svd", cutoff_rank=n_params
    )
    assert scimba.xp.allclose(
        full, scimba.xp.linalg.lstsq(rows, residual)[0], rtol=1e-8
    )


def _relative_gap(x, y):
    return float(scimba.xp.linalg.norm(x - y) / scimba.xp.linalg.norm(y))


@pytest.mark.parametrize("n_rows, delta", [(None, 1e-4), (None, 0.0), (20, 0.0)])
def test_ratatam_parameter_side_is_the_same_with_either_solver(n_rows, delta):
    """``U diag(1/S) V^T g`` mode by mode, the sign-free quantity RATATAM uses.

    Rows > parameters (the (P, P) side, with and without the proximal block)
    and rows < parameters (the (n_rows, n_rows) side).
    """
    projector, space, sample_dict = _projector("RATATAM")
    rows, residual = projector.optimizer._system(space, sample_dict)
    rows, residual = rows[:n_rows], residual[:n_rows]
    dtheta = scimba.xp.linspace(-1.0, 1.0, rows.shape[1])
    partial = []
    for solver in ("svd", "gram"):
        u, sing, vt_apply = _parameter_side_svd(rows, delta, solver)
        kept = sing >= 1e-4 * sing[0]
        coeffs = scimba.xp.where(kept, vt_apply(residual, dtheta) / sing, 0.0)
        sums = scimba.xp.cumsum(u * coeffs[None, :], axis=1)[:, : int(kept.sum())]
        # The proximal block lifts every small singular value to ~sqrt(delta):
        # inside that cluster the modes are defined up to a rotation, by
        # either solver, and only the sum over the whole cluster is. Compare
        # the partial sums above it, and the total.
        above = int(scimba.xp.sum(sing[: sums.shape[1]] > 2.0 * scimba.xp.sqrt(delta)))
        partial.append(scimba.xp.concatenate([sums[:, :above], sums[:, -1:]], axis=1))
    assert partial[0].shape == partial[1].shape
    # measured 1e-9 to 1e-8 (see the Gram route's precision above)
    assert _relative_gap(partial[1], partial[0]) < 1e-6


def _spectrum_matrix(n_rows=200, n_params=80):
    # Singular values from 1 down to 1e-10: the Gram cannot resolve the bottom.
    u, _ = scimba.xp.linalg.qr(
        scimba.random.normal(scimba.random.key(0), (n_rows, n_params))
    )
    v, _ = scimba.xp.linalg.qr(
        scimba.random.normal(scimba.random.key(1), (n_params, n_params))
    )
    s = scimba.xp.logspace(0.0, -10.0, n_params)
    return (u * s[None, :]) @ v.T, scimba.random.normal(scimba.random.key(2), (n_rows,))


@pytest.mark.parametrize(
    "threshold, relative, expected",
    [(1e-4, True, "gram"), (1e-9, False, "svd"), (1e-3, False, "gram")],
)
def test_auto_takes_the_gram_route_only_where_it_is_accurate(
    threshold, relative, expected
):
    """``auto`` decides from ``eps (s_max / s_cut)^2``: statically for a
    relative threshold, at run time for an absolute one (the Gram route's own
    largest eigenvalue, then the SVD only if the Gram is not accurate)."""
    rows, residual = _spectrum_matrix()
    auto = scimba.jit(
        lambda a, b: _truncated_pseudo_inverse(a, b, threshold, relative, "auto")
    )(rows, residual)
    chosen = _truncated_pseudo_inverse(rows, residual, threshold, relative, expected)
    svd = _truncated_pseudo_inverse(rows, residual, threshold, relative, "svd")
    # The Gram amplifies rounding by (s_max / s_cut)^2: compiled and eager
    # differ by ~1e-9 here, hence not a tighter tolerance.
    assert _relative_gap(auto, chosen) < 1e-7
    # and the route it took is accurate: the Gram only where it matches the SVD
    assert _relative_gap(auto, svd) < 1e-6
    # the decision itself
    decided = _static_solver("auto", threshold, relative, rows.dtype)
    if decided is None:
        eps = scimba.xp.finfo(rows.dtype).eps
        s_max = scimba.xp.linalg.svd(rows, compute_uv=False)[0]
        decided = "gram" if eps * (s_max / threshold) ** 2 <= GRAM_TOLERANCE else "svd"
    assert decided == expected


def test_the_gram_route_is_wrong_below_its_resolution():
    """What ``auto`` protects against: an absolute cutoff far below
    ``sqrt(eps) s_max`` keeps modes the Gram cannot resolve, and those are
    the ones that dominate ``1/s`` (28 % to 140 % off on a PINN)."""
    rows, residual = _spectrum_matrix()
    gram = _truncated_pseudo_inverse(rows, residual, 1e-9, False, "gram")
    svd = _truncated_pseudo_inverse(rows, residual, 1e-9, False, "svd")
    assert _relative_gap(gram, svd) > 1e-2
