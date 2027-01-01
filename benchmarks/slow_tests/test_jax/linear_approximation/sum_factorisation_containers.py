"""Slow runs moved from tests/test_jax/linear_approximation/test_sum_factorisation_containers.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_sum_factorisation_containers import (
    _c1_annulus,
    _gap,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    SumFactorisedOperator,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve


@pytest.mark.parametrize("kind, expansion_order", [("bs", 2), ("hb1", 1)])
def bench_an_order_2_form_on_curved_c1_patches_is_the_general_one(
    kind, expansion_order
):
    """A biharmonic on curved sector patches, factorised, glued by a weighted ``E``.

    The factorised Hessians read the map's curvature exactly when the
    general path's do (``inverse_expansion_order = 2``): measured residual
    and product gaps 2e-16 to 6e-16 for both orders; with the curvature
    always read, the first order differs by 8.6e-3 (HB). The direct solutions
    agree to 4e-15 (B-splines) and 1e-13 (HB).
    """
    fast, general = _c1_annulus(kind, expansion_order)
    for s in fast.schemes:
        s.prepare()
    assert all(s._sumfact_plan is not None for s in fast.schemes)
    assert all(s._sumfact_plan.order == 2 for s in fast.schemes)
    assert not fast.extraction.is_permutation
    cls = type(fast)
    n = int(fast.n_dofs)
    dofs = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    (flat, groups), residual = cls._make_linearisation_blocks_fn()(fast, dofs)
    (flat_g, groups_g), residual_g = cls._make_linearisation_blocks_fn()(general, dofs)
    assert all(isinstance(g, SumFactorisedOperator) for g in groups)
    assert _gap(residual, residual_g) < 1e-13
    x = scimba.random.normal(scimba.random.key(1), (n,))
    product = cls._block_apply(fast, (flat, groups), x)
    product_g = cls._block_apply(general, (flat_g, groups_g), x)
    assert _gap(product, product_g) < 1e-13
    if expansion_order == 2:
        # a direct solve: CG to 1e-13 leaves 5e-7 on this conditioning
        u = fast.solve(solver=LinearSolve()).gather_global()
        u_g = general.solve(solver=LinearSolve()).gather_global()
        assert _gap(u, u_g) < 1e-10
