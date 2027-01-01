"""Slow runs moved from tests/test_jax/linear_approximation/test_tensor_assembly.py (each over 10 s cold); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_tensor_assembly import (
    _all_coordinates_pde,
    _blocks,
    _glued_product,
    _pde,
    _space,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem import tensor_assembly
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)


@pytest.mark.parametrize("kind", ["structured", "unstructured"])
def bench_the_factorised_residual_is_the_general_one(kind):
    """At a random state, to rounding (measured 3e-16 and 3e-15)."""
    variables = _space(kind)
    size = int(scimba.xp.size(variables.dofsl))
    dofs = scimba.xp.asarray(np.random.default_rng(0).normal(size=size))
    residuals = {}
    for assembly in ("auto", "general"):
        scheme = EllipticFEscheme(_pde(), variables, assembly=assembly)
        assert tensor_assembly.applies(scheme) == (assembly == "auto")
        residuals[assembly] = np.asarray(
            EllipticFEscheme._assembly_scheme_pure(scheme, dofs)
        )
    scale = np.abs(residuals["general"]).max()
    np.testing.assert_allclose(
        residuals["auto"], residuals["general"], atol=1e-12 * scale
    )


@pytest.mark.parametrize(
    "kind", ["structured x modes", "unstructured x modes", "2d x 1d", "1d x 1d"]
)
def bench_the_factorised_element_matrices_are_the_general_ones(kind):
    """Element matrices of a tensor space contracted factor by factor, the
    tangent taken at every product point (a coefficient of every coordinate,
    Dirichlet data, a random state), against the cell-by-cell reverse passes
    of ``assembly="general"``: measured 2e-16 to 6e-16 on every product.
    """
    if kind.endswith("modes"):
        variables, pde = _space(kind.split()[0]), _pde()
    else:
        variables, dim = _glued_product(kind)
        pde = _all_coordinates_pde(dim)
    size = int(scimba.xp.size(variables.dofsl))
    dofs = scimba.xp.asarray(np.random.default_rng(1).normal(size=size))
    fast = EllipticFEscheme(pde, variables)
    assert tensor_assembly.applies(fast)
    blocks, residual = _blocks(fast, dofs)
    want, want_residual = _blocks(
        EllipticFEscheme(pde, variables, assembly="general"), dofs
    )
    assert blocks.shape == want.shape
    np.testing.assert_allclose(blocks, want, atol=1e-12 * np.abs(want).max())
    np.testing.assert_allclose(
        residual, want_residual, atol=1e-12 * np.abs(want_residual).max()
    )


@pytest.mark.parametrize("kind", ["structured", "unstructured"])
def bench_the_factorised_projection_and_evaluation_are_the_general_ones(kind):
    """``(M_a (x) M_b) u = b`` factor by factor, and ``phi_a theta phi_b^T`` at
    the quadrature points, against the dense cell masses and tables
    (measured 2e-15 / 5e-14 and 2e-16 / 9e-16)."""
    from scimba_jax.linear_approximation.variables import variables_fe

    def target(x):
        return scimba.xp.atleast_1d(
            scimba.xp.exp(x[1])
            * (1 + x[0] * scimba.xp.cos(2 * x[2]) + scimba.xp.sin(x[2]))
        )

    f = scimba.vmap(target)
    variables = _space(kind)
    assert variables_fe._factorised_tensor(variables)
    fast = np.asarray(variables.projector(f))
    variables.dofsl = scimba.xp.asarray(fast)
    _, points = variables.mesh.evaluate_mesh_weights_points()
    fast_values = np.asarray(variables.evaluate_quad(points))
    general = variables_fe._factorised_tensor
    try:
        variables_fe._factorised_tensor = lambda v: False
        slow = np.asarray(variables.projector(f))
        slow_values = np.asarray(variables.evaluate_quad(points))
    finally:
        variables_fe._factorised_tensor = general
    np.testing.assert_allclose(fast, slow, atol=1e-12 * np.abs(slow).max())
    np.testing.assert_allclose(
        fast_values, slow_values, atol=1e-12 * np.abs(slow_values).max()
    )
