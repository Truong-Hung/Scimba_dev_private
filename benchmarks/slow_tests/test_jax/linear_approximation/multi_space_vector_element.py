"""Slow runs moved from tests/test_jax/linear_approximation/test_multi_space_vector_element.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_multi_space_vector_element import _scheme

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)


def bench_residual_rows_follow_the_dof_widths():
    """One row per edge and one per node: the DOF widths, not the field's."""
    scheme = _scheme(3)
    field, multiplier = scheme.variables_list
    assert scheme.out_dims == (1, 1)
    residual = EllipticSaddleScheme._assembly_scheme_pure(
        scheme, scheme._initial_dofs()
    )
    assert residual.shape == (field.dofsl.shape[0] + multiplier.dofsl.shape[0],)


@pytest.mark.parametrize("assembly", ["general", None])
def bench_blocks_are_the_jacobian(assembly):
    """The block product and the dense Jacobian agree, edge signs included."""
    scheme = _scheme(3, assembly=assembly)
    dofs = 0.3 * scimba.random.normal(
        scimba.random.key(0), scheme._initial_dofs().shape
    )
    dense = scimba.jit(EllipticSaddleScheme._jacobian_scheme)(scheme, dofs)
    blocks = scimba.jit(EllipticSaddleScheme.element_matrices)(scheme, dofs)
    direction = scimba.random.normal(scimba.random.key(1), dofs.shape)
    product = EllipticSaddleScheme._block_apply(scheme, blocks, direction)
    assert scimba.xp.max(
        scimba.xp.abs(product - dense @ direction)
    ) <= 1e-12 * scimba.xp.max(scimba.xp.abs(dense @ direction))
