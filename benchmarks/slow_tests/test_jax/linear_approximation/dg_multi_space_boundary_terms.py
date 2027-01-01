"""Slow runs moved from tests/test_jax/linear_approximation/test_dg_multi_space_boundary_terms.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_dg_multi_space_boundary_terms import (
    SCALES,
    _relative,
    _schemes,
)

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve


@pytest.mark.parametrize(
    "scales, assembly", [(None, "general"), (SCALES, "general"), (SCALES, None)]
)
def bench_decoupled_system_is_the_two_single_space_ones(scales, assembly):
    multi, monos = _schemes(scales, assembly)
    keys = scimba.random.split(scimba.random.key(0), 2)

    parts = [
        0.3 * scimba.random.normal(k, m.variables.dofsl.shape)
        for k, m in zip(keys, monos)
    ]
    flat = scimba.xp.concatenate([p.reshape(-1) for p in parts])

    expected = scimba.xp.concatenate(
        [
            scimba.jit(EllipticDGscheme._assembly_scheme_pure)(m, p)
            for m, p in zip(monos, parts)
        ]
    )
    residual = scimba.jit(EllipticDGscheme._assembly_scheme_pure)(multi, flat)
    assert _relative(residual, expected) <= 1e-13

    (cells, couplings), from_blocks = scimba.jit(
        EllipticDGscheme.element_matrices_and_residual
    )(multi, flat)
    assert _relative(from_blocks, expected) <= 1e-13
    for space, (mono, part) in enumerate(zip(monos, parts)):
        mono_cells, _ = scimba.jit(EllipticDGscheme.element_matrices)(mono, part)
        assert _relative(cells[space][space], mono_cells) <= 1e-13
        # Decoupled: the off-diagonal pair is exactly zero.
        assert float(scimba.xp.max(scimba.xp.abs(cells[space][1 - space]))) == 0.0

    if scales is None or assembly is None:
        # The dense Jacobian and the JVP, once: both are general local terms,
        # and their compile time is most of this test's.
        return
    direction = scimba.random.normal(scimba.random.key(2), flat.shape)
    dense = scimba.jit(EllipticDGscheme._jacobian_scheme)(multi, flat)

    product = EllipticDGscheme._block_apply(multi, (cells, couplings), direction)
    assert _relative(product, dense @ direction) <= 1e-12
    jvp = scimba.jit(EllipticDGscheme._jacobian_vector_product)(multi, flat, direction)
    assert _relative(jvp, dense @ direction) <= 1e-12


def bench_decoupled_solution_is_the_two_single_space_ones():
    multi, monos = _schemes()
    dofs, _ = EllipticDGscheme.solve_pure(multi, None, solver=LinearSolve())
    expected = scimba.xp.concatenate(
        [
            EllipticDGscheme.solve_pure(m, None, solver=LinearSolve())[0].reshape(-1)
            for m in monos
        ]
    )
    assert _relative(dofs, expected) <= 1e-12
