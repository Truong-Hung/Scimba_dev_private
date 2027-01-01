"""Slow runs moved from tests/test_jax/linear_approximation/test_dg_block_linearization.py (each over 5 s); run by hand, not by pytest."""

from test_jax.linear_approximation.test_dg_block_linearization import (
    _laplacian,
    _MixedModel,
    _periodic,
    _scheme,
)

import scimba


def bench_the_residual_comes_out_of_the_blocks_trace():
    """Same as the FEM test: one trace gives the blocks and the residual."""
    for scheme in (
        _scheme(2, 2, 2, _MixedModel(), boundary_scale=[0.5, 1.0, 1.0, 0.3]),
        _scheme(2, 1, 1, _laplacian(2)),
        _periodic(2),
    ):
        cls = type(scheme)
        shape = scheme.variables.dofsl.shape
        dofsl = 0.3 * scimba.random.normal(scimba.random.key(0), shape)
        reference = scimba.jit(cls._assembly_scheme_pure)(scheme, dofsl)
        _, residual = scimba.jit(cls.element_matrices_and_residual)(scheme, dofsl)
        assert scimba.xp.allclose(
            scimba.xp.max(scimba.xp.abs(residual - reference)), 0.0
        )
