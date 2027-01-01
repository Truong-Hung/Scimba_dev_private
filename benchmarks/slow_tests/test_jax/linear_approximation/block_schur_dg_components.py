"""Slow runs moved from tests/test_jax/linear_approximation/test_block_schur_dg_components.py (each over 5 s); run by hand, not by pytest."""

from test_jax.linear_approximation.test_block_schur_dg_components import (
    _CoupledDiffusion,
    _flux,
    _variables,
)

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme_mono_space import (
    EllipticDGschemeMonoSpace,
)
from scimba_jax.linear_approximation.solvers.schur import (
    DGComponentLayout,
    block_layout,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)


def bench_component_layout_reads_the_scheme_jacobian():
    variables = _variables()
    scheme = EllipticDGschemeMonoSpace(
        AbstractPhysicalWeakModel.from_weak_form(
            _CoupledDiffusion(dim=1), dirichlet=lambda x: scimba.xp.zeros(2)
        ),
        variables,
        _flux(),
    )
    dofsl = scimba.xp.zeros(variables.dofsl.shape)
    layout = block_layout(scheme, dofsl)
    assert isinstance(layout, DGComponentLayout)
    blocks = layout.assemble(dofsl)
    x = scimba.random.normal(scimba.random.key(0), dofsl.shape)
    full = type(scheme)._block_apply(scheme, blocks, x).reshape(dofsl.shape)
    for k in (0, 1):
        row = layout.row_apply(blocks, x, k, (0, 1))
        assert scimba.xp.allclose(row, full[..., k].reshape(-1), atol=1e-12)
        # The diagonal block alone, through a one-component layout.
        cells, couplings = layout.diagonal_block(blocks, k)
        own = DGComponentLayout(scheme, dofsl[..., k : k + 1]).row_apply(
            (cells, couplings), x[..., k : k + 1], 0, (0,)
        )
        assert scimba.xp.allclose(own, layout.row_apply(blocks, x, k, (k,)))
