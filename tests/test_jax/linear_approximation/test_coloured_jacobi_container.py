"""Coloured Jacobi on a block-structured container, inside each solve.

A container has no ``variables.mesh``: ``coloured_jacobi`` used to keep no
colouring for it, and ``ColouredJacobi.on_scheme`` then probed the solved
operator with ONE colour (the all-ones vector) whenever the blocks could not
hand their diagonal over, which was always under a trace
(``BlockMatvec.inverse_diagonal`` returned None for traced blocks). The
"diagonal" was the row sums of ``J``. Now the traced blocks hand their
diagonal over, and the colouring of the container is kept for the probe.
"""

import numpy as np
from test_jax.linear_approximation import test_block_jacobi_container as box

import scimba
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.solvers.preconditioners import (
    coloured_jacobi,
)
from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class _Scaled(ScimbaPytree):
    """``mu I``, a coefficient each member of the batch sets."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu * scimba.xp.eye(2)


def _one(x):
    return 1.0 + 0.0 * x[0]


_BLOCK = BlockStructuredMesh(box._MACRO, 1, box.QUAD)
# Built once: a batch member only sets the coefficient (VariablesDG cannot be
# built inside the trace of a batched solve).
_VARIABLES = [box._patch(m).variables for m in _BLOCK.meshes]


def _container(mu):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        EllipticWeakForm(dim=2, A=_Scaled(mu), c=_one, f=box.dg._source),
    )
    for side in ("south", "north", "west", "east"):
        model.add_boundary_condition(side, Dirichlet(box.dg._zero))
    patches = [EllipticDGscheme(model, variables, box.FLUX) for variables in _VARIABLES]
    return BlockStructuredDGscheme(_BLOCK, patches)


def _dense_diagonal(scheme):
    """``J_ii`` from the columns ``J e_i``, one batched jvp (not n eager ones)."""
    dofs = scheme._initial_dofs()
    jvp = type(scheme)._make_jvp_base_fn()
    n = int(scimba.xp.size(dofs))
    columns = scimba.jit(
        scimba.vmap(lambda e: jvp(scheme, dofs, e.reshape(dofs.shape)).reshape(-1))
    )(scimba.xp.eye(n))
    return np.diag(np.asarray(columns))


def test_on_scheme_returns_the_true_diagonal_under_trace():
    scheme = _container(2.0)
    reference = coloured_jacobi(scheme)
    expected = _dense_diagonal(scheme)
    dofs = scheme._initial_dofs()
    jvp = type(scheme)._make_jvp_base_fn()

    @scimba.jit
    def probed(scheme, dofs):
        return reference.on_scheme(
            scheme, dofs, None, lambda d, v: jvp(scheme, d, v)
        ).inverse

    np.testing.assert_allclose(
        1.0 / np.asarray(probed(scheme, dofs)), expected, rtol=1e-10
    )

    if scheme.linearization == "blocks":
        blocks_fn = type(scheme)._make_linearisation_blocks_fn()

        @scimba.jit
        def from_blocks(scheme, dofs):
            blocks, _ = blocks_fn(scheme, dofs)
            operator = BlockMatvec(scheme, blocks, dofs.shape)
            return reference.on_scheme(
                scheme, dofs, operator, lambda d, v: jvp(scheme, d, v)
            ).inverse

        np.testing.assert_allclose(
            1.0 / np.asarray(from_blocks(scheme, dofs)), expected, rtol=1e-10
        )


def test_traced_blocks_hand_their_diagonal_over():
    """``BlockMatvec.inverse_diagonal`` under a trace reads the traced blocks.

    It returned None whenever the blocks were traced (every solve), so the
    per-solve Jacobi always probed. Checked with no JVP at all: the diagonal
    can only come from the blocks.
    """
    from test_jax.linear_approximation import test_per_solve_preconditioners as ps

    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )

    scheme = ps._build_q1(None, ps.MUS[1])
    assert scheme.linearization == "blocks"
    reference = coloured_jacobi(scheme)
    expected = _dense_diagonal(scheme)
    blocks_fn = EllipticFEscheme._make_linearisation_blocks_fn()

    @scimba.jit
    def from_blocks(scheme, dofs):
        blocks, _ = blocks_fn(scheme, dofs)
        operator = BlockMatvec(scheme, blocks, dofs.shape)
        return reference.on_scheme(scheme, dofs, operator, None).inverse

    got = 1.0 / np.asarray(from_blocks(scheme, scheme._initial_dofs()))
    np.testing.assert_allclose(got, expected, rtol=1e-10)
