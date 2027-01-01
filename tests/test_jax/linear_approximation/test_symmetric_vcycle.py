"""A V-cycle smoothed multiplicatively is symmetric: post-smoothing is the adjoint.

Block Gauss-Seidel by colours and the multiplicative Schwarz sweep visited
their colours in the same order before and after the coarse correction: the
cycle ``M^-1`` was not symmetric, hence not a valid preconditioner for CG on
a symmetric operator. The post-smoothing now sweeps the colours in reverse
with the same local solves, the adjoint of the pre-smoothing. Checked on the
dense ``M^-1`` of one cycle, SIPG Laplacian. The local solves must NOT be
transposed: identical for a symmetric operator, but on a non-symmetric one the
sweep is then no smoother of ``A`` (the cycle diverged on convection-diffusion
at Peclet 80, and the Navier-Stokes cavities at Re 300).
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_block_jacobi_container as box

import scimba
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    BlockGaussSeidelSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)


@pytest.mark.parametrize(
    "smoother",
    [
        lambda: BlockGaussSeidelSmoother(linear_pde=True),
        lambda: Schwarz(combine="multiplicative"),
    ],
    ids=["block-gauss-seidel", "multiplicative-schwarz"],
)
def test_the_v_cycle_is_symmetric(smoother):
    hierarchy = build_hierarchy_structured(box._single, 4, 2)
    mg = MG(hierarchy, smoother(), nu_pre=1, nu_post=1, cycle="V")
    apply = scimba.jit(mg.build())
    n = hierarchy.finest.n_dofs
    dense = np.stack(
        [np.asarray(apply(scimba.xp.asarray(np.eye(n)[i]))) for i in range(n)], 1
    )
    operator = box._dense(hierarchy.finest.matvec, n)
    assert np.linalg.norm(operator - operator.T) < 1e-10 * np.linalg.norm(operator)
    assert np.linalg.norm(dense - dense.T) < 1e-10 * np.linalg.norm(dense)


def _convection_diffusion(n_cells):
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
        NLEllipticWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    xp = scimba.xp
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        NLEllipticWeakForm(
            dim=2,
            A=lambda x, u: xp.eye(2),
            b=lambda x, u: xp.array([80.0, 48.0]),
            f=lambda x: xp.ones(()),
        ),
    )
    model.add_boundary_condition("boundary", Dirichlet(lambda x: xp.zeros(1)))
    mesh = cartesian_mesh(n_cells=tuple(n_cells), quad_order=4)
    return EllipticFEscheme(model, lagrange_space(mesh, 1, by_logical=False))


def test_the_post_smoothing_smooths_a_non_symmetric_operator():
    """Convection-diffusion, Peclet 80: 3 cycles; with transposed solves, 1e95."""
    hierarchy = build_hierarchy_structured(_convection_diffusion, (16, 16), 2)
    mg = MG(hierarchy, Schwarz(combine="multiplicative"), nu_pre=1, nu_post=1)
    rhs = -hierarchy.finest.residual_fn(scimba.xp.zeros(hierarchy.finest.n_dofs))
    tol = 1e-10 * float(scimba.xp.linalg.norm(rhs))
    _, cycles, norm = mg.solve(rhs, tol=tol, max_cycles=20)
    assert cycles <= 6 and float(norm) <= tol
