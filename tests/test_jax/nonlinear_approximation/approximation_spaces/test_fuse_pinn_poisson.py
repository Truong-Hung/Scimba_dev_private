"""Smoke test of the Fuse-PINN path: the windowed space trains end to end
through the standard FiniteBasisApproximationSpace + Projector stack, and
its node lattice matches the Q1 FE lattice. Accuracy is asserted nowhere;
the window mathematics is in test_nodal_overlap_windows.py."""

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (  # noqa: E501
    FiniteBasisApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.nodal_overlap_windows import (  # noqa: E501
    make_unit_square_overlap_windows,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import (
    LaplacianDirichletND,
)

N_CELLS = 2
HIDDEN = [2, 2]
N_EPOCHS = 2
N_COLLOC = 16
N_BC_COLLOC = 8

BOUNDS = ((0.0, 1.0), (0.0, 1.0))


def _f_rhs(xy):
    return 2.0 * (xy[0] * (1.0 - xy[0]) + xy[1] * (1.0 - xy[1]))


@pytest.fixture(scope="module")
def trained_nodal_pinn():
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)

    windows, n_nodes = make_unit_square_overlap_windows(BOUNDS, (N_CELLS, N_CELLS))
    key = scimba.random.key(0)
    nets = [
        MLP(in_size=2, out_size=1, hidden_sizes=HIDDEN, key=k)
        for k in scimba.random.split(key, n_nodes)
    ]
    space = FiniteBasisApproximationSpace(
        {"x": 2}, [(nets, "scalar", None)], window_function=windows, model_type="x"
    )
    model = LaplacianDirichletND(domain, _f_rhs, bc="weak", model_type="x")

    pinns = Projector(model, space, sampler)
    key, pinns = pinns.project_scan(
        key,
        space,
        n_epochs=N_EPOCHS,
        n_colloc=N_COLLOC,
        n_bc_colloc=N_BC_COLLOC,
        resample=False,
    )
    return pinns, n_nodes


def test_fuse_pinn_poisson_trains(trained_nodal_pinn):
    pinns, n_nodes = trained_nodal_pinn
    assert n_nodes == (N_CELLS + 1) ** 2
    assert pinns.space.compute_ndof() == n_nodes * pinns.space.models[0][0].ndof()

    loss = pinns.losses.losses_history["total"]
    assert len(loss) == N_EPOCHS
    assert bool(np.all(np.isfinite(np.asarray(loss))))

    u = pinns.space.create_variables()[0]
    values = scimba.vmap(lambda p, s=pinns.space: u(s, p))(
        scimba.xp.asarray([[0.25, 0.3], [0.6, 0.7]])
    )
    assert values.shape == (2, 1)
    assert bool(scimba.xp.all(scimba.xp.isfinite(values)))


def test_fuse_pinn_lattice_matches_fe_lattice(trained_nodal_pinn):
    pinns, n_nodes = trained_nodal_pinn

    mapping = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])
    fe_mesh = Mesh(
        dim=2,
        n_cells=(N_CELLS, N_CELLS),
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=mapping,
    )
    pde = LaplacianWeakForm(dim=2, f=_f_rhs)
    fe_model = AbstractPhysicalWeakModel.from_weak_form(
        pde, dirichlet=lambda x: scimba.xp.zeros(1)
    )
    fe_scheme = EllipticFEscheme(fe_model, lagrange_space(fe_mesh, 1, by_logical=False))
    fe_scheme = EllipticFEscheme.solve(fe_scheme, matrix_free=False)
    fe_dofs = np.asarray(fe_scheme.variables.dofsl).reshape(-1)

    u = pinns.space.create_variables()[0]
    h = 1.0 / N_CELLS
    vertices = scimba.xp.asarray(
        [[i * h, j * h] for i in range(N_CELLS + 1) for j in range(N_CELLS + 1)]
    )
    nodal = np.asarray(scimba.vmap(lambda p, s=pinns.space: u(s, p))(vertices)).reshape(
        -1
    )

    assert nodal.shape == fe_dofs.shape == (n_nodes,)
    assert bool(np.all(np.isfinite(fe_dofs)))
    assert bool(np.all(np.isfinite(nodal)))
