"""Stationary 3D Navier-Stokes on Taylor-Hood ``Q2 / Q1`` hexahedra.

* The Ethier-Steinman (Beltrami) velocity at ``t = 0`` with the source
  ``nu d^2 u`` (its convection is balanced by the pressure, its Laplacian is
  ``-d^2 u``): the velocity converges at order 3 on the unit cube.
* Poiseuille flow in a straight tube (``macro_mesh_ogrid_tube``, geometry of
  degree 4), parabolic inflow, no-slip wall, do-nothing outflow: velocity and
  pressure ``8 nu U (L - z)`` reproduced up to the geometry.

The solves are dense Newton (``GaugedNewtonSolver`` for the enclosed flow);
the iterative solver of the aneurysm example is checked there.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import (
    GaugedNewtonSolver,
    NewtonSolver,
)
from scimba_jax.mapping.hex_macro_mesh import macro_mesh_ogrid_tube
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
)
from scimba_jax.physical_models.temporal_pde.navier_stokes import (
    ethier_steinman_solution,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

DIM = 3
xp = scimba.xp
A, D, NU = np.pi / 4, np.pi / 2, 0.5


def _beltrami(x):
    return ethier_steinman_solution(xp.zeros(1), x, A, D, NU)[:DIM]


def _solve(model, velocity, pressure, gauged=False):
    scheme = EllipticSaddleScheme(model, [velocity, pressure])
    n_u, n_p = scheme._dof_sizes
    # Enclosed flow (Dirichlet everywhere): the pressure mean is fixed.
    solver = (
        GaugedNewtonSolver(gauge=(n_u, n_u + n_p), max_iter=10, tol=1e-7)
        if gauged
        else NewtonSolver(max_iter=10, tol=1e-10)
    )
    dofs, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
    # Enclosed: the interpolated boundary data carry a small net flux, so the
    # continuity rows keep a residual at its level (measured 3e-8 at 2 cells).
    assert float(report.residual) < (1e-6 if gauged else 1e-9), report
    velocity.dofsl, pressure.dofsl = scheme._split_dofs(dofs)
    return int(report.n_iter)


def _beltrami_error(n):
    mesh = Mesh(
        dim=DIM,
        n_cells=(n,) * DIM,
        ref_quad=UnitSquareTensorized(dim=DIM, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    spaces = [
        lagrange_space(mesh, k, c, kind, by_logical=False, dof_map=LagrangeDofMap)
        for k, c, kind in ((2, DIM, "field"), (1, 1, "scalar"))
    ]
    model = AbstractPhysicalWeakModel(dim=DIM)

    def source(x):
        return NU * D**2 * _beltrami(x)

    form = NavierStokesWeakForm(dim=DIM, viscosity=NU, f=source)
    model.add_weak_form("main", form)
    model.add_boundary_condition("0/boundary", Dirichlet(_beltrami))
    n_newton = _solve(model, *spaces, gauged=True)
    points = xp.asarray(np.random.default_rng(0).uniform(size=(400, DIM)))
    got = np.asarray(spaces[0].evaluate(points)).reshape(-1, DIM)
    want = np.asarray(scimba.vmap(_beltrami)(points))
    return np.linalg.norm(got - want) / np.linalg.norm(want), n_newton


def test_beltrami_velocity_is_close_on_two_cells():
    """Measured relative error 2.7e-3 at 2 cells, 3 Newton steps (the rate 3
    between 2 and 4 cells is the benchmark)."""
    error, newton = _beltrami_error(2)
    assert error < 6e-3 and newton <= 5, (error, newton)


def test_poiseuille_in_a_straight_tube():
    """``u = 2 U (1 - r^2) e_z``, ``p = 8 nu U (L - z)``: the flow the
    aneurysm example enters with. Measured velocity 3.3e-3 (relative), set by
    the 10 coarse cells and the quartic quarter circles of the O-grid."""
    length, nu, u_mean = 2.0, 0.05, 1.0
    macro = macro_mesh_ogrid_tube(lambda z: np.ones_like(z), length, 2, order=4)
    quad = UnitSquareTensorized(dim=DIM, order=4)
    mesh = UnstructuredMesh.from_macro_mesh(macro, quad)
    tol = 1e-6
    mesh.label_boundary("inlet", lambda p: p[:, 2] < tol)
    mesh.label_boundary("outlet", lambda p: p[:, 2] > length - tol)
    mesh.label_boundary("wall", lambda p: (p[:, 2] >= tol) & (p[:, 2] <= length - tol))
    spaces = [
        lagrange_space(mesh, k, c, kind, dof_map=UnstructuredNodalDofMap)
        for k, c, kind in ((2, DIM, "field"), (1, 1, "scalar"))
    ]

    def inflow(x):
        axial = 2.0 * u_mean * xp.maximum(1.0 - x[0] ** 2 - x[1] ** 2, 0.0)
        return xp.stack([0.0 * axial, 0.0 * axial, axial])

    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", NavierStokesWeakForm(dim=DIM, viscosity=nu))
    model.add_boundary_condition("0/inlet", Dirichlet(inflow))
    model.add_boundary_condition("0/wall", Dirichlet(lambda x: xp.zeros(DIM)))
    _solve(model, *spaces)
    rng = np.random.default_rng(1)
    r, theta = 0.97 * np.sqrt(rng.uniform(size=300)), 2 * np.pi * rng.uniform(size=300)
    z = length * rng.uniform(size=300)
    points = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
    u = np.asarray(spaces[0].evaluate(xp.asarray(points))).reshape(-1, DIM)
    p = np.asarray(spaces[1].evaluate(xp.asarray(points))).reshape(-1)
    u_exact = 2.0 * u_mean * (1.0 - r**2)
    p_exact = 8.0 * nu * u_mean * (length - z)
    assert np.linalg.norm(u[:, 2] - u_exact) / np.linalg.norm(u_exact) < 1e-2
    assert np.abs(u[:, :2]).max() < 1e-2
    assert np.linalg.norm(p - p_exact) / np.linalg.norm(p_exact) < 1e-2
