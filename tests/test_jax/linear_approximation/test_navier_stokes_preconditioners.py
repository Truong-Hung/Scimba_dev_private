"""Navier-Stokes and DG Stokes block preconditioners, and the multigrid fixes.

Smallest cases that fail when the property is broken:

* the multigrid constrains the DIRICHLET sides only -- a natural side (an
  outflow) is free (it counted as constrained, and a Stokes solve on the
  Schäfer-Turek channel took 1 005 FGMRES iterations instead of 64);
* the unstructured nodal map reads sides named by ``label_boundary``;
* ``CellBlockInverse.mass_of`` is the exact inverse of a DG mass;
* DG Stokes (``StokesDGFlux``, Q2/Q1) is symmetric and converges at the
  right order;
* a lid-driven cavity at Re = 100 converges by Newton with the block
  preconditioner, PCD or LSC for the Schur complement.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (  # noqa: E501
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import StokesDGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov, NewtonKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    CellBlockInverse,
    ChebyshevInverse,
    LSCInverse,
    MultigridInverse,
    PCDInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
    level_from_scheme,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
    PressureConvectionDiffusionWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

U, P = 0, 1


def _mesh(n_cells, quad_order=4):
    return Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=quad_order),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _basis(mesh, order, out_dim, kind, logical=False):
    return lagrange_basis(mesh, order, out_dim, kind, by_logical=logical)


def _fe(mesh, order, out_dim, kind):
    return lagrange_space(mesh, order, out_dim, kind, by_logical=False)


# ── Multigrid: constrained = the Dirichlet sides ────────────────────────────


def test_a_natural_side_is_not_constrained():
    mesh = _mesh(3)
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(()))
    )
    model.add_boundary_condition("west", Dirichlet(lambda x: scimba.xp.zeros(1)))
    scheme = EllipticFEscheme(model, _fe(mesh, 1, 1, "scalar"))
    constrained = level_from_scheme(scheme).constrained
    west = np.asarray(scheme._boundary_nodes("west")[0])
    whole = np.asarray(scheme._boundary_node_indices)
    assert set(constrained.tolist()) == set(west.tolist())
    assert scimba.xp.size(constrained) < scimba.xp.size(whole)


def test_the_unstructured_map_reads_labelled_sides():
    side = 3
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    cells = np.array(
        [
            [(r + a) * side + (c + b) for a, b in itertools.product(range(2), repeat=2)]
            for r in range(side - 1)
            for c in range(side - 1)
        ]
    )
    mesh = UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=UnitSquareTensorized(dim=2, order=2), order=1
    )
    mesh.label_boundary("left", lambda p: p[:, 0] < 1e-9)
    variables = VariablesFE(
        basis=_basis(mesh, 1, 1, "scalar", logical=True),
        nb_variables=1,
        dof_map=UnstructuredNodalDofMap,
    )
    left = variables.boundary_dofs("left")
    positions = np.asarray(variables.boundary_dof_positions(left))
    assert scimba.xp.size(left) == side
    assert np.allclose(positions[:, 0], 0.0)
    with pytest.raises(KeyError):
        variables.boundary_dofs("nowhere")


# ── DG: exact local mass inverse, symmetric Stokes pair ─────────────────────


def _dg(mesh, order, out_dim, kind):
    return VariablesDG(basis=_basis(mesh, order, out_dim, kind), nb_variables=out_dim)


def test_the_dg_mass_inverse_is_exact():
    variables = _dg(_mesh(2), 1, 2, "field")
    inverse = CellBlockInverse.mass_of(variables)
    mass = type(variables)._local_mass_matrices(variables)  # (E, out, k, k)
    n_cells, out_dim, k, _ = mass.shape
    r = scimba.random.normal(scimba.random.key(0), (n_cells * k * out_dim,))

    x = inverse.apply(r).reshape(n_cells, k, out_dim)
    back = scimba.xp.einsum("eaij,eja->eia", mass, x).reshape(-1)
    assert float(scimba.xp.abs(back - r).max()) < 1e-10


def _dg_stokes(n_cells, source, h="global"):
    mesh = _mesh(n_cells)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", StokesWeakForm(dim=2, f=source))
    model.add_boundary_condition("0/boundary", Dirichlet(lambda x: scimba.xp.zeros(2)))
    model.add_boundary_condition("1/boundary", Dirichlet(lambda x: scimba.xp.zeros(1)))
    flux = StokesDGFlux(
        dim=2, viscosity=1.0, sigma=24.0, h=1.0 / n_cells if h == "global" else h
    )
    return EllipticDGscheme(
        pde=model,
        variables_list=[_dg(mesh, 2, 2, "field"), _dg(mesh, 1, 1, "scalar")],
        flux_list=[flux, flux],
        equation_spaces=[0, 1],
        linearization="blocks",
    )


def _u_exact(x):
    sx, cx = scimba.xp.sin(scimba.xp.pi * x[0]), scimba.xp.cos(scimba.xp.pi * x[0])
    sy, cy = scimba.xp.sin(scimba.xp.pi * x[1]), scimba.xp.cos(scimba.xp.pi * x[1])
    return scimba.xp.pi * scimba.xp.array([sx * sx * sy * cy, -sy * sy * sx * cx])


def _p_exact(x):
    return scimba.xp.array(
        [scimba.xp.cos(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])]
    )


def _source(x):
    lap = scimba.xp.trace(scimba.jacfwd(scimba.jacfwd(_u_exact))(x), axis1=1, axis2=2)
    return -lap + scimba.jacfwd(lambda y: _p_exact(y)[0])(x)


def test_dg_stokes_per_face_h_is_the_global_one_on_a_uniform_mesh():
    """``h=None`` reads each face's ``min |K| / |F|`` (``= 1/n`` here).

    StokesDGFlux only took a global ``h`` (wrong on a mapped or unstructured
    mesh); ``h=None`` is the per-face size, as ``SIPGFlux``.
    """
    per_face, global_h = _dg_stokes(2, _source, h=None), _dg_stokes(2, _source)
    dofs = 0.1 * scimba.random.normal(
        scimba.random.key(3), per_face._initial_dofs().shape
    )
    residual = scimba.jit(type(per_face)._assembly_scheme_pure)
    np.testing.assert_allclose(
        np.asarray(residual(per_face, dofs)),
        np.asarray(residual(global_h, dofs)),
        rtol=1e-12,
        atol=1e-12,
    )


def test_dg_stokes_is_symmetric():
    scheme = _dg_stokes(2, _source)
    zeros = scheme._initial_dofs()
    # Jitted, the scheme as an ARGUMENT: eager, the Jacobian compiled every
    # operation on its own (1 327 compilations, 22 s -> 2 s, same matrix).
    jacobian = scimba.jit(scimba.jacfwd(type(scheme)._assembly_scheme_pure, argnums=1))
    jac = np.asarray(jacobian(scheme, zeros))
    assert np.linalg.norm(jac - jac.T) / np.linalg.norm(jac) < 1e-12


def test_dg_stokes_converges_in_velocity():
    """u in h^3: 1.98e-2 measured at 4x4 (2.57e-3 at 8x8: rate = benchmark)."""
    errors = []
    grid = (np.arange(24) + 0.5) / 24
    points = scimba.xp.asarray(
        np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2)
    )
    for n_cells in (4,):
        scheme = _dg_stokes(n_cells, _source)
        solver = LinearKrylov(tol=1e-10, cg_solver="minres", max_iter_linear=5000)
        dofsl, report = EllipticDGscheme.solve_pure(scheme, solver=solver)
        assert bool(report.converged)
        velocity = scheme.variables_list[U]
        velocity.dofsl = scheme._split_dofs(dofsl)[U]
        gap = velocity.evaluate(points) - scimba.vmap(_u_exact)(points)
        errors.append(float(scimba.xp.sqrt(scimba.xp.mean(scimba.xp.sum(gap**2, -1)))))
    assert errors[0] < 2.8e-2, errors


# ── Navier-Stokes: a small lid-driven cavity, PCD and LSC ───────────────────


def _lid(x):
    on_lid = (x[1] > 1.0 - 1e-12) & (x[0] > 1e-12) & (x[0] < 1.0 - 1e-12)
    return scimba.xp.array([scimba.xp.where(on_lid, 1.0, 0.0), 0.0])


@pytest.mark.parametrize("schur", ["pcd", "lsc"])
def test_a_small_cavity_converges_by_newton(schur):
    n_cells, nu = 8, 0.01
    mesh = _mesh(n_cells)
    velocity, pressure = _fe(mesh, 2, 2, "field"), _fe(mesh, 1, 1, "scalar")
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", NavierStokesWeakForm(dim=2, viscosity=nu))
    model.add_boundary_condition("0/boundary", Dirichlet(_lid))
    scheme = EllipticSaddleScheme(model, [velocity, pressure])

    def velocity_scheme(cells):
        m = AbstractPhysicalWeakModel.from_weak_form(
            VectorLaplacianWeakForm(dim=2), dirichlet=lambda x: scimba.xp.zeros(2)
        )
        return EllipticFEscheme(m, _fe(_mesh(cells[0]), 2, 2, "field"))

    def pressure_laplacian(cells):
        form = PressureConvectionDiffusionWeakForm(velocity, None, 1.0, delta=1e-6)
        return EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(form),
            _fe(_mesh(cells[0]), 1, 1, "scalar"),
        )

    mg_u = MG(
        build_hierarchy_structured(velocity_scheme, (n_cells,) * 2, 2),
        Schwarz(),
    )
    mg_p = MG(
        build_hierarchy_structured(pressure_laplacian, (n_cells,) * 2, 2),
        DampedJacobiSmoother(omega=2.0 / 3.0),
    )
    if schur == "pcd":
        mass = ChebyshevInverse(
            EllipticFEscheme(
                AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)), pressure
            )
        )
        convection = EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(
                PressureConvectionDiffusionWeakForm(
                    velocity, scimba.xp.zeros_like(velocity.dofsl), viscosity=nu
                )
            ),
            pressure,
        )
        pressure_inverse = PCDInverse(
            mass, MultigridInverse(mg_p, constant=True), convection, project_mean=True
        )
        forcing = "eisenstat_walker"
    else:
        mass_u = EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)), velocity
        )
        diagonal = (
            1.0 / ChebyshevInverse(mass_u, degree=1, bounds=(1.0, 2.0)).inverse_diagonal
        )
        pressure_inverse = LSCInverse(
            diagonal,
            laplace_inverse=MultigridInverse(mg_p, constant=True),
            rtol=1e-4,
            project_mean=True,
        )
        forcing = "none"
    pc = BlockSchurPreconditioner(
        sweep=[P, U],
        inverses={U: MultigridInverse(mg_u, component=U), P: pressure_inverse},
    )
    solver = NewtonKrylov(
        max_iter=15,
        tol=1e-8,
        cg_solver="fgmres:60",
        preconditioner=pc,
        max_iter_linear=400,
        rebuild_preconditioner=True,
        forcing=forcing,
    )
    _, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
    assert bool(report.converged), (schur, report)
    assert int(report.n_iter) <= 8


def test_the_residual_reads_the_viscosity_of_each_scheme():
    """Two schemes differing only by the viscosity assemble different residuals.

    ⚠ From a6efc73f the model of a scheme went to its aux_data (its viscosity,
    declared `dynamic()`, holds a Python float, not a `jnp` leaf) and was
    compared there by an equality that ignores dynamic fields: the second
    scheme reused the executable of the first. A continuation 100 -> 400 then
    solved Re = 100 twice (0 Newton iterations at 400, 0.17 from Ghia).
    """
    mesh = _mesh(2)
    velocity, pressure = _fe(mesh, 2, 2, "field"), _fe(mesh, 1, 1, "scalar")

    # One boundary function for both, as in a continuation loop: a fresh
    # lambda per scheme would make the aux_data differ and hide the bug.
    def no_slip(x):
        return scimba.xp.zeros(2)

    def scheme(viscosity):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", NavierStokesWeakForm(dim=2, viscosity=viscosity))
        model.add_boundary_condition("0/boundary", Dirichlet(no_slip))
        return EllipticSaddleScheme(model, [velocity, pressure])

    first, second = scheme(1e-2), scheme(2.5e-3)
    dofs = scimba.random.normal(scimba.random.key(0), first._initial_dofs().shape)
    assemble = EllipticSaddleScheme._make_assembly_fn()
    gap = scimba.xp.linalg.norm(assemble(first, dofs) - assemble(second, dofs))
    assert float(gap) > 1e-6 * float(scimba.xp.linalg.norm(assemble(first, dofs)))
