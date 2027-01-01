"""Stokes on a two-patch box: the multi-space container (plan multi_space_container).

``ConformingMultiSpaceFEscheme`` glues each space of multi-space patches with
its own conforming container (views of the patches). Two affine patches
``[0, 1/2] x [0, 1]`` and ``[1/2, 1] x [0, 1]``: the glued spaces are the
spaces of the ``2n x n`` mesh, so the container's solve is the single-patch
solve, and a polynomial solution in the spaces is reproduced exactly. Small
sizes (unit tests); the measurements at size are in the plan note.
"""

import logging

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_multi_space_scheme import (
    taylor_hood_container,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)
xp = scimba.xp

SIDES = ("west", "east", "south", "north")
QUAD = UnitSquareTensorized(dim=2, order=4)

# Built once and shared: closures are part of the treedef (patches group).
_LOCAL = {
    (order, out_dim): (
        lambda y, i, m, o=order, d=out_dim: local_lagrange_basis(
            y, i, m, order=o, out_dim=d
        ),
        lambda y, i, m, o=order, d=out_dim: local_lagrange_basis_by_logical(
            y, i, m, order=o, out_dim=d
        ),
    )
    for order, out_dim in ((2, 2), (1, 1))
}


def _space(mesh, order, out_dim, kind):
    local, by_logical = _LOCAL[(order, out_dim)]
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=out_dim,
        mesh=mesh,
        basis_type=kind,
        local_basis=local,
        local_basis_by_logical=by_logical,
    )
    return VariablesFE(basis=basis, nb_variables=out_dim, dof_map=LagrangeDofMap)


def _taylor_hood(mesh):
    return [_space(mesh, 2, 2, "field"), _space(mesh, 1, 1, "scalar")]


# -- the exact solution: u in Q2 divergence free, p in Q1 -------------------------


def _u_poly(x):
    return xp.stack([2.0 * x[0] ** 2 * x[1], -2.0 * x[0] * x[1] ** 2])


def _f_poly(x):
    # -Delta u + grad p, p = x y
    return xp.stack([-3.0 * x[1], 5.0 * x[0]])


def _f_smooth(x):
    return xp.stack([xp.sin(3.0 * x[1]), x[0] * xp.cos(x[1])])


def _zero(x):
    return xp.zeros(2)


def _model(f, datum, sides=SIDES):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", StokesWeakForm(dim=2, f=f))
    for side in sides:
        model.add_boundary_condition(f"0/{side}", Dirichlet(datum))
    return model


def _block(n):
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    macro = MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    return BlockStructuredMesh(macro, n, QUAD)


def _scale(block, patch):
    held = physical_boundary_sides(block.macro, patch)
    return [1.0 if side in held else 0.0 for side in SIDES]


_FORMS = {
    "poly": (StokesWeakForm(dim=2, f=_f_poly), _u_poly),
    "smooth": (StokesWeakForm(dim=2, f=_f_smooth), None),
}


def _container(n, case="poly", block=None):
    form, datum = _FORMS[case]
    return taylor_hood_container(_block(n) if block is None else block, form, datum)


_POINTS = xp.asarray(np.random.default_rng(0).uniform(0.02, 0.98, (20, 2)))


def _fields(container):
    u = np.asarray(container.space(0).variables.evaluate(_POINTS)).reshape(-1, 2)
    p = np.asarray(container.space(1).variables.evaluate(_POINTS)).reshape(-1)
    return u, p


def _modulo_mean(p):
    return p - p.mean()


# -- P0: the views ----------------------------------------------------------------


def test_the_velocity_view_holds_the_sites_of_a_velocity_container():
    """Space 0's container (views of the multi-space patches) has the Dirichlet
    sites of a one-space velocity container built on the same patches; the
    pressure, held nowhere, has none."""
    block = _block(2)
    container = _container(2, block=block)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", VectorLaplacianWeakForm(dim=2))
    for side in sorted(SIDES):  # the container's order of the sites
        model.add_boundary_condition(f"0/{side}", Dirichlet(_u_poly))
    held = [physical_boundary_sides(block.macro, q) for q in range(2)]
    velocity = ConformingBlockStructuredFEscheme(
        block,
        [
            EllipticFEscheme(
                model,
                _space(mesh, 2, 2, "field"),
                boundary_scale=[float(s in held[q]) for s in sorted(SIDES)],
            )
            for q, mesh in enumerate(block.meshes)
        ],
    )
    view = container.space(0)
    assert view.n_nodes_global == velocity.n_nodes_global
    np.testing.assert_array_equal(
        view._boundary_node_indices, velocity._boundary_node_indices
    )
    np.testing.assert_array_equal(
        view._dirichlet_plan().nodes, velocity._dirichlet_plan().nodes
    )
    assert container.space(1)._dirichlet_plan() is None
    assert container.group_members == view.group_members == ((0, 1),)


# -- P1: Lagrange Q2/Q1 -------------------------------------------------------------


def test_taylor_hood_reproduces_a_polynomial_solution():
    """``u`` in Q2 (divergence free, held on the boundary), ``p = x y`` in Q1:
    exact up to the pressure's constant. Measured 1.4e-14 (u), 6.6e-14 (p)."""
    block = _block(2)
    container = _container(2, block=block)
    flat, report = container.solve_linear(
        tol=1e-13, return_report=True, max_iter_linear=1000
    )
    assert bool(report.converged)
    u, p = _fields(container)
    exact = np.asarray(scimba.vmap(_u_poly)(_POINTS))
    assert np.abs(u - exact).max() < 1e-10
    p_exact = np.asarray(_POINTS[:, 0] * _POINTS[:, 1])
    assert np.abs(_modulo_mean(p) - _modulo_mean(p_exact)).max() < 1e-10
    # the discrete mean is the exact one: p_h - mean(p_h) = x y - 1/4
    mean = float(container.pressure_mean(flat, _lagrange_mass(block)))
    assert np.abs(p - mean - (p_exact - 0.25)).max() < 1e-10


def test_the_two_patches_solve_the_single_box_problem():
    """The glued spaces are those of the ``2n x n`` mesh: the same solution."""
    n = 2
    container = _container(n, "smooth")
    container.solve_linear(tol=1e-13, max_iter_linear=1000)
    mesh = Mesh(
        dim=2,
        n_cells=(2 * n, n),
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    model = _model(_f_smooth, _zero, sides=("boundary",))
    single = EllipticSaddleScheme(model, _taylor_hood(mesh))
    EllipticSaddleScheme.solve(single, tol=1e-13, max_iter_linear=2000)
    u, p = _fields(container)
    u_ref = np.asarray(single.variables_list[0].evaluate(_POINTS)).reshape(-1, 2)
    p_ref = np.asarray(single.variables_list[1].evaluate(_POINTS)).reshape(-1)
    assert np.abs(u - u_ref).max() < 1e-10
    assert np.abs(_modulo_mean(p - p_ref)).max() < 1e-10


def test_blocks_apply_the_jacobian_and_the_rows_sum_to_it():
    """``_block_apply`` from the element matrices is the JVP of the residual,
    and ``block_row_apply`` over all columns is its rows (what a block sweep
    reads)."""
    container = _container(2)
    zeros = container._initial_dofs()
    blocks = type(container).element_matrices(container, zeros)
    v = xp.asarray(np.random.default_rng(1).normal(size=container.n_dofs))
    applied = np.asarray(type(container)._block_apply(container, blocks, v))
    jvp = np.asarray(
        scimba.jvp(
            lambda d: type(container)._assembly_scheme_pure(container, d),
            (zeros,),
            (v,),
        )[1]
    )
    assert np.abs(applied - jvp).max() < 1e-12 * np.abs(jvp).max()
    rows = np.concatenate(
        [
            np.asarray(type(container).block_row_apply(container, blocks, v, k))
            for k in range(2)
        ]
    )
    assert np.abs(rows - applied).max() < 1e-12 * np.abs(applied).max()


def _compiled(fn):
    seen = []

    class _Count(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("Compiling"):
                seen.append(1)

    logger = logging.getLogger("jax")
    handler, level = _Count(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            fn()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return len(seen)


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def test_the_compile_count_of_a_solve_does_not_grow_with_the_cells():
    """Build and solve at 3 then 6 cells per patch: a new size compiles a
    bounded number of programs, no more than the first one, and the same size
    built again compiles nothing."""

    def run(n):
        def go():
            _container(n).solve_linear(tol=1e-8)

        return _compiled(go)

    counts = [run(3), run(6), run(6)]
    # measured [19, 10, 0] in a fresh process (the first size also compiles
    # the size-independent programs)
    assert counts[1] <= min(counts[0], 12) and counts[2] == 0, counts


# -- P2: the spline pair (S^{3,1})^2 x S^{2,1} ---------------------------------------


def _affine(p, params):
    return params[0:2] + p[0] * params[2:4] + p[1] * params[4:6]


def _spline_boxes(n):
    """The same two boxes as spline patches (``_two_boxes`` of
    test_spline_derham_multipatch.py), quadrature exact for degree 3."""
    from scimba_jax.mapping.macro_mesh import Segment
    from scimba_jax.mapping.quad_mappings import FunctionQuadMapping

    a = FunctionQuadMapping(_affine, np.r_[0.0, 0.0, 0.5, 0.0, 0.0, 1.0])
    b = FunctionQuadMapping(_affine, np.r_[0.5, 0.0, 0.5, 0.0, 0.0, 1.0])
    macro = MacroMesh.from_segments([a, b], [Segment(0, 1, (0, 1), 1, 3, (0, 1))])
    g = np.linspace(0.0, 1.0, n + 1)
    return BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=5), breaks=[(g, g)] * 2
    )


_STOKES_POLY = StokesWeakForm(dim=2, f=_f_poly)


def _spline_container(n, form=_STOKES_POLY, datum=_u_poly):
    from scimba_jax.linear_approximation.basis.spline_multipatch import (
        SplineDeRham,
        saddle_container,
    )

    mesh = _spline_boxes(n)
    pressure = SplineDeRham(mesh, 2, 1)
    container = saddle_container(SplineDeRham(mesh, 3, 1), pressure, form, datum)
    return container, pressure


def test_the_spline_pair_reproduces_a_polynomial_solution():
    """The pair holds Q2 x Q1: exact, the inhomogeneous datum collocated in the
    glued space. Measured 1.4e-13 (u), 2.4e-12 (p). (The single-box comparison
    of the Lagrange pair has no spline analogue here: the glued space is C0
    across the interface, the single patch C^1.)"""
    container, _ = _spline_container(2)
    _, report = container.solve_linear(
        tol=1e-13, return_report=True, max_iter_linear=1000
    )
    assert bool(report.converged)
    u, p = _fields(container)
    exact = np.asarray(scimba.vmap(_u_poly)(_POINTS))
    assert np.abs(u - exact).max() < 1e-10
    p_exact = np.asarray(_POINTS[:, 0] * _POINTS[:, 1])
    assert np.abs(_modulo_mean(p) - _modulo_mean(p_exact)).max() < 1e-10


def inf_sup_values(container, mass):
    """``lambda(M_p^-1 B A^-1 B^T)`` on the free velocities, dense, ascending.

    Args:
        container: A two-space (velocity, pressure) container.
        mass: The pressure mass container.

    Returns:
        The generalised eigenvalues (``beta^2``); the constants give the zero.
    """
    import scipy.linalg

    zeros = container._initial_dofs()
    jac = np.asarray(
        scimba.jacfwd(lambda d: type(container)._assembly_scheme_pure(container, d))(
            zeros
        )
    )
    n_u = container._dof_sizes[0]
    a = jac[:n_u, :n_u]
    free = ~np.all(np.abs(a - np.eye(n_u)) < 1e-14, axis=1)
    b = jac[n_u:, :n_u][:, free]
    schur = b @ np.linalg.solve(a[np.ix_(free, free)], b.T)
    blocks = type(mass).element_matrices(mass, mass._initial_dofs())
    dense = np.asarray(
        scimba.vmap(lambda e: type(mass)._block_apply(mass, blocks, e))(
            xp.eye(mass.n_dofs)
        )
    ).T
    return scipy.linalg.eigh(0.5 * (schur + schur.T), dense, eigvals_only=True)


def test_the_spline_pair_on_two_patches_is_inf_sup_stable():
    """``lambda(M_p^-1 B A^-1 B^T)`` on the free velocities, dense: the
    constants as only kernel and ``beta = sqrt(lambda_2)``, measured 0.471 at
    2 and 0.469 at 4 cells per patch (0.46 on one patch,
    test_spline_interface_check.py)."""
    from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
        MassWeakForm,
    )

    container, pressure = _spline_container(2)
    mass = pressure.container("h1", MassWeakForm(dim=2), essential=False)
    values = inf_sup_values(container, mass)
    assert abs(values[0]) < 1e-10 * values[-1]
    assert float(np.sqrt(values[1])) > 0.4, values[:3]


def test_an_unstable_spline_taylor_hood_pair_is_refused():
    """The maximal-smoothness pair ``(S^{3,2})^2 x S^{2,1}`` (a corner pressure
    mode, test_spline_interface_check.py) and a degree gap of two are refused;
    the message names the stable velocity."""
    from scimba_jax.linear_approximation.basis.spline_multipatch import (
        SplineDeRham,
        saddle_container,
    )

    mesh = _spline_boxes(2)
    pressure = SplineDeRham(mesh, 2, 1)
    for velocity in (SplineDeRham(mesh, 3, 2), SplineDeRham(mesh, 4, 1)):
        with pytest.raises(ValueError, match=r"SplineDeRham\(mesh, 3, 1\)"):
            saddle_container(velocity, pressure, _STOKES_POLY, _u_poly)


# -- P3: the block Schur preconditioner -----------------------------------------------


def _velocity_model():
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", VectorLaplacianWeakForm(dim=2))
    for side in SIDES:
        model.add_boundary_condition(f"0/{side}", Dirichlet(_zero))
    return model


_VELOCITY_MODEL = _velocity_model()
_MASS_MODEL = None


def _lagrange_velocity(n):
    block = _block(int(np.atleast_1d(n)[0]))
    return ConformingBlockStructuredFEscheme(
        block,
        [
            EllipticFEscheme(
                _VELOCITY_MODEL,
                _space(mesh, 2, 2, "field"),
                boundary_scale=_scale(block, q),
            )
            for q, mesh in enumerate(block.meshes)
        ],
    )


def _lagrange_mass(block):
    from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
        MassWeakForm,
    )

    global _MASS_MODEL
    if _MASS_MODEL is None:
        _MASS_MODEL = AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2))
    return ConformingBlockStructuredFEscheme(
        block,
        [
            EllipticFEscheme(_MASS_MODEL, _space(mesh, 1, 1, "scalar"))
            for mesh in block.meshes
        ],
    )


_VECTOR_LAPLACIAN = VectorLaplacianWeakForm(dim=2)


def _spline_velocity(n):
    from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham

    mesh = _spline_boxes(int(np.atleast_1d(n)[0]))
    return SplineDeRham(mesh, 3, 1).container("h1", _VECTOR_LAPLACIAN, out_dim=2)


def _spline_smoother():
    """Chebyshev over additive cell-closure Schwarz: damped Jacobi
    (``omega = 2/3``) is not a smoother of the cubic vector splines on these
    patches (``lambda(B A)`` of the cycle reaches -1.24 at 8 cells per patch;
    0.91 to 1 with this one)."""
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz
    from scimba_jax.linear_approximation.solvers.smoothers import (
        ChebyshevSmoother,
        cell_closure_patches,
    )

    return ChebyshevSmoother(
        lower_fraction=None,
        inner=Schwarz(
            patches=cell_closure_patches,
            combine="additive",
            local_solver="inverse",
            scaling="multiplicity",
        ),
    )


def _schur_solver(container, velocity_of, smoother, mass, n, degree=8):
    """MINRES, block diagonal: a V-cycle on the velocity container hierarchy
    (coarsest 2 cells per patch, Galerkin coarse levels) frozen on the solved
    container's velocity block; on the pressure, Chebyshev on the mass
    container, or ``mass`` itself when it is already a block inverse."""
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schur import (
        AbstractBlockInverse,
        BlockSchurPreconditioner,
        ChebyshevInverse,
        MultigridInverse,
        ScaledInverse,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    levels = int(np.log2(n // 2)) + 1
    mg = MG(
        build_hierarchy_structured(
            velocity_of, (n, n), levels, coarse_blocks="galerkin"
        ),
        smoother,
    )
    velocity = MultigridInverse.frozen_component(
        mg, container, container._initial_dofs(), 0
    )
    pc = BlockSchurPreconditioner(
        sweep=[0, 1],
        inverses={
            0: velocity,
            1: mass
            if isinstance(mass, AbstractBlockInverse)
            else ScaledInverse(ChebyshevInverse(mass, degree), 1.0),
        },
        mode="jacobi",
    )
    return LinearKrylov(
        tol=1e-8, cg_solver="minres", preconditioner=pc, max_iter_linear=300
    ), mg


def _taylor_hood_counts(sizes):
    """MINRES iterations of the block-Schur solve (Lagrange Q2/Q1, damped Jacobi
    V-cycle) at each size."""
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )

    counts = []
    for n in sizes:
        block = _block(n)
        container = _container(n, "smooth", block=block)
        solver, _ = _schur_solver(
            container,
            _lagrange_velocity,
            DampedJacobiSmoother(omega=2.0 / 3.0),
            _lagrange_mass(block),
            n,
        )
        _, report = type(container).solve_pure(container, solver=solver)
        assert bool(report.converged)
        counts.append(int(report.n_linear))
    return counts


def _spline_pair_counts(sizes):
    """MINRES iterations of the block-Schur solve on the spline pair
    (Chebyshev-Schwarz V-cycle; on the pressure the glued weight-adjusted
    Kronecker mass inverse ``PatchMassInverse``). At the first size the
    velocity cycle on the frozen block is checked symmetric (5e-16)."""
    from scimba_jax.linear_approximation.solvers.schur import OperatorInverse
    from scimba_jax.linear_approximation.solvers.spline_hodge import (
        PatchMassInverse,
    )

    counts = []
    for n in sizes:
        container, pressure = _spline_container(
            n, StokesWeakForm(dim=2, f=_f_smooth), _zero
        )
        mass = OperatorInverse(
            PatchMassInverse(pressure, "h1", broken=False), parameter_free=True
        )
        solver, _ = _schur_solver(
            container, _spline_velocity, _spline_smoother(), mass, n
        )
        _, report = type(container).solve_pure(container, solver=solver)
        assert bool(report.converged)
        counts.append(int(report.n_linear))
        if n == sizes[0]:
            mg = solver.preconditioner.inverses[0].mg
            size = mg.hierarchy.finest.n_dofs
            cycle = scimba.jit(lambda r, _mg=mg, _n=size: _mg.cycle(xp.zeros(_n), r))
            matrix = np.asarray(scimba.vmap(cycle)(xp.eye(size))).T
            assert np.linalg.norm(matrix - matrix.T) < 1e-12 * np.linalg.norm(matrix)
    return counts


def test_block_schur_on_taylor_hood_converges_on_the_smallest_hierarchy():
    """Lagrange Q2/Q1, damped Jacobi V-cycle, 4 cells per patch (the smallest
    two-level hierarchy): MINRES converges. The count flat in h (47, 52, 52 at
    4, 8, 16 cells) is the benchmark."""
    (count,) = _taylor_hood_counts((4,))
    assert count <= 60, count


def test_block_schur_on_the_spline_pair_converges_with_a_symmetric_cycle():
    """The spline pair, Chebyshev-Schwarz V-cycle, 4 cells per patch: MINRES
    converges and the velocity cycle is symmetric. The count flat in h (35, 33,
    35 at 4, 8, 16 cells) is the benchmark."""
    (count,) = _spline_pair_counts((4,))
    assert count <= 45, count


# -- P4: a batch of viscosities -------------------------------------------------------

_BATCH: dict = {}


def _viscosity(scheme):
    """The factor of the pressure block, ``S^-1 ~ nu M_p^-1``, read per member."""
    return scheme.pde.weak_form.viscosity


def _nu_container(_shared, nu):
    from scimba_jax.linear_approximation.basis.spline_multipatch import (
        saddle_container,
    )

    form = StokesWeakForm(dim=2, f=_f_smooth, viscosity=nu)
    return saddle_container(_BATCH["velocity"], _BATCH["pressure"], form)


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def test_a_batch_of_viscosities_equals_the_loop_without_recompiling():
    """``solve_pure_batch`` over ``nu`` on the spline pair (4 cells per patch):
    the container is built inside the trace from a concrete stand-in, the
    velocity cycle is rebuilt on each member's block (``per_solve``), the
    pressure mass inverse is scaled by each member's ``nu``. Equal to the loop
    (measured 7e-16 on u, 8e-16 on p) with 82 MINRES iterations for every
    ``nu`` (the preconditioner follows the scaling), and no compilation for
    new values."""
    from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
    from scimba_jax.linear_approximation.solvers.schur import (
        BlockSchurPreconditioner,
        ChebyshevInverse,
        MultigridInverse,
        ScaledInverse,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
        MassWeakForm,
    )

    n = 4
    mesh = _spline_boxes(n)
    _BATCH.update(velocity=SplineDeRham(mesh, 3, 1), pressure=SplineDeRham(mesh, 2, 1))
    reference = _nu_container(None, xp.asarray(1.0))
    mg = MG(
        build_hierarchy_structured(
            _spline_velocity, (n, n), 2, coarse_blocks="galerkin"
        ),
        _spline_smoother(),
    )
    velocity = MultigridInverse.frozen_component(
        mg, reference, reference._initial_dofs(), 0
    )
    mass = ChebyshevInverse(
        _BATCH["pressure"].container("h1", MassWeakForm(dim=2), essential=False),
        16,
        parameter_free=True,
    )
    preconditioner = per_solve(
        BlockSchurPreconditioner(
            [0, 1], {0: velocity, 1: ScaledInverse(mass, _viscosity)}, mode="jacobi"
        )
    )
    solver = LinearKrylov(
        tol=1e-12,
        cg_solver="minres",
        preconditioner=preconditioner,
        max_iter_linear=400,
    )
    cls = type(reference)

    @scimba.jit
    def batch(viscosities):
        return cls.solve_pure_batch(_nu_container, None, viscosities, solver=solver)

    viscosities = xp.asarray([0.5, 4.0])
    dofs, report = batch(viscosities)
    assert bool(np.all(np.asarray(report.converged)))
    for b, nu in enumerate(np.asarray(viscosities)):
        one, _ = cls.solve_pure(_nu_container(None, xp.asarray(nu)), solver=solver)
        np.testing.assert_allclose(
            np.asarray(dofs[b]), np.asarray(one), atol=1e-12, rtol=0.0
        )
    assert _compiled(lambda: batch(xp.asarray([2.0, 3.0]))) == 0
