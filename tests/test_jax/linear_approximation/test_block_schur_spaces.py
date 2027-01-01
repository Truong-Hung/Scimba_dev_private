"""``BlockSchurPreconditioner`` over the SPACES of a multi-space scheme.

The sweep was written for the components of one nodal space (the current
hole); a saddle point has two spaces that do not share their nodes (Taylor-Hood
Q2 velocity, Q1 pressure). What is checked here, on the smallest problems that
exercise it:

* the multi-space ``block_row_apply`` -- what a visit reads -- sums, over the
  columns, to the scheme's own ``_block_apply``, FEM and DG;
* on Stokes with the EXACT inverses of the velocity block and of the Schur
  complement, the three classical forms come out of the sweep ORDER alone,
  with the spectra the theory gives: the block LU (``[u, p, u]``) is the exact
  inverse, the block-triangular (``[p, u]``) has every eigenvalue at 1 and
  ``(T - I)^2 = 0`` (Krylov in two iterations), the block-diagonal
  (``[u, p]``, ``mode="jacobi"``) has three eigenvalues (Murphy, Golub &
  Wathen 2000).

Dirichlet on three sides, natural outflow on the east one: the pressure is
then determined, so the Schur complement is invertible.
"""

import numpy as np
import pytest
from test_jax.linear_approximation.test_multi_space_block_linearization import (
    _dg_system,
)

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    DenseInverse,
    _setup_element_matrices,
    block_layout,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

U, P = 0, 1


def _space(mesh, order, out_dim, basis_type):
    return lagrange_space(
        mesh,
        order,
        out_dim,
        basis_type=basis_type,
        by_logical=False,
        dof_map=LagrangeDofMap,
    )


def _stokes(n_cells=3):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", StokesWeakForm(dim=2, f=lambda x: scimba.xp.array([1.0, x[0]]))
    )
    for side in ("west", "north", "south"):
        model.add_boundary_condition(
            f"0/{side}", Dirichlet(lambda x: scimba.xp.zeros(2))
        )
    return EllipticSaddleScheme(
        model,
        [_space(mesh, 2, 2, "field"), _space(mesh, 1, 1, "scalar")],
    )


@pytest.fixture(scope="module")
def stokes():
    scheme = _stokes()
    zeros = scheme._initial_dofs()
    residual = lambda d: type(scheme)._assembly_scheme_pure(scheme, d)  # noqa: E731
    jacobian = np.asarray(scimba.jacfwd(residual)(zeros))
    n_u = int(scheme._dof_sizes[U])
    a = jacobian[:n_u, :n_u]
    b_up = jacobian[:n_u, n_u:]
    b_pu = jacobian[n_u:, :n_u]
    schur = jacobian[n_u:, n_u:] - b_pu @ np.linalg.solve(a, b_up)
    inverses = {
        U: DenseInverse(factors=scimba.scipy.linalg.lu_factor(scimba.xp.asarray(a))),
        P: DenseInverse(
            factors=scimba.scipy.linalg.lu_factor(scimba.xp.asarray(schur))
        ),
    }
    return scheme, zeros, jacobian, inverses


def _preconditioned(stokes, sweep, mode="gauss_seidel"):
    """``T = M^-1 J`` as a dense matrix, M being the sweep."""
    scheme, zeros, jacobian, inverses = stokes
    pc = BlockSchurPreconditioner(sweep=sweep, inverses=inverses, mode=mode)
    apply = scimba.jit(pc.build(scheme, zeros, None, None))
    columns = scimba.vmap(apply)(scimba.xp.asarray(jacobian.T))
    return np.asarray(columns).T


def test_fem_rows_sum_to_the_block_product(stokes):
    scheme, zeros, _, _ = stokes
    blocks = _setup_element_matrices(scheme, zeros)
    x = scimba.random.normal(scimba.random.key(0), zeros.shape)

    full = type(scheme)._block_apply(scheme, blocks, x)
    rows = [type(scheme).block_row_apply(scheme, blocks, x, eq) for eq in (U, P)]
    assert float(scimba.xp.abs(scimba.xp.concatenate(rows) - full).max()) < 1e-12
    # One column only: the other space's contribution, nothing else -- on a
    # vector whose own block is zero, as the sweep hands it (the constrained
    # rows return `x` there, i.e. zero).
    n_u = scheme._dof_sizes[U]
    x_no_u = scimba.xp.concatenate([scimba.xp.zeros(n_u), x[n_u:]])
    only_p = type(scheme).block_row_apply(scheme, blocks, x_no_u, U, (P,))
    expected = type(scheme)._block_apply(scheme, blocks, x_no_u)[:n_u]
    assert float(scimba.xp.abs(only_p - expected).max()) < 1e-12


def test_dg_rows_sum_to_the_block_product():
    scheme = _dg_system((1, 2), 2, "blocks")
    zeros = scheme._initial_dofs()
    # Through the jitted setup assembly: eager, `element_matrices` compiled
    # every operation on its own (1 297 compilations, 19 s).
    blocks = _setup_element_matrices(scheme, zeros)
    x = scimba.random.normal(scimba.random.key(1), zeros.shape)

    full = type(scheme)._block_apply(scheme, blocks, x)
    rows = [type(scheme).block_row_apply(scheme, blocks, x, eq) for eq in (0, 1)]
    assert float(scimba.xp.abs(scimba.xp.concatenate(rows) - full).max()) < 1e-12
    layout = block_layout(scheme, zeros)
    cells, couplings = layout.diagonal_block(blocks, 1)
    assert cells.shape[1] == cells.shape[3] == 9  # the Q2 space's own block


def test_block_lu_is_the_exact_inverse(stokes):
    t = _preconditioned(stokes, [U, P, U])
    # 1e-13 measured: an exact factorisation, sweep by sweep.
    assert np.abs(t - np.eye(t.shape[0])).max() < 1e-9


def test_block_triangular_has_minimal_polynomial_of_degree_two(stokes):
    t = _preconditioned(stokes, [P, U])
    identity = np.eye(t.shape[0])
    assert np.abs(t - identity).max() > 1e-3  # not the inverse...
    assert np.abs((t - identity) @ (t - identity)).max() < 1e-9  # ...but nilpotent


def test_block_diagonal_has_three_eigenvalues(stokes):
    t = _preconditioned(stokes, [U, P], mode="jacobi")
    eigenvalues = np.linalg.eigvals(t)
    distinct = []
    for value in eigenvalues:
        if all(abs(value - known) > 1e-6 for known in distinct):
            distinct.append(value)
    # 1 and the two roots of l^2 - l - 1 = 0 for diag(A, -S); with the Schur
    # complement of THIS sign convention the pair is (1 +- i sqrt(3)) / 2.
    assert len(distinct) == 3
    assert any(abs(value - 1.0) < 1e-6 for value in distinct)


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        BlockSchurPreconditioner(sweep=[0], inverses={0: None}, mode="sor")


# ── The velocity cycle and the preconditioned Stokes solve ──────────────────


def _velocity_scheme(n_cells):
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
        VectorLaplacianWeakForm,
    )

    mesh = Mesh(
        dim=2,
        n_cells=tuple(n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        VectorLaplacianWeakForm(dim=2), dirichlet=lambda x: scimba.xp.zeros(2)
    )
    return EllipticFEscheme(model, _space(mesh, 2, 2, "field"))


def test_constrained_dofs_are_flat_for_a_vector_space():
    """Nodes expanded to every component: a two-component node owns two dofs.

    Used as node indices on a flat ``n_nodes * 2`` vector, they zeroed the
    wrong entries and left the boundary free -- the Galerkin coarse operator
    came out 14 % asymmetric on its free dofs.
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    scheme = _velocity_scheme((2, 2))
    constrained = level_from_scheme(scheme).constrained
    nodes = np.asarray(scheme._boundary_node_indices)
    assert scimba.xp.size(constrained) == 2 * scimba.xp.size(nodes)
    assert set(constrained.tolist()) == set(
        (2 * nodes).tolist() + (2 * nodes + 1).tolist()
    )


def test_the_velocity_vcycle_is_symmetric():
    """V(2,2) with strong Dirichlet: symmetric, which MINRES requires.

    Two things made it 1.4e-2 asymmetric: the constrained dofs above, and the
    residual restricted without being zeroed on them (fine AND coarse side).
    """
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    hierarchy = build_hierarchy_structured(_velocity_scheme, (4, 4), 2)
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    n = hierarchy.finest.n_dofs
    cycle = scimba.jit(lambda r: mg.cycle(scimba.xp.zeros(n), r))
    matrix = np.asarray(scimba.vmap(cycle)(scimba.xp.eye(n))).T
    # 3.7e-16 measured.
    assert np.linalg.norm(matrix - matrix.T) / np.linalg.norm(matrix) < 1e-12


def test_preconditioned_stokes_iterations_are_flat_in_h():
    """Block-diagonal + MINRES and block-triangular + FGMRES on one 8x8 mesh.

    Measured on 8x8: 29 MINRES iterations; on 16x16: 31 MINRES, 17 FGMRES
    (flat in h). The 8x8 -> 16x16 flatness is a study, kept out of the tests;
    here only a bound on the 8x8 counts.
    """
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schur import (
        ChebyshevInverse,
        MultigridInverse,
        ScaledInverse,
    )
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
        MassWeakForm,
    )

    counts = {"minres": [], "fgmres": []}
    for n_cells in (8,):
        mesh = Mesh(
            dim=2,
            n_cells=(n_cells, n_cells),
            ref_quad=UnitSquareTensorized(dim=2, order=4),
            mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
        )
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form(
            "main", StokesWeakForm(dim=2, f=lambda x: scimba.xp.array([x[1], -x[0]]))
        )
        model.add_boundary_condition(
            "0/boundary", Dirichlet(lambda x: scimba.xp.zeros(2))
        )
        scheme = EllipticSaddleScheme(
            model, [_space(mesh, 2, 2, "field"), _space(mesh, 1, 1, "scalar")]
        )
        zeros = scheme._initial_dofs()
        hierarchy = build_hierarchy_structured(
            _velocity_scheme, (n_cells, n_cells), int(np.log2(n_cells // 4)) + 1
        )
        mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0))
        velocity = MultigridInverse.frozen_component(mg, scheme, zeros, U)
        mass = ChebyshevInverse(
            EllipticFEscheme(
                AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)),
                _space(mesh, 1, 1, "scalar"),
            )
        )
        for krylov, sweep, mode, sign in (
            ("minres", [U, P], "jacobi", 1.0),
            ("fgmres", [P, U], "gauss_seidel", -1.0),
        ):
            pc = BlockSchurPreconditioner(
                sweep=sweep,
                inverses={U: velocity, P: ScaledInverse(mass, sign)},
                mode=mode,
            )
            solver = LinearKrylov(
                tol=1e-8, cg_solver=krylov, preconditioner=pc, max_iter_linear=500
            )
            _, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
            assert bool(report.converged)
            counts[krylov].append(int(report.n_linear))
    assert counts["minres"][0] <= 38, counts  # 29 measured + 30 %
    for krylov, (fine,) in counts.items():
        assert fine < 60, (krylov, fine)


# ── One stored operator, read by the solve and by the preconditioner ────────


@pytest.mark.parametrize("scale", [None, 0.25])
def test_the_block_diagonal_is_the_triplets_diagonal(stokes, scale):
    """``diagonal_from_blocks`` (what a Jacobi smoother reads) is the
    ``rows == cols`` part of ``coo_from_blocks``, blends included (a partly
    released Dirichlet side on the one-space scheme). Measured: 0.0."""
    if scale is None:
        scheme, zeros, _, _ = stokes
    else:
        from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
            EllipticFEscheme,
        )

        base = _velocity_scheme((2, 3))
        scheme = EllipticFEscheme(base.pde, base.variables, boundary_scale=[scale])
        zeros = scheme._initial_dofs()
    blocks = _setup_element_matrices(scheme, zeros)
    values, rows, cols = type(scheme).coo_from_blocks(scheme, blocks)
    rows, cols = np.asarray(rows), np.asarray(cols)
    expected = np.zeros(int(scimba.xp.size(zeros)))
    np.add.at(expected, rows[rows == cols], np.asarray(values)[rows == cols])
    diagonal = np.asarray(type(scheme).diagonal_from_blocks(scheme, blocks))
    assert np.abs(diagonal - expected).max() < 1e-13 * np.abs(expected).max()


def test_a_pinned_affine_operator_is_shared_with_the_velocity_cycle():
    """``pin_affine_operator``: the frozen velocity cycle reads the scheme's
    own velocity block (the same array, not a copy) and the solve assembles
    nothing; the solution is the unpinned one (measured: 1.6e-25 relative)."""
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schur import (
        ChebyshevInverse,
        MultigridInverse,
        ScaledInverse,
    )
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
        MassWeakForm,
    )

    hierarchy = build_hierarchy_structured(_velocity_scheme, (8, 8), 2)
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0))
    mesh = Mesh(
        dim=2,
        n_cells=(8, 8),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    mass = ChebyshevInverse(
        EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)),
            _space(mesh, 1, 1, "scalar"),
        )
    )
    solutions = []
    for pinned in (False, True):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form(
            "main", StokesWeakForm(dim=2, f=lambda x: scimba.xp.array([x[1], -x[0]]))
        )
        model.add_boundary_condition(
            "0/boundary", Dirichlet(lambda x: scimba.xp.zeros(2))
        )
        scheme = EllipticSaddleScheme(
            model, [_space(mesh, 2, 2, "field"), _space(mesh, 1, 1, "scalar")]
        )
        zeros = scheme._initial_dofs()
        if pinned:
            scheme.pin_affine_operator()
        velocity = MultigridInverse.frozen_component(mg, scheme, zeros, U)
        if pinned:
            assert velocity.mg.hierarchy.finest.blocks is scheme.stored_blocks[U][U]
        pc = BlockSchurPreconditioner(
            sweep=[U, P],
            inverses={U: velocity, P: ScaledInverse(mass, 1.0)},
            mode="jacobi",
        )
        solver = LinearKrylov(
            tol=1e-10, cg_solver="minres", preconditioner=pc, max_iter_linear=500
        )
        dofs, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
        assert bool(report.converged)
        solutions.append(np.asarray(dofs).reshape(-1))
    assert np.abs(solutions[0] - solutions[1]).max() < 1e-8 * np.abs(solutions[0]).max()
