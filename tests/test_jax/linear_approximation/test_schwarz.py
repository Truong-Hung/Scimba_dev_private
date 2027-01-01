"""The Schwarz framework (``solvers/schwarz``): patches, combinations, contracts.

Poisson Q1 on the unit square (and an unstructured disk for the bisection):
the decompositions by mesh kind, the closure and interior DOF rules, the two
local solvers, the transpose, and the three uses (preconditioner, smoother,
solver).
"""

import os

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import (
    linear_solve,
    preconditioner_for,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    GeometricCoarse,
    PatchSet,
    Schwarz,
    Subdomains,
    VertexStars,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

jax.config.update("jax_enable_x64", True)


# Module-level data: part of the compile key, a fresh closure per scheme
# would recompile the solve for every scheme built.
def _unit_source(x):
    return scimba.xp.ones(())


def _rough_source(x):
    return scimba.xp.sin(13 * x[0]) * scimba.xp.cos(7 * x[1]) + x[0]


def _zero(x):
    return scimba.xp.zeros(1)


def _poisson(n=16, order=1, rough=False):
    """Q1 Poisson; ``rough``: an oscillating source (a smooth one converges
    in a dozen unpreconditioned CG iterations, too few to compare)."""
    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    pde = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_rough_source if rough else _unit_source),
        dirichlet=_zero,
    )
    return EllipticFEscheme(
        pde, lagrange_space(mesh, order, by_logical=False, value_equal=True)
    )


def _matvec(scheme):
    dofs = scheme._initial_dofs().reshape(-1)
    fn = scimba.jit(
        lambda v: scimba.jvp(
            lambda d: EllipticFEscheme._assembly_scheme_pure(scheme, d), (dofs,), (v,)
        )[1]
    )
    return fn


# -- patches ------------------------------------------------------------------


def test_cartesian_boxes_grown_by_one_layer():
    """2 x 2 boxes of 8 x 8 cells, one layer of face neighbours more: 9 x 9
    cells but the diagonal one (a layer is face neighbours, not vertex ones)."""
    scheme = _poisson(16)
    cells = Subdomains(parts=(2, 2), overlap=1).cells(scheme)
    assert len(cells) == 4
    assert all(len(c) == 80 for c in cells)
    assert np.unique(np.concatenate(cells)).size == 256


def test_closure_and_interior_rules_on_a_corner_box():
    """Q1, the 8 x 8 corner box: closure 9 x 9 nodes, interior 8 x 8 (the
    artificial boundary is the far row and column)."""
    scheme = _poisson(16)
    closure = Subdomains(parts=(2, 2), overlap=0, rule="closure")(scheme)
    interior = Subdomains(parts=(2, 2), overlap=0, rule="interior")(scheme)
    assert len(closure[0]) == 81
    assert len(interior[0]) == 64
    assert set(interior[0]) <= set(closure[0])
    # without overlap, the interior DOFs of the boxes are disjoint
    every = np.concatenate(interior)
    assert np.unique(every).size == every.size


def test_the_interior_rule_reads_the_whole_table_counts_once():
    """``dofs_of_cells`` with the table's counts given (a caller with many cell
    sets computes them once) is the same as computed inside."""
    from scimba_jax.linear_approximation.solvers.schwarz.patches import (
        _cell_table,
        cells_per_dof,
        dofs_of_cells,
    )

    table = _cell_table(_poisson(8))
    everywhere = cells_per_dof(table)
    rng = np.random.default_rng(0)
    for size in (1, 4, 20):
        cells = rng.choice(table.shape[0], size, replace=False)
        alone = dofs_of_cells(table, cells, "interior")
        given = dofs_of_cells(table, cells, "interior", everywhere)
        np.testing.assert_array_equal(alone, given)


def test_bisection_of_an_unstructured_disk_is_balanced():
    """80 O-grid cells into 4 disjoint groups of 20."""
    mesh = UnstructuredMesh.from_macro_mesh(
        macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=4, order=1),
        UnitSquareTensorized(dim=2, order=3),
    )
    scheme = EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(
            LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(())),
            dirichlet=lambda x: scimba.xp.zeros(1),
        ),
        lagrange_space(
            mesh, 1, by_logical=False, dof_map=UnstructuredNodalDofMap, value_equal=True
        ),
    )
    cells = Subdomains(parts=4, overlap=0).cells(scheme)
    sizes = sorted(len(c) for c in cells)
    assert sum(sizes) == mesh.n_cells_total
    assert np.unique(np.concatenate(cells)).size == mesh.n_cells_total
    assert sizes[-1] - sizes[0] <= 1


def _disk_scheme(angle=0.0):
    """Q1 Laplacian on an O-grid disk, its nodes rotated by ``angle``."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=4, order=1)
    mesh = UnstructuredMesh.from_macro_mesh(macro, UnitSquareTensorized(dim=2, order=3))
    if angle:
        c, s = np.cos(angle), np.sin(angle)
        mesh = UnstructuredMesh(
            nodes=np.asarray(mesh.nodes) @ np.array([[c, s], [-s, c]]),
            cells=np.asarray(getattr(mesh.cells, "array", mesh.cells)),
            ref_quad=UnitSquareTensorized(dim=2, order=3),
            order=1,
        )
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(
            LaplacianWeakForm(dim=2, f=_unit_source), dirichlet=_zero
        ),
        lagrange_space(
            mesh, 1, by_logical=False, dof_map=UnstructuredNodalDofMap, value_equal=True
        ),
    )


def test_two_meshes_of_the_same_size_do_not_share_their_subdomains():
    """The topology cache keyed by the counts alone gave the rotated disk the
    first disk's bisection (same cell and DOF counts)."""
    rule = Subdomains(parts=4, overlap=1)
    schwarz = Schwarz(rule, combine="restricted")
    first, rotated = _disk_scheme(), _disk_scheme(np.pi / 2)
    n_dofs = int(scimba.xp.size(first._initial_dofs()))
    patches_first, _ = schwarz._topology(first, n_dofs)
    patches_rotated, _ = schwarz._topology(rotated, n_dofs)
    expected = PatchSet(rule(rotated), n_dofs)
    np.testing.assert_array_equal(patches_rotated.idx, expected.idx)
    assert not np.array_equal(patches_first.idx, patches_rotated.idx)


def test_partitions_of_unity():
    """``multiplicity`` sums to one per DOF, ``owner`` too, with one 1 each."""
    patches = PatchSet([np.arange(0, 6), np.arange(4, 10)], 10)
    for kind in ("multiplicity", "owner"):
        weights = patches.partition(kind)
        total = np.zeros(11)
        np.add.at(total, patches.idx, weights)
        np.testing.assert_allclose(total[:10], 1.0)


# -- the operator -------------------------------------------------------------


@pytest.mark.parametrize(
    "combine, coarse_mode",
    [
        ("additive", None),
        ("multiplicative", "hybrid"),
        ("restricted", "additive"),
    ],
)
def test_the_transpose_is_the_adjoint(combine, coarse_mode):
    """``<M^-1 x, y> = <x, M^-T y>`` for random vectors, one and two levels.

    The hybrid two-level transpose had its two projections swapped
    (``(I - A^T Q^T) M^-T (I - Q^T A^T)``): measured 50 times off on a
    Maxwell ORAS, where an adjoint solve preconditioned by it gave a wrong
    gradient.
    """
    scheme = _poisson(8)
    matvec = _matvec(scheme)
    smoother = Schwarz(
        patches=Subdomains(parts=(2, 2), overlap=1),
        combine=combine,
        coarse=None if coarse_mode is None else GeometricCoarse(_poisson(4)),
        coarse_mode="hybrid" if coarse_mode is None else coarse_mode,
    )
    dofs = scheme._initial_dofs().reshape(-1)
    op = smoother.build(scheme, dofs, None, None, operator=matvec)
    rng = np.random.default_rng(0)
    x = scimba.xp.asarray(rng.normal(size=scimba.xp.size(dofs)))
    y = scimba.xp.asarray(rng.normal(size=scimba.xp.size(dofs)))
    left = float(scimba.xp.dot(op(x), y))
    right = float(scimba.xp.dot(x, op.transpose(y)))
    assert abs(left - right) < 1e-10 * abs(left)


@pytest.mark.parametrize("coarse", [True])
def test_cg_takes_the_symmetric_sweep(coarse):
    """A multiplicative sweep as a preconditioner is not symmetric (measured
    2.5 % on the ITER Q2 strips, where CG stalled at 1e-6 after 5000
    iterations at 118k DOFs); its ``symmetric`` form (forward then adjoint
    sweep) is, to rounding, positive, and is what CG and MINRES take. Here
    (rough 16 x 16 Poisson, 4 x 4 subdomains, CG to 1e-10) forward 24 / 13,
    symmetric 16 / 11 iterations (one / two levels)."""
    scheme = _poisson(16, rough=True)
    matvec = _matvec(scheme)
    rule = Subdomains(parts=(4, 4), overlap=1)
    op = Schwarz(
        patches=rule,
        combine="multiplicative",
        coarse=GeometricCoarse(_poisson(4)) if coarse else None,
    ).build(scheme, scheme._initial_dofs().reshape(-1), None, None, operator=matvec)
    rng = np.random.default_rng(0)
    n = int(scimba.xp.size(scheme._initial_dofs()))
    x, y = (scimba.xp.asarray(rng.normal(size=n)) for _ in range(2))

    def asymmetry(f, g):
        left = float(scimba.xp.dot(f(x), y))
        return abs(left - float(scimba.xp.dot(x, g(y)))) / abs(left)

    sym = op.symmetric
    assert asymmetry(op, op) > 1e-4
    assert asymmetry(sym, sym) < 1e-12
    assert asymmetry(sym, sym.transpose) < 1e-12
    assert float(scimba.xp.dot(x, sym(x))) > 0.0
    assert preconditioner_for("lax", op) is sym
    assert preconditioner_for("minres", op) is sym
    assert preconditioner_for("bicgstab", op) is op
    b = scimba.xp.asarray(rng.normal(size=n))
    counts = [
        int(linear_solve("lax", matvec, b, 1e-10, f, 500)[1]) for f in (op.forward, sym)
    ]
    assert counts[1] < counts[0], counts


def test_lu_and_inverse_give_the_same_operator():
    scheme = _poisson(8)
    matvec = _matvec(scheme)
    dofs = scheme._initial_dofs().reshape(-1)
    r = scimba.xp.asarray(np.random.default_rng(1).normal(size=scimba.xp.size(dofs)))
    out = [
        Schwarz(
            patches=Subdomains(parts=(2, 2)), combine="additive", local_solver=solver
        ).build(scheme, dofs, None, None, operator=matvec)(r)
        for solver in ("inverse", "lu")
    ]
    np.testing.assert_allclose(out[0], out[1], atol=1e-12)


def test_single_precision_local_solves_keep_the_iteration_count():
    """``precision="float32"``: the factors in single precision, the Krylov in
    double; the count the same (measured 26 and 27 on 4^2) and the
    solution to the tolerance."""
    counts, solutions = [], []
    for precision in (None, "float32"):
        solver = LinearKrylov(
            tol=1e-10,
            cg_solver="lax",
            preconditioner=Schwarz(
                patches=Subdomains(parts=(4, 4)),
                combine="additive",
                precision=precision,
            ),
        )
        solved, report = EllipticFEscheme.solve(
            _poisson(32, rough=True), solver=solver, return_report=True
        )
        counts.append(int(report.n_linear))
        solutions.append(np.asarray(solved.variables.dofsl).reshape(-1))
    assert abs(counts[1] - counts[0]) <= 2
    scale = np.abs(solutions[0]).max()
    np.testing.assert_allclose(solutions[1], solutions[0], atol=1e-8 * scale)


def test_one_patch_over_everything_is_a_direct_solve():
    """A single subdomain holding every cell: ``M^-1 = A^-1``."""
    scheme = _poisson(6)
    matvec = _matvec(scheme)
    dofs = scheme._initial_dofs().reshape(-1)
    op = Schwarz(patches=Subdomains(parts=(1, 1), overlap=0), combine="additive").build(
        scheme, dofs, None, None, operator=matvec
    )
    b = scimba.xp.asarray(np.random.default_rng(2).normal(size=scimba.xp.size(dofs)))
    np.testing.assert_allclose(matvec(op(b)), b, atol=1e-10)


# -- the three uses -----------------------------------------------------------


def _krylov_iterations(parts, combine, cg_solver, overlap=1, coarse=None):
    """Iterations to 1e-8 on the rough 32 x 32 Poisson (None: no preconditioner)."""
    preconditioner = (
        None
        if combine is None
        else Schwarz(
            patches=Subdomains(parts=parts, overlap=overlap),
            combine=combine,
            coarse=None if coarse is None else GeometricCoarse(_poisson(parts[0])),
            coarse_mode=coarse or "hybrid",
        )
    )
    solver = LinearKrylov(tol=1e-8, cg_solver=cg_solver, preconditioner=preconditioner)
    _, report = EllipticFEscheme.solve(
        _poisson(32, rough=True), solver=solver, return_report=True
    )
    return int(report.n_linear)


def test_one_level_additive_schwarz_needs_more_iterations_with_more_subdomains():
    """CG + AS, no coarse space: the count grows with the subdomains, less with
    a wider overlap. Measured: 60 without; overlap 1: 17, 22, 25 on 2^2, 4^2,
    8^2 subdomains; overlap 2: 16, 19, 20. Run on 2^2 and 4^2 only: the growth
    up to 8^2 is a scaling study, kept out of the tests."""
    plain = _krylov_iterations(None, None, "lax")
    one = [_krylov_iterations((p, p), "additive", "lax") for p in (2, 4)]
    two = _krylov_iterations((4, 4), "additive", "lax", overlap=2)
    assert one[0] < one[1] < plain / 2
    assert two < one[1]


@pytest.mark.parametrize("mode", ["hybrid"])
def test_a_coarse_space_makes_the_count_independent_of_the_subdomains(mode):
    """Two levels, one coarse Q1 cell per subdomain. Measured: additive 17,
    17, 17 and hybrid 16, 16, 14 on 2^2, 4^2, 8^2 (one level: 17, 22, 25);
    on 64^2, 4^2 / 8^2 / 16^2, one level 30, 36, 45, hybrid 19, 15, 13.
    Run on 2^2 and 4^2 only (the 8^2 point is a scaling study)."""
    counts = [
        _krylov_iterations((p, p), "additive", "lax", coarse=mode) for p in (2, 4)
    ]
    assert max(counts) - min(counts) <= 2
    assert counts[-1] < _krylov_iterations((4, 4), "additive", "lax") - 3


def test_restricted_schwarz_preconditions_bicgstab():
    """RAS is not symmetric: BiCGStab. Measured 45 without, 11 on 4^2."""
    assert _krylov_iterations((4, 4), "restricted", "bicgstab") < (
        _krylov_iterations(None, None, "bicgstab") / 3
    )


def test_multiplicative_schwarz_as_a_stationary_solver():
    """Overlapping subdomains swept colour by colour converge on their own."""
    scheme = _poisson(8)
    matvec = _matvec(scheme)
    dofs = scheme._initial_dofs().reshape(-1)
    smoother = Schwarz(patches=Subdomains(parts=(2, 2), overlap=1))
    state = smoother.setup(scheme, dofs, matvec=matvec)
    b = scimba.xp.asarray(np.random.default_rng(3).normal(size=scimba.xp.size(dofs)))
    _, n_iter, norm = smoother.solve(state, b, matvec, tol=1e-10, max_iter=200)
    assert float(norm) < 1e-10
    assert n_iter < 100


# -- Arnold-Falk-Winther: vertex stars on RT ----------------------------------


def _hdiv_hierarchy(gamma):
    from test_jax.linear_approximation.test_multigrid_vector_element import (
        _source,
        _vector_space,
    )

    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import (
        HdivWeakForm,
    )

    def scheme(counts):
        n = int(np.atleast_1d(counts)[0])
        model = AbstractPhysicalWeakModel.from_weak_form(
            HdivWeakForm(dim=2, f=_source, gamma=gamma),
            dirichlet=lambda x: scimba.xp.zeros(2),
        )
        return EllipticFEscheme(model, _vector_space(n, "rt"))

    return build_hierarchy_structured(scheme, (8, 8), 2)


def test_vertex_stars_on_rt0_are_the_faces_around_each_vertex():
    """Quads: an interior star holds 4 faces, a free face sits in 2 stars,
    the Dirichlet faces in none."""
    from scimba_jax.linear_approximation.solvers.schwarz.patches import (
        constrained_dofs,
    )

    scheme = _hdiv_hierarchy(1.0).finest.scheme
    stars = VertexStars()(scheme)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    multiplicity = np.bincount(np.concatenate(stars), minlength=n_dofs)
    constrained = constrained_dofs(scheme)
    free = np.setdiff1d(np.arange(n_dofs), constrained)
    assert max(len(s) for s in stars) == 4
    assert np.all(multiplicity[free] == 2)
    assert np.all(multiplicity[constrained] == 0)


@pytest.mark.parametrize(
    ("label", "make", "bound"),
    [
        # measured 0.041 (gamma 1) and 0.042 (gamma 1e4) with the symmetric
        # cycle (post-sweep reversed, 2026-10-31); 0.007 / 0.009 when the
        # post-sweep repeated the pre-sweep order (a non-symmetric cycle)
        (
            "multiplicative",
            lambda: Schwarz(patches=VertexStars(), sweep_colours="coupling"),
            0.08,
        ),
        # measured 0.240 and 0.242; 0.252 at 16 x 16
        (
            "additive",
            lambda: Schwarz(patches=VertexStars(), combine="additive", omega=0.3),
            0.35,
        ),
    ],
)
def test_the_vertex_star_smoother_is_uniform_in_gamma(label, make, bound):
    """V(2, 2) on ``(u, v) + gamma (div u, div v)``, RT0: the rate does not
    move from gamma = 1 to 1e4 (a point Jacobi sits at 0.88). The sweep needs
    the coupling colours: with the overlap ones it is a block Jacobi inside a
    colour, 0.40 here and 0.75 at 16 x 16."""
    from test_jax.linear_approximation.test_multigrid_vector_element import _cycle_rate

    from scimba_jax.linear_approximation.solvers.multigrid import MG

    rates = []
    for gamma in (1.0, 1e4):
        hierarchy = _hdiv_hierarchy(gamma)
        mg = MG(hierarchy, make(), nu_pre=2, nu_post=2)
        rates.append(_cycle_rate(mg, hierarchy.finest.n_dofs))
    assert max(rates) < bound, (label, rates)
    assert abs(rates[0] - rates[1]) < 0.15 * max(rates) + 0.005, (label, rates)


# -- High contrast: the bench a spectral coarse space (GenEO) will need -------


def _channels(contrast):
    """``kappa``: one-cell channels of value ``contrast`` across the interfaces
    of a 4 x 4 decomposition of the 32 x 32 grid, stopped near the walls."""
    h = 1.0 / 32

    def band(t, c):
        return (t > c - h / 2 - 1e-12) & (t < c + 1.5 * h)

    def kappa(x):
        inside_x = (x[0] > 2 * h) & (x[0] < 1 - 2 * h)
        inside_y = (x[1] > 2 * h) & (x[1] < 1 - 2 * h)
        horizontal = (
            band(x[1], 5 * h) | band(x[1], 13 * h) | band(x[1], 21 * h)
        ) | band(x[1], 27 * h)
        vertical = band(x[0], 9 * h) | band(x[0], 19 * h)
        on = (horizontal & inside_x) | (vertical & inside_y)
        return 1.0 + (contrast - 1.0) * on

    return kappa


def _high_contrast_scheme(contrast):
    from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
        EllipticWeakForm,
    )

    scheme = _poisson(32)
    kappa = _channels(contrast)
    scheme.pde = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(
            dim=2,
            A=lambda x: kappa(x) * scimba.xp.eye(2),
            f=lambda x: scimba.xp.sin(13 * x[0]) * scimba.xp.cos(7 * x[1]) + x[0],
        ),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    return scheme


def _high_contrast_iterations(contrast, coarse):
    scheme = _high_contrast_scheme(contrast)
    preconditioner = Schwarz(
        patches=Subdomains(parts=(4, 4), overlap=1),
        combine="additive",
        coarse=GeometricCoarse(_poisson(4)) if coarse else None,
    )
    solver = LinearKrylov(tol=1e-8, preconditioner=preconditioner, max_iter_linear=500)
    _, report = EllipticFEscheme.solve(scheme, solver=solver, return_report=True)
    assert bool(report.converged)
    return int(report.n_linear)


# -- Local Neumann and Robin problems, ORAS -----------------------------------


def test_the_neumann_problems_of_a_partition_sum_to_the_operator():
    """Disjoint cell sets: ``sum_i R_i^T A_i^N R_i = A`` on the free DOFs."""
    from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
        local_problems,
    )
    from scimba_jax.linear_approximation.solvers.schwarz.patches import (
        constrained_dofs,
    )

    scheme = _poisson(8)
    rule = Subdomains(parts=(2, 2), overlap=0)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    patches = PatchSet(rule(scheme), n_dofs)
    local = np.asarray(local_problems(scheme, rule.cells(scheme), patches, robin=0.0))
    total = np.zeros((n_dofs + 1, n_dofs + 1))
    for i in range(patches.n_core):
        idx = patches.idx[i]
        total[np.ix_(idx, idx)] += local[i] * np.outer(patches.mask[i], patches.mask[i])
    matvec = _matvec(scheme)
    dense = np.asarray(scimba.vmap(matvec)(scimba.xp.eye(n_dofs))).T
    free = np.setdiff1d(np.arange(n_dofs), constrained_dofs(scheme))
    np.testing.assert_allclose(
        total[np.ix_(free, free)], dense[np.ix_(free, free)], atol=1e-12
    )


def test_the_robin_term_integrates_the_artificial_boundary():
    """``1^T M_Gamma 1`` of the interior box of a 4 x 4 split is its
    perimeter, 4 x 1/4 (no constrained DOF on it)."""
    from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
        local_problems,
    )

    scheme = _poisson(8)
    rule = Subdomains(parts=(4, 4), overlap=0)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    patches = PatchSet(rule(scheme), n_dofs)
    cells = rule.cells(scheme)
    robin = np.asarray(local_problems(scheme, cells, patches, robin=1.0))
    neumann = np.asarray(local_problems(scheme, cells, patches, robin=0.0))
    interior = 5  # box (1, 1)
    mass = (robin - neumann)[interior]
    assert abs(mass.sum() - 1.0) < 1e-12


def test_a_scaled_transmission_is_the_scaled_robin_term():
    """``robin_scale * p``: the Robin masses are linear in ``p``."""
    from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
        local_problems,
    )

    scheme = _poisson(8)
    rule = Subdomains(parts=(2, 2), overlap=1)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    patches = PatchSet(rule(scheme), n_dofs)
    cells = rule.cells(scheme)
    scaled = local_problems(scheme, cells, patches, robin=1.0, robin_scale=3.5)
    direct = local_problems(scheme, cells, patches, robin=3.5)
    np.testing.assert_allclose(np.asarray(scaled), np.asarray(direct), atol=1e-13)


def test_a_transmission_scale_is_a_leaf_of_one_program():
    """ORAS whose transmission varies over a batch (``k`` per frequency): the
    vmap over the scales equals the loop over ``transmission=p * s``, and new
    scales compile nothing."""
    scheme = _poisson(8)
    unit = Schwarz(Subdomains(parts=(2, 2), overlap=1), combine="restricted",
                   transmission=1.0)  # fmt: skip
    r = scimba.xp.asarray(np.random.default_rng(0).normal(size=81))

    @scimba.jit
    def applied(scales, r):
        def one(s):
            frozen = unit.with_transmission_scale(s).freeze(
                scheme, shared_in_batch=True
            )
            return frozen.build(scheme, None, operator=_matvec(scheme))(r)

        return scimba.vmap(one)(scales)

    scales = scimba.xp.asarray([2.0, 7.0])
    batch = np.asarray(applied(scales, r))
    for i, s in enumerate((2.0, 7.0)):
        alone = Schwarz(Subdomains(parts=(2, 2), overlap=1), combine="restricted",
                        transmission=s).freeze(scheme)  # fmt: skip
        expected = np.asarray(alone.build(scheme, None, operator=_matvec(scheme))(r))
        np.testing.assert_allclose(batch[i], expected, rtol=1e-11, atol=1e-13)
    size = applied._cache_size()
    applied(scimba.xp.asarray([3.0, 4.0]), r)
    assert applied._cache_size() == size


@pytest.fixture(scope="module")
def _channel_rule():
    return Subdomains(parts=(4, 4), overlap=1)


def test_geneo_counts_the_channels_in_its_spectrum(_channel_rule):
    """Contrast 1e6: a subdomain crossed by channels has one near-zero
    eigenvalue per channel piece (measured up to 8, then a gap to 0.8); a
    subdomain far from them keeps only its constant (one)."""
    from scimba_jax.linear_approximation.solvers.schwarz import GenEOCoarse

    scheme = _high_contrast_scheme(1e6)
    state = GenEOCoarse(_channel_rule, nev=12).setup(scheme, _matvec(scheme))
    small = np.sum(np.asarray(state.eigenvalues) < 0.05, axis=1)
    assert small.max() >= 6
    assert small.min() <= 1


# -- Frozen: set up once, carried as data ---------------------------------------


def _two_level():
    return Schwarz(
        Subdomains(parts=(4, 4), overlap=1),
        combine="additive",
        coarse=GeometricCoarse(_poisson(4)),
    )


def test_a_frozen_schwarz_is_the_built_one():
    """Same iterations; two freezes of one configuration share a treedef (the
    solve does not recompile), their arrays are leaves (no constants)."""
    scheme = _poisson(32, rough=True)
    frozen = _two_level().freeze(scheme)
    counts = []
    for preconditioner in (_two_level(), frozen):
        _, report = EllipticFEscheme.solve(
            _poisson(32, rough=True),
            solver=LinearKrylov(tol=1e-8, preconditioner=preconditioner),
            return_report=True,
        )
        counts.append(int(report.n_linear))
    assert counts[0] == counts[1]
    again = _two_level().freeze(_poisson(32, rough=True))
    assert scimba.tree_util.tree_structure(frozen) == scimba.tree_util.tree_structure(
        again
    )
    assert len(scimba.tree_util.tree_leaves(frozen)) > 0


@pytest.mark.skipif(scimba.get_backend() != "torch", reason="torch.compile only")
@pytest.mark.parametrize(
    "strategy, cg_solver", [("linear", "lax"), ("newton", "bicgstab")]
)
def test_the_krylov_loop_and_a_frozen_schwarz_compile_as_one_site(
    monkeypatch, strategy, cg_solver
):
    """Mode "on": the Krylov loop with its frozen two-level Schwarz is one
    compiled program (no eager fallback, one entry for two solves), with the
    eager iterations and solution."""
    import torch._dynamo

    from scimba_jax.linear_approximation.solvers import newton

    monkeypatch.setenv("SCIMBA_TORCH_STRICT_JIT", "1")
    cache = newton._krylov_site._cache
    cache.clear()
    frozen = _two_level().freeze(_poisson(16, rough=True))
    if strategy == "linear":
        solver = LinearKrylov(tol=1e-8, cg_solver=cg_solver, preconditioner=frozen)
    else:
        solver = newton.NewtonKrylov(
            tol=1e-8, max_iter=3, cg_solver=cg_solver, preconditioner=frozen
        )
    results = []
    for mode in ("off", "on", "on"):
        # the mode through the environment: set_torch_compile would override it
        # for the next tests of the worker
        monkeypatch.setenv("SCIMBA_TORCH_COMPILE", mode)
        solved, report = EllipticFEscheme.solve(
            _poisson(16, rough=True), solver=solver, return_report=True
        )
        results.append((int(report.n_linear), np.asarray(solved.variables.dofsl)))
    entries = list(cache.values())
    cache.clear()
    torch._dynamo.reset()
    assert len(entries) == 1 and callable(entries[0])
    assert results[0][0] == results[1][0] == results[2][0]
    np.testing.assert_allclose(results[1][1], results[0][1], atol=1e-12)


def test_a_frozen_schwarz_preconditions_a_time_loop():
    """Implicit Euler on the heat equation, the frozen two-level Schwarz of the
    stage operator ``M + dt K`` in every stage: the same states as without."""
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (  # noqa: E501
        TimeDiscreteFEscheme,
        stage_scheme,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

    form = LaplacianWeakForm(dim=2, f=_rough_source)
    stage = stage_scheme(form, _poisson(16).variables, 1.0, 1e-3, dirichlet=_zero)
    frozen = _two_level().freeze(stage)
    finals = []
    for preconditioner in (None, frozen):
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=form,
            variables=_poisson(16).variables,
            butcher_tableau=build_implicit_euler_tableau(),
            dt=1e-3,
            dirichlet=_zero,
            solver=LinearKrylov(tol=1e-12, preconditioner=preconditioner),
        )
        start = scheme.initialize(lambda x: x[0] * (1 - x[0]) * x[1] * (1 - x[1]))
        final, _ = scheme.solve(start, t0=0.0, nt=5, keep_history=False, no_tqdm=True)
        finals.append(np.asarray(final))
    np.testing.assert_allclose(finals[0], finals[1], atol=1e-10)


# -- complex blocks in real form ------------------------------------------------


def _helmholtz_space(mesh):
    return lagrange_space(mesh, 1, 2, basis_type="vec", by_logical=False)


def _helmholtz_source(x):
    return scimba.xp.array([scimba.xp.exp(-50.0 * scimba.xp.sum((x - 0.4) ** 2)), 0.0])


def _helmholtz(k=8.0, n=16):
    """``Delta u + k^2 u = f`` on ``(u_Re, u_Im)``, impedance on every side."""
    from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
        HelmholtzWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Sommerfeld

    mesh = cartesian_mesh((n, n), quad_order=3)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", HelmholtzWeakForm(dim=2, kappa=k**2, f=_helmholtz_source)
    )
    for side in ("west", "east", "south", "north"):
        model.add_boundary_condition(side, Sommerfeld(k))
    return EllipticFEscheme(model, _helmholtz_space(mesh))


def test_complex_inverses_refuse_a_real_problem():
    with pytest.raises(ValueError, match="complex_inverse"):
        Schwarz(
            Subdomains(parts=(2, 2)), combine="additive", local_solver="complex_inverse"
        ).freeze(_poisson(8))


def test_padded_blocks_are_inverted_on_their_own_slots():
    """``numpy_inverse`` on a stack padded with identities, SPD and not.

    Each block is inverted on its non-padding slots (Cholesky when SPD, LU
    otherwise): the same inverses as the full-width LU to 1e-12.
    """
    import numpy as np

    from scimba_jax.linear_approximation.solvers.schwarz.local import numpy_inverse

    rng = np.random.default_rng(3)
    width, blocks = 80, []
    for size, spd in ((80, True), (50, True), (30, False), (65, False)):
        a = rng.standard_normal((size, size))
        a = a @ a.T + size * np.eye(size) if spd else a + size * np.eye(size)
        block = np.eye(width)
        slots = np.sort(rng.choice(width, size, replace=False))
        block[np.ix_(slots, slots)] = a
        blocks.append(block)
    blocks = np.stack(blocks)
    got, reference = numpy_inverse(blocks), np.linalg.inv(blocks)
    assert np.abs(got - reference).max() < 1e-12 * np.abs(reference).max()


def _mixed_widths(scheme):
    """Runs of consecutive DOFs, each sharing one with the next (two colours at
    least), a few long ones among short ones."""
    n = int(scimba.xp.size(scheme._initial_dofs()))
    cuts, start, k = [], 0, 0
    while start < n:
        length = 60 if k % 7 == 0 else 4
        cuts.append(np.arange(start, min(start + length + 1, n)))
        start, k = start + length, k + 1
    return tuple(cuts)


def test_width_classes_split_a_colour_without_changing_the_sweep(monkeypatch):
    """A colour of a few wide patches among many narrow ones is applied in two
    groups by width (:func:`~.schwarz._width_classes`): the same sweep to
    rounding, with less padding (Schwarz NOTES, "Width classes")."""
    from scimba_jax.linear_approximation.solvers.schwarz import schwarz as sw
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    scheme = _poisson(16, order=2)
    dofs = scheme._initial_dofs().reshape(-1)
    matvec = level_from_scheme(scheme, dofs).matvec
    rng = np.random.default_rng(6)
    b = scimba.xp.asarray(rng.normal(size=scimba.xp.size(dofs)))
    u = scimba.xp.asarray(rng.normal(size=scimba.xp.size(dofs)))

    def outputs():
        smoother = Schwarz(patches=_mixed_widths)
        state = smoother.setup(scheme, dofs, matvec=matvec)
        values = [
            smoother.smooth(state, u, b, 2, matvec),
            smoother.post_smooth(state, u, b, 2, matvec),
        ]
        groups = state.data.groups
        stored = sum(int(np.asarray(g[1]).size) for g in groups)
        return len(groups), stored, [np.asarray(v) for v in values]

    n_split, stored_split, split = outputs()
    monkeypatch.setattr(sw, "WIDTH_SPLIT_SHARE", 0.0)
    n_whole, stored_whole, whole = outputs()
    assert n_whole < n_split <= 2 * n_whole
    assert stored_split < 0.75 * stored_whole
    for got, reference in zip(split, whole):
        assert np.abs(got - reference).max() < 1e-12 * np.abs(reference).max()


def test_patch_rows_spill_a_long_row_into_the_overflow():
    """The rows at the patch slots, padded to the cost model's length: a dense
    row (a pole's) goes to the overflow, and the local product is ``A u``."""
    import scipy.sparse as sps

    from scimba_jax.linear_approximation.solvers.schwarz.local import (
        local_product,
        patch_rows,
    )

    rng = np.random.default_rng(5)
    n = 300
    a = sps.random(n, n, density=0.02, random_state=1, format="lil")
    a[5, :] = rng.normal(size=n)
    a = sps.csr_matrix(a)
    matrix = sps.block_diag([a, sps.csr_matrix((1, 1))], format="csr")
    idx = np.full((7, 20), n)
    for p in range(7):
        k = int(rng.integers(5, 21))
        idx[p, :k] = rng.choice(n, k, replace=False)
    idx[0, 0] = 5
    rows = patch_rows(matrix, idx, n)
    assert rows[0].shape[-1] < 20 and rows[2].size > 200
    v = rng.normal(size=n)
    got = local_product(
        tuple(scimba.xp.asarray(x) for x in rows),
        scimba.xp.asarray(np.concatenate([v, [0.0]])),
    )
    reference = np.concatenate([a @ v, [0.0]])[idx]
    assert np.abs(np.asarray(got) - reference).max() < 1e-12


def test_local_product_is_linear_under_jit_and_derivatives():
    """The fused local product (bare gather, XLA's reduction loop) compiled, and
    its forward and reverse derivatives (the plain sum) are the product itself."""
    import scipy.sparse as sps

    from scimba_jax.linear_approximation.solvers.schwarz.local import (
        local_product,
        patch_rows,
    )

    rng = np.random.default_rng(6)
    n = 120
    a = sps.csr_matrix(sps.random(n, n, density=0.05, random_state=2))
    matrix = sps.block_diag([a, sps.csr_matrix((1, 1))], format="csr")
    idx = np.stack([rng.choice(n, 16, replace=False) for _ in range(5)])
    rows = tuple(scimba.xp.asarray(x) for x in patch_rows(matrix, idx, n))
    u = scimba.xp.asarray(np.concatenate([rng.normal(size=n), [0.0]]))
    t = scimba.xp.asarray(np.concatenate([rng.normal(size=n), [0.0]]))
    product = lambda x: local_product(rows, x)  # noqa: E731
    reference = np.asarray(matrix @ np.asarray(u))[idx]
    assert np.abs(np.asarray(scimba.jit(product)(u)) - reference).max() < 1e-12
    _, tangent = scimba.jvp(product, (u,), (t,))
    assert np.abs(np.asarray(tangent) - np.asarray(product(t))).max() < 1e-12
    w = scimba.xp.asarray(rng.normal(size=idx.shape))
    (pulled,) = scimba.vjp(product, u)[1](w)
    expected = matrix.T @ np.bincount(
        idx.reshape(-1), np.asarray(w).reshape(-1), minlength=n + 1
    )
    assert np.abs(np.asarray(pulled) - expected).max() < 1e-12


def test_fused_local_product_is_not_slower_than_the_plain_sum():
    """A timing guard, as a ratio in one process: the fused local residual
    (``local.row_sum``) is never slower than the plain gather-multiply-sum.
    Measured on an M3 Pro: 0.18 against 0.55 ms (YNNPACK, which takes the
    plain sum, does not fuse the gather); elsewhere it may only be equal, so
    the bound is 1.25 and not the measured 0.33 (solvers NOTES, "Fused local
    residuals")."""
    import time

    from scimba_jax.linear_approximation.solvers.schwarz.local import row_sum

    if scimba.get_backend() != "jax" or jax.devices()[0].platform != "cpu":
        pytest.skip("a CPU code-generation choice")
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip("a timing guard, skipped under pytest-xdist workers")
    rng = np.random.default_rng(7)
    n_dofs, shape = 60_000, (300, 131, 25)
    u = scimba.xp.asarray(rng.normal(size=n_dofs + 1))
    cols = scimba.xp.asarray(rng.integers(0, n_dofs, size=shape).astype(np.int32))
    vals = scimba.xp.asarray(rng.normal(size=shape))
    from scimba_jax.linear_approximation.solvers.schwarz.local import (
        gather_in_bounds,
    )

    fused = scimba.jit(lambda v, c, x: row_sum(v * gather_in_bounds(x, c)))
    plain = scimba.jit(lambda v, c, x: (v * x[c]).sum(-1))

    def median(fn):
        scimba.block_until_ready(fn(vals, cols, u))
        times = []
        for _ in range(15):
            start = time.perf_counter()
            scimba.block_until_ready(fn(vals, cols, u))
            times.append(time.perf_counter() - start)
        return float(np.median(times))

    assert np.abs(np.asarray(fused(vals, cols, u) - plain(vals, cols, u))).max() < 1e-10
    ratio = median(fused) / median(plain)
    assert ratio < 1.25, ratio


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="XLA's memory analysis")
@pytest.mark.parametrize("transpose", [False, True])
def test_patch_products_under_a_vmap_of_right_hand_sides_copy_nothing(transpose):
    """Shared patch inverses, a batch of right-hand sides (the shots of one
    operator): the loop's values, and the working memory of one copy of the
    inverses at most. In larger programs (a survey's objective and gradient,
    scimba-waves ``test_the_shots_do_not_copy_the_line_inverses``) the plain
    product and sum materialised a copy per member."""
    from scimba_jax.linear_approximation.solvers.schwarz.local import (
        batched_matvec,
    )

    rng = np.random.default_rng(0)
    data = scimba.xp.asarray(rng.normal(size=(16, 64, 64)))
    r = scimba.xp.asarray(rng.normal(size=(32, 16, 64)))
    fn = jax.jit(jax.vmap(lambda x: batched_matvec(data, x, transpose)))
    loop = np.stack([np.asarray(batched_matvec(data, x, transpose)) for x in r])
    np.testing.assert_allclose(np.asarray(fn(r)), loop, rtol=1e-12, atol=1e-12)
    temp = fn.lower(r).compile().memory_analysis().temp_size_in_bytes
    # one copy of the inverses per member would be 32 x 0.5 MB = 16 MB; on a GPU
    # the batched product also reserves the cuBLAS workspace (4 MiB, measured on
    # the V100 CI), whatever the batch
    assert temp < r.shape[0] * data.size * data.dtype.itemsize / 2, temp
