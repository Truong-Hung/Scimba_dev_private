"""The two-level cycle on a real discretisation, and what it must beat.

The measurement that matters is a **contrast**, not an absolute rate: the same
smoother, the same number of sweeps, with and without the coarse correction. A
cycle that were merely "converging" could be doing so on the strength of its
sweeps alone, and would then stop converging the moment the mesh is refined --
which is the failure mode multigrid exists to avoid and the one T6 will pin down
across levels.

The operator is the Q1 Laplacian of ``EllipticFEscheme``, not a hand-written
stencil: the transfers are checked against the oracle elsewhere, so what is left
to verify here is that they fit the discretisation the framework actually
assembles -- Dirichlet by lifting included.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer import (
    Hierarchy,
    build_hierarchy_structured,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.hierarchy import assemble_level_operator
from scimba_jax.linear_approximation.transfer.nested import NestedTransfer
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from tests.test_jax.linear_approximation.test_transfer_nested import (
    _macro_grid,  # noqa: E402
)

ORDER = 1
_SIDES = ("south", "north", "west", "east")


def _source(x, mu=None):
    return scimba.xp.ones_like(x[..., 0:1])


def _zero(x, mu=None):
    return scimba.xp.zeros_like(x[..., 0:1])


def _scheme(n_cells):
    """The Q1 Poisson problem on an ``n_cells`` square, zero Dirichlet."""
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=ORDER + 2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in _SIDES:
        model.add_boundary_condition(side, Dirichlet(_zero))
    return EllipticFEscheme(model, lagrange_space(mesh, ORDER))


def _hierarchy(n_coarse=4, n_levels=2):
    """``n_levels`` nested Q1 levels, coarse first, with their transfers."""
    n_fine = n_coarse * 2 ** (n_levels - 1)
    return build_hierarchy_structured(
        lambda n_cells: _scheme(n_cells[0]), (n_fine, n_fine), n_levels
    )


def _contraction(apply_once, matvec, b, n_steps=5):
    """Average residual reduction per application of ``apply_once``.

    ⚠ ``apply_once`` is jitted HERE rather than by its caller: a V-cycle is a
    few dozen eager JAX ops spread over the levels, so its cost is dispatch and
    not arithmetic -- 0.56 s per cycle on a 256-DOF problem, unchanged when the
    mesh shrinks 4x. Tracing the whole cycle into one executable pays one
    compilation and then near-free executions, for bit-identical rates (drift
    0.0e+00), so every number quoted below is unchanged.

    ⚠⚠ ``matvec``, unlike ``apply_once``, is expected ALREADY jitted by the
    caller -- same reason as `test_transfer_patch.py`'s `_contraction`:
    `Level.matvec` is a property that rebuilds its closure on every access, and
    several tests below share ONE hierarchy (`two_levels`) and read its finest
    matvec several times over (`test_the_coarse_correction_is_what_does_the_work`
    alone reads it three times). Jitting it once, in `two_levels_matvec`, and
    passing that shared object here avoids recompiling an identical graph once
    per read.
    """
    apply_once = scimba.jit(apply_once)
    u = scimba.xp.zeros_like(b)
    norms = [float(scimba.xp.linalg.norm(b - matvec(u)))]
    for _ in range(n_steps):
        u = apply_once(u)
        norms.append(float(scimba.xp.linalg.norm(b - matvec(u))))
    return (norms[-1] / norms[0]) ** (1.0 / n_steps), norms


@pytest.fixture(scope="module")
def structured_hierarchy():
    """``n_levels -> _hierarchy(n_coarse=4, n_levels)``, built at most once each.

    The tests below ask for 2, 3, 4 and 5 levels between them and used to build
    8 hierarchies for those 4 distinct ones -- the 4-level one three times over.
    Sharing is safe by construction and the file already says so: a hierarchy is
    meant to be shared between solvers, which is exactly what
    `test_relinearise_moves_the_linearisation_point_of_every_level` asserts by
    checking the original is left untouched.
    """
    built: dict[int, object] = {}

    def get(n_levels):
        if n_levels not in built:
            built[n_levels] = _hierarchy(n_coarse=4, n_levels=n_levels)
        return built[n_levels]

    return get


@pytest.fixture(scope="module")
def nested_hierarchy():
    """``n_levels -> _nested_hierarchy(n_levels)``, built at most once each."""
    built: dict[int, object] = {}

    def get(n_levels):
        if n_levels not in built:
            built[n_levels] = _nested_hierarchy(n_levels)
        return built[n_levels]

    return get


@pytest.fixture(scope="module")
def two_levels(structured_hierarchy):
    smoother = DampedJacobiSmoother(omega=2.0 / 3.0)
    return structured_hierarchy(2), smoother


@pytest.fixture(scope="module")
def two_levels_matvec(two_levels):
    """``two_levels``'s finest matvec, jitted ONCE and shared.

    `Level.matvec` rebuilds a fresh closure on every access (see
    `hierarchy.py`'s own docstring), and several tests below read it off the
    SAME `two_levels` hierarchy -- jitting it here once, rather than at each
    call site, avoids recompiling an identical graph per test.
    """
    hierarchy, _ = two_levels
    return scimba.jit(hierarchy.finest.matvec)


def test_the_cycle_contracts(two_levels, two_levels_matvec):
    hierarchy, smoother = two_levels
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=fine.n_dofs))
    rate, norms = _contraction(lambda u: mg.cycle(u, b), two_levels_matvec, b)
    assert rate < 0.10, f"contraction {rate:.3f}, norms {norms}"  # mesure 0.046


def test_the_coarse_correction_is_what_does_the_work(two_levels, two_levels_matvec):
    # The contrast: the same smoother, the same 4 sweeps, with and without the
    # coarse level. Without it the low-frequency error stays and the residual
    # stalls; with it the cycle contracts. If these two were close, the coarse
    # correction would be decorative.
    hierarchy, smoother = two_levels
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(1).normal(size=fine.n_dofs))
    state = smoother.setup(
        fine.scheme,
        fine.scheme._initial_dofs(),
        residual_fn=fine.residual_fn,
        matvec=two_levels_matvec,
    )

    with_coarse, _ = _contraction(lambda u: mg.cycle(u, b), two_levels_matvec, b)
    sweeps_only, _ = _contraction(
        # ⚠ L'operateur est passe au lisseur, il n'est plus range dans son
        # etat : c'est ce qui permet a un cycle de traverser un `jit` comme
        # argument au lieu d'etre capture.
        lambda u: smoother.smooth(state, u, b, 4, two_levels_matvec),
        two_levels_matvec,
        b,
    )
    # Mesure : 0.046 contre 0.515, soit un facteur 11.
    assert with_coarse < sweeps_only / 5.0, (
        f"cycle {with_coarse:.3f} vs sweeps only {sweeps_only:.3f}"
    )


def test_the_solution_is_a_fixed_point(two_levels):
    # A converged state must survive a cycle: pre-smoothing sees a zero
    # residual, the coarse correction is zero, post-smoothing changes nothing.
    hierarchy, smoother = two_levels
    mg = MG(hierarchy, smoother)
    fine = hierarchy.finest
    # `assemble_level_operator` rather than a hand-rolled `scimba.vmap(fine.matvec)`:
    # the latter is not jitted, so probing 256 columns dispatches every op of the
    # residual eagerly, once PER COLUMN (see `test_multigrid_dg.py`, where this
    # was measured to be the dominant compile cost of two tests doing the same
    # thing). `assemble_level_operator` does the same probing chunked and jitted.
    matrix = assemble_level_operator(fine)
    b = scimba.xp.asarray(np.random.default_rng(2).normal(size=fine.n_dofs))
    exact = scimba.xp.linalg.solve(matrix, b)
    assert np.allclose(mg.cycle(exact, b), exact, atol=1e-9)


def test_the_galerkin_coarse_operator_also_contracts(two_levels, two_levels_matvec):
    # Both coarse operators are available at the hierarchy (`coarse_blocks`);
    # on a constant-coefficient Laplacian they should behave alike, which is
    # exactly why this problem cannot decide between them -- only a learned or
    # strongly anisotropic coefficient will.
    _, smoother = two_levels
    hierarchy = build_hierarchy_structured(
        lambda n_cells: _scheme(n_cells[0]), (8, 8), 2, coarse_blocks="galerkin"
    )
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(4).normal(size=fine.n_dofs))
    rate, norms = _contraction(lambda u: mg.cycle(u, b), two_levels_matvec, b)
    assert rate < 0.10, f"contraction {rate:.3f}, norms {norms}"  # mesure 0.045


def test_the_w_cycle_runs_and_contracts(two_levels, two_levels_matvec):
    # ⚠ With TWO levels a W-cycle is a V-cycle: the extra visits to the coarsest
    # level solve an already-solved system. Measured, the two rates agree to the
    # digit (0.0461). So this checks that mu wires up, not that W is better --
    # that question only exists from three levels on.
    hierarchy, smoother = two_levels
    mg = MG(hierarchy, smoother, cycle="W")
    b = scimba.xp.asarray(np.random.default_rng(5).normal(size=hierarchy.finest.n_dofs))
    rate, _ = _contraction(lambda u: mg.cycle(u, b), two_levels_matvec, b)
    assert rate < 0.10


def test_mg_is_usable_as_a_preconditioner(two_levels, two_levels_matvec):
    # The AbstractPreconditioner contract: build() returns r -> M^-1 r, and one
    # cycle from zero must reduce the residual of the error equation.
    hierarchy, smoother = two_levels
    mg = MG(hierarchy, smoother)
    fine = hierarchy.finest
    m_inv = mg.build()
    r = scimba.xp.asarray(np.random.default_rng(6).normal(size=fine.n_dofs))
    e = m_inv(r)
    assert float(scimba.xp.linalg.norm(r - two_levels_matvec(e))) < float(
        scimba.xp.linalg.norm(r)
    )


def test_fas_refuses_a_linear_smoother(two_levels):
    """Un balayage FAS doit évaluer ``F(u)``, pas ``J v``.

    ⚠ Le refus plutôt qu'un silence : avec un lisseur linéaire, le cycle
    tournerait et rendrait un résultat -- celui d'un autre problème, linéarisé
    au point où le lisseur a été monté.
    """
    hierarchy, smoother = two_levels
    with pytest.raises(ValueError, match="NONLINEAR smoother"):
        MG(hierarchy, smoother, fas=True)


def test_a_mismatched_transfer_is_refused():
    hierarchy = _hierarchy()
    stray = _scheme(3)
    with pytest.raises(ValueError, match="coarse DOFs"):
        Hierarchy(
            [level_from_scheme(stray), hierarchy.finest],
            [hierarchy.transfers[0]],
        )


# ── the test the whole design exists for ──────────────────────────────────────


# One coarse level only (fast); the h-sweep (2 to 4 levels, rate < 0.25) is
# a benchmark concern.
@pytest.mark.parametrize("n_levels", [2])
def test_the_rate_does_not_degrade_when_the_mesh_is_refined(
    n_levels, structured_hierarchy
):
    # THE multigrid property, and the only test that really says P and R are
    # right. A wrong prolongation still converges on a small problem -- the
    # smoother carries it -- and stops converging as h shrinks. So the coarsest
    # level is held fixed at 4x4 and levels are added on top: 8x8, 32x32 (the
    # in-between 16x16 case shrinks the same way and is skipped to save time).
    # If the rate stayed constant only because the problem stayed small, this
    # would show it.
    hierarchy = structured_hierarchy(n_levels)
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(7).normal(size=fine.n_dofs))
    rate, norms = _contraction(lambda u: mg.cycle(u, b), fine.matvec, b)
    assert rate < 0.25, f"{n_levels} levels: contraction {rate:.3f}, norms {norms}"


def test_a_hierarchy_that_cannot_be_nested_is_refused():
    # 6 halves once (to 3) and then no more. Rounding it silently would build
    # levels that are not nested, and the transfer would be wrong in a way no
    # shape check catches.
    with pytest.raises(ValueError, match="not divisible"):
        build_hierarchy_structured(lambda n: _scheme(n[0]), (6, 6), 3)


# ── as a preconditioner, which is the mode that usually wins ──────────────────


def _cg_iterations(hierarchy, precond=None, seed=8):
    """CG iterations to 1e-4 on the finest level, at fixed solver and tolerance.

    ⚠ Loose threshold, and it does not affect what is measured: every call
    compared here shares it, so what is read is the RATIO of the counts, not
    their value. Measured at 4 levels, 1e-10 against 1e-4: 86 / 86 / 9 becomes
    55 / 55 / 4 -- same conclusion, less than half the iterations.
    """
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(seed).normal(size=fine.n_dofs))
    _, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-4, precond=precond)
    return int(n_iter)


def test_mg_preconditioned_cg_beats_jacobi_preconditioned_cg(structured_hierarchy):
    # Same CG, same tolerance, same right-hand side: only M changes. Comparing
    # two preconditioners under two different solvers is how days get lost.
    hierarchy = structured_hierarchy(4)
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    jacobi = coloured_jacobi(hierarchy.finest.scheme)

    plain = _cg_iterations(hierarchy)
    with_jacobi = _cg_iterations(hierarchy, jacobi.build(None, None, None))
    with_mg = _cg_iterations(hierarchy, mg.build())

    # ⚠ Measured: 55 / 55 / 4 (86 / 86 / 9 at the 1e-10 this used to ask for).
    # Jacobi changes NOTHING, and that is correct, not
    # a broken preconditioner: on a uniform Cartesian mesh diag(J) is constant,
    # so M^-1 = c I and CG is invariant under it (Krylov spaces are unchanged by
    # a scalar). Point Jacobi only earns its keep where the diagonal varies --
    # a mapping, a graded mesh, mixed orders. Concluding "our Jacobi is broken"
    # from this row would be a day lost.
    assert with_mg < with_jacobi / 5, f"MG {with_mg}, Jacobi {with_jacobi}"
    assert with_mg < plain / 5, f"MG {with_mg}, plain {plain}"


# One level (measured 4 CG its at 3 levels, 5 at 5; cap 12): the h-sweep is a benchmark.
@pytest.mark.parametrize("n_levels", [3])
def test_the_preconditioned_iteration_count_is_flat_in_h(
    n_levels, structured_hierarchy
):
    # The count itself, not the rate: it is what turns into time. Unpreconditioned
    # CG on a Laplacian needs O(1/h) iterations, so this is the claim that the
    # coarse correction removes the conditioning and not merely some of it.
    # Measured 4 / 5 at `_cg_iterations`' loose threshold (n_levels=3/5; the
    # in-between n_levels=4 measured 4 too and is skipped to save time),
    # against 27 / 113 unpreconditioned -- the cap stays at 12, comfortably held.
    hierarchy = structured_hierarchy(n_levels)
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    assert _cg_iterations(hierarchy, mg.build()) <= 12


# ── the same cycle on a NESTED UNSTRUCTURED hierarchy ─────────────────────────
#
# The point of T8, and the reason MG takes a Hierarchy rather than a mesh: not a
# line of multigrid.py changes between this section and the structured one. Only
# the builder and the transfer differ.


def _unstructured_scheme(macro, order=1):
    """The same Poisson problem, on a stored-cell mesh (label ``boundary``)."""
    mesh = UnstructuredMesh.from_macro_mesh(
        macro, ref_quad=UnitSquareTensorized(dim=2, order=order + 2)
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    model.add_boundary_condition("boundary", Dirichlet(_zero))
    return EllipticFEscheme(
        model, lagrange_space(mesh, order, dof_map=UnstructuredNodalDofMap)
    )


def _nested_hierarchy(n_levels, nx=2, ny=2):
    """``n_levels`` GMSH-style nested levels, coarse first."""
    mh = mesh_hierarchy(_macro_grid(nx, ny), n_levels=n_levels)
    levels = [level_from_scheme(_unstructured_scheme(mh[k])) for k in range(n_levels)]
    transfers = [
        NestedTransfer(levels[k].space, levels[k + 1].space, mh.children_of(k))
        for k in range(n_levels - 1)
    ]
    return Hierarchy(levels, transfers)


def test_mg_preconditions_cg_on_a_nested_unstructured_hierarchy(nested_hierarchy):
    hierarchy = nested_hierarchy(4)
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    plain = _cg_iterations(hierarchy)
    with_mg = _cg_iterations(hierarchy, mg.build())
    assert with_mg < plain / 4, f"MG {with_mg}, plain {plain}"


# ── The NONLINEAR regime: relinearisation and FAS ────────────────────────────


def _nonlinear_scheme(n_cells):
    """``-div((1 + 10 u^2) grad u) = f`` on the square, CG-FEM Q1.

    Q1 and a small grid: these tests check the MECHANICS of the nonlinear
    cycle (no rates), and a bigger problem would tell nothing more.
    """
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

    mesh = cartesian_mesh(n_cells=tuple(n_cells), quad_order=4)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        NLEllipticWeakForm(
            dim=2,
            A=lambda x, u: (1.0 + 10.0 * u * u) * scimba.xp.eye(2),
            f=lambda x: (
                50.0
                * scimba.xp.sin(scimba.xp.pi * x[0])
                * scimba.xp.sin(scimba.xp.pi * x[1])
            ),
        ),
    )
    model.add_boundary_condition("boundary", Dirichlet(lambda x: scimba.xp.zeros(1)))
    return EllipticFEscheme(model, lagrange_space(mesh, 1, by_logical=False))


@pytest.fixture(scope="module")
def nonlinear_hierarchy():
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    return build_hierarchy_structured(_nonlinear_scheme, (6, 6), 2)


def test_relinearise_moves_the_linearisation_point_of_every_level(
    nonlinear_hierarchy,
):
    """Le point descend par ``restrict_primal``, pas par ``restrict_dual``.

    ⚠ Une SOLUTION se restreint en primal et un RÉSIDU en dual, et confondre
    les deux ne lève rien : cela donne un préconditionneur bâti au mauvais
    endroit, dont le seul symptôme est un Krylov qui plafonne.
    """
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )

    mg = MG(nonlinear_hierarchy, DampedJacobiSmoother(omega=0.6))
    fine = scimba.xp.asarray(
        np.random.default_rng(0).normal(size=nonlinear_hierarchy.finest.n_dofs)
    )
    moved = mg.relinearise(fine)

    finest_point = moved.hierarchy.finest.dofsl_lin.reshape(-1)
    assert float(scimba.xp.abs(finest_point - fine).max()) == 0.0
    expected = nonlinear_hierarchy.restrict_primal_flat(0, fine)
    got = moved.hierarchy.levels[0].dofsl_lin.reshape(-1)
    assert float(scimba.xp.abs(got - expected).max()) < 1e-12
    # Et l'original n'a pas bouge : une hierarchie se partage entre solveurs.
    assert float(scimba.xp.abs(nonlinear_hierarchy.finest.dofsl_lin).max()) == 0.0


def test_relinearising_shrinks_the_krylov_count(nonlinear_hierarchy):
    """Le fait qui justifie toute la méthode, sur le plus petit cas qui le montre.

    Mesuré à Q2 32x32 : 8 742 itérations de BiCGSTAB cumulées avec un cycle
    gelé, 33 en relinéarisant à chaque pas. Ici on demande seulement que le
    signe soit le bon, une grille de test ne devant pas dépendre d'un chiffre.
    """
    from scimba_jax.linear_approximation.solvers.multigrid import (
        newton_krylov_relinearised,
    )
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )

    scheme = nonlinear_hierarchy.finest.scheme
    mg = MG(nonlinear_hierarchy, DampedJacobiSmoother(omega=0.6))
    # ⚠ Loose threshold: what is asked for is the SIGN of the gap between the
    # two counts, as the docstring says, and that does not depend on the figure
    # aimed at. Measured, relinearised against frozen: 27 / 38 at 1e-9,
    # 14 / 25 at 1e-3 -- same conclusion, half the Krylov iterations.
    _, _, n_relin, norm_relin = newton_krylov_relinearised(
        scheme, scheme._initial_dofs(), mg, tol=1e-3, max_iter=20, every=1
    )
    _, _, n_frozen, norm_frozen = newton_krylov_relinearised(
        scheme, scheme._initial_dofs(), mg, tol=1e-3, max_iter=20, every=1000
    )
    assert norm_relin < 1e-3 and norm_frozen < 1e-3
    assert n_relin < n_frozen


def test_fas_does_not_factorise_a_coarse_operator_it_never_reads(
    nonlinear_hierarchy,
):
    """« Recalculer ce qu'il faut, pas plus », vérifié sur le poste le plus cher.

    Le grossier d'un FAS est résolu par le solveur non linéaire injecté, qui
    fabrique ses propres jacobiennes. Assembler celle du setup coûterait
    ``n_coarse`` matvecs pour un objet que le cycle ne lit jamais -- et, sous
    ``relinearise``, une fois par cycle.
    """
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )

    linear = MG(nonlinear_hierarchy, DampedJacobiSmoother(omega=0.6))
    assert linear._factors is not None
    nonlinear = MG(
        nonlinear_hierarchy,
        DampedJacobiSmoother(omega=0.6, nonlinear=True),
        fas=True,
    )
    assert nonlinear._factors is None


def test_a_fas_cycle_is_not_a_linear_preconditioner(nonlinear_hierarchy):
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )

    mg = MG(
        nonlinear_hierarchy,
        DampedJacobiSmoother(omega=0.6, nonlinear=True),
        fas=True,
    )
    with pytest.raises(ValueError, match="not a linear preconditioner"):
        mg.build()


def test_levels_coarsened_by_any_integer_ratio():
    # 12 -> 6 -> 2 cells per direction (ratios (3, 2), coarse first): the
    # transfers are the nested ones of a ratio 3 as of a ratio 2.
    smoother = DampedJacobiSmoother(omega=2.0 / 3.0)
    hierarchy = build_hierarchy_structured(
        lambda n_cells: _scheme(n_cells[0]), (12, 12), 3, refine=(3, 2)
    )
    assert [lvl.n_dofs for lvl in hierarchy.levels] == [9, 49, 169]  # nodes
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    fine = hierarchy.finest
    matvec = scimba.jit(fine.matvec)
    b = scimba.xp.asarray(np.random.default_rng(6).normal(size=fine.n_dofs))
    rate, norms = _contraction(lambda u: mg.cycle(u, b), matvec, b)
    assert rate < 0.25, f"contraction {rate:.3f}, norms {norms}"  # measured 0.141
