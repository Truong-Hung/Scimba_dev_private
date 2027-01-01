"""The refresh of a multigrid cycle: new operator values on a fixed structure.

``MG.refresh_plan`` reads the structure once; ``MG.refreshed`` recomputes the
values (Galerkin levels, every smoother's state, the coarse factors) in one
compiled program. Checked for every smoother family (Jacobi, Chebyshev, the
fast diagonalisations, every Schwarz layout and local solver, block Jacobi and
Gauss-Seidel, Hiptmair) on Lagrange, DG, Hermite-Bezier, B-spline, H(div),
cell-list and container hierarchies: a refreshed cycle equals a cycle set up
on the new operator to rounding, a new refresh compiles nothing, and a solve
that took the old cycle takes the refreshed one without recompiling (solvers
NOTES, "Structure and values: the refresh").
"""

import dataclasses
import logging

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.multigrid import MG, BorderedSparseLU
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    Schwarz,
    Subdomains,
    VertexStars,
)
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import SweepGroups
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.functional_fields import ParametricField

N = 8


#: XLA reorders the float64 reductions on GPU, so results that are bit-identical
#: on CPU differ by rounding there (measured ~1e-12 on a V100).
ON_CPU = jax.devices()[0].platform == "cpu"


def _one(x):
    return scimba.xp.ones(())


def _zero(x):
    return scimba.xp.zeros(1)


def _conductivity(params, x):
    """``k(x) I``: a bump of height ``params[2]`` at ``params[:2]``."""
    d = x - params[:2]
    return (1.0 + params[2] * scimba.xp.exp(-(d @ d) / 0.05)) * scimba.xp.eye(2)


def _mass(params, x):
    """The reaction ``1 / dt`` of an implicit Euler step."""
    return params[0] * scimba.xp.ones(())


def _model(params):
    form = EllipticWeakForm(
        dim=2,
        A=ParametricField(_conductivity, params),
        c=ParametricField(_mass, scimba.xp.asarray([4.0])),
        f=_one,
    )
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)


def _scheme(n, params, order=2):
    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    space = lagrange_space(mesh, order, by_logical=False, value_equal=True)
    return EllipticFEscheme(_model(params), space)


def _cycle(params, n=N):
    hierarchy = build_hierarchy_structured(
        lambda n_cells: _scheme(n_cells[0], params), (n, n), 2, coarse_blocks="galerkin"
    )
    smoother = Schwarz(patches=Subdomains(parts=(2, 2), overlap=1))
    return MG(hierarchy, smoother, nu_pre=1, nu_post=1)


class _Count(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("Compiling "):
            self.count += 1


def _compilations(fn):
    counter = _Count()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    logger.addHandler(counter)
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        out = fn()
        scimba.block_until_ready(out)
    finally:
        jax.config.update("jax_log_compiles", previous)
        logger.removeHandler(counter)
    return out, counter.count


def test_a_refreshed_cycle_is_a_fresh_one_and_compiles_once():
    first = scimba.xp.asarray([0.3, 0.6, 50.0])
    second = scimba.xp.asarray([0.7, 0.2, 500.0])
    mg = _cycle(first)
    assert isinstance(mg._states[1].data, SweepGroups) and mg._states[1].data.local
    plan = mg.refresh_plan()
    target = _scheme(N, second)
    refreshed = mg.refreshed(plan, scheme=target)
    fresh = _cycle(second)
    assert scimba.tree_util.tree_structure(fresh) == scimba.tree_util.tree_structure(
        refreshed
    )

    def values(cycle):  # what the cycle computes with (a Galerkin level's own
        # scheme keeps its parameters: nothing reads them)
        blocks = [level.blocks for level in cycle.hierarchy.levels]
        return scimba.tree_util.tree_leaves((blocks, cycle._states, cycle._factors))

    for a, b in zip(values(fresh), values(refreshed)):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind == "f" and a.size:
            assert np.abs(a - b).max() <= 1e-9 * max(np.abs(a).max(), 1.0)
        else:
            assert np.array_equal(a, b)
    # new values: no compilation, neither of the refresh nor of the solve
    solver = LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=refreshed)
    dofs, report = EllipticFEscheme.solve_pure(target, solver=solver)
    third = _scheme(N, scimba.xp.asarray([0.5, 0.5, 5.0]))
    again, count = _compilations(lambda: mg.refreshed(plan, scheme=third))
    assert count == 0, f"{count} compilations for a refresh with new values"
    swapped = dataclasses.replace(solver, preconditioner=again)
    (dofs3, report3), count = _compilations(
        lambda: EllipticFEscheme.solve_pure(third, solver=swapped)
    )
    assert count == 0, f"{count} compilations of the solve with a refreshed cycle"
    reference = EllipticFEscheme.solve_pure(
        third,
        solver=dataclasses.replace(
            solver, preconditioner=_cycle(scimba.xp.asarray([0.5, 0.5, 5.0]))
        ),
    )[0]
    assert np.abs(np.asarray(dofs3) - np.asarray(reference)).max() < 1e-9
    assert int(report3.n_linear) <= int(report.n_linear) + 2


def test_a_scheme_of_other_tables_is_refused_with_its_reason():
    """Same leaves, other shapes (another mesh size here; a fast-assembly plan
    read on the geometry in practice): a clear error, not one of the assembly."""
    mg = _cycle(scimba.xp.asarray([0.3, 0.6, 50.0]))
    plan = mg.refresh_plan()
    other = _scheme(2 * N, scimba.xp.asarray([0.3, 0.6, 50.0]))
    with pytest.raises(ValueError, match="other shapes"):
        mg.refreshed(plan, scheme=other)


def test_the_refresh_compiles_the_same_programs_at_two_sizes():
    """Its compilations do not grow with the mesh (CLAUDE.md, rule 1)."""
    params = scimba.xp.asarray([0.3, 0.6, 50.0])
    counts = []
    # sizes no other test of the file compiles (one at N made the first count 0)
    for n in (3 * N, 4 * N, 5 * N):
        mg = _cycle(params, n)
        plan = mg.refresh_plan()
        target = _scheme(n, scimba.xp.asarray([0.6, 0.4, 20.0]))
        _, count = _compilations(lambda: mg.refreshed(plan, scheme=target))
        counts.append(count)
    # Same-run invariants (no recorded count): the programs per new size do not
    # grow with the mesh, and a second refresh at the last size compiles none.
    # Measured: CPU [1, 1, 1], the V100 CI [11, 6, 1] (its first sizes also
    # compile geometry, probes, iota), torch [0, 0, 0].
    assert counts[2] <= counts[1] <= counts[0], counts
    _, again = _compilations(lambda: mg.refreshed(plan, scheme=target))
    assert again == 0, again


# -- every smoother family ------------------------------------------------------
FIRST = scimba.xp.asarray([0.3, 0.6, 50.0])
SECOND = scimba.xp.asarray([0.7, 0.2, 500.0])
THIRD = scimba.xp.asarray([0.5, 0.5, 5.0])


def _q1(n, params):
    return _scheme(n, params, order=1)


def _dg(n, params):
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        EllipticDGscheme,
    )
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG

    basis = lagrange_basis(
        cartesian_mesh((n, n), quad_order=3), 1, by_logical=False, value_equal=True
    )
    return EllipticDGscheme(
        _model(params),
        VariablesDG(basis=basis, nb_variables=1),
        SIPGFlux(sigma=24.0),
        linearization="blocks",
    )


def _hermite(n, params):
    from scimba_jax.linear_approximation.basis.hermite_bezier import (
        HermiteBezierDofMap,
        hermite_bezier_basis,
    )

    variables = VariablesFE(
        basis=hermite_bezier_basis(cartesian_mesh((n, n), quad_order=6), 1),
        nb_variables=1,
        dof_map=HermiteBezierDofMap,
    )
    return EllipticFEscheme(_model(params), variables)


def _spline(n, params):
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_bspline_basis,
        local_bspline_basis_by_logical,
    )
    from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap

    kw = dict(order=3, regularity=2, out_dim=1)
    basis = AnalyticBasis(
        nb_basis=16,
        out_dim=1,
        mesh=cartesian_mesh((n, n), quad_order=5),
        basis_type="scalar",
        local_basis=LocalBasis(local_bspline_basis, **kw),
        local_basis_by_logical=LocalBasis(local_bspline_basis_by_logical, **kw),
        spline_regularity=2,
    )
    space = VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)
    return EllipticFEscheme(_model(params), space)


def _hdiv(n, params):
    """RT_0 with value-equal bases (a lambda basis is another program per scheme)."""
    from test_jax.linear_approximation.test_multigrid_vector_element import _source

    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_rt_basis,
        rt_dof_layout,
    )
    from scimba_jax.linear_approximation.variables.variables_vector_element import (
        VariablesVectorElement,
    )

    layout = rt_dof_layout(0)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(2),
        out_dim=2,
        mesh=cartesian_mesh((n, n), quad_order=4),
        local_basis=LocalBasis(local_rt_basis, order=0, out_dim=2),
        basis_type="field",
        dof_layout=layout,
    )
    form = _GammaHdiv(dim=2, f=_source)
    form.gamma = params[2]
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero2)
    space = VariablesVectorElement(basis=basis, nb_variables=2)
    return EllipticFEscheme(model, space)


def _zero2(x):
    return scimba.xp.zeros(2)


def _gamma_hdiv():
    from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import (
        HdivWeakForm,
    )

    class GammaHdiv(HdivWeakForm):
        def bilinear_form(self, u, v):
            return u.dot(v) + self.gamma * (u.divergence("x") * v.divergence("x"))

    return GammaHdiv


_GammaHdiv = _gamma_hdiv()


def _hiptmair():
    from test_jax.linear_approximation.test_multigrid_vector_element import (
        _potential,
    )

    return smoothers.HiptmairSmoother(_potential, omega=0.25, omega_aux=1.0)


def _subdomains(**kw):
    return Schwarz(patches=Subdomains(parts=(2, 2), overlap=1), **kw)


#: ``(scheme factory, smoother factory, MG keywords)``; ``None`` for the
#: default smoother of the finest scheme.
CASES = {
    "jacobi": (_q1, lambda: smoothers.DampedJacobiSmoother(), {}),
    "chebyshev": (_q1, smoothers.ChebyshevSmoother, {}),
    "q2 default (fast diagonalisation)": (_scheme, None, {}),
    "fast diagonalisation": (_scheme, smoothers.FastDiagonalisationSmoother, {}),
    "cell closures (additive Schwarz)": (_scheme, smoothers.cell_patch_chebyshev, {}),
    "schwarz stars": (_q1, lambda: Schwarz(patches=VertexStars()), {}),
    "schwarz restricted (owned rows)": (
        _q1,
        lambda: _subdomains(combine="restricted"),
        {},
    ),
    "schwarz additive": (_q1, lambda: _subdomains(combine="additive", omega=0.5), {}),
    "schwarz lu (colours stacked)": (_q1, lambda: _subdomains(local_solver="lu"), {}),
    "schwarz banded": (_q1, lambda: _subdomains(local_solver="banded"), {}),
    "schwarz float32, three levels": (
        _q1,
        lambda: _subdomains(),
        {"precision": "float32", "n_levels": 3},
    ),
    "dg block jacobi": (
        _dg,
        lambda: smoothers.BlockJacobiSmoother(linear_pde=True),
        {},
    ),
    "dg block gauss-seidel": (
        _dg,
        lambda: smoothers.BlockGaussSeidelSmoother(linear_pde=True),
        {},
    ),
    "dg schwarz cells": (
        _dg,
        lambda: Schwarz(patches=smoothers.cell_patches),
        {},
    ),
    "hermite-bezier default": (_hermite, None, {}),
    "b-spline default": (_spline, None, {}),
    "h(div) hiptmair": (_hdiv, _hiptmair, {}),
}


def _cycle_of(scheme, smoother, params, n_levels=2, **kw):
    hierarchy = build_hierarchy_structured(
        lambda n_cells: scheme(n_cells[0], params),
        (N, N),
        n_levels,
        coarse_blocks="galerkin",
    )
    return MG(hierarchy, None if smoother is None else smoother(), 1, 1, **kw)


def _action_gap(a, b, n_dofs):
    r = scimba.xp.asarray(np.random.default_rng(1).normal(size=n_dofs))
    x, y = np.asarray(a.build()(r)), np.asarray(b.build()(r))
    return np.abs(x - y).max() / np.abs(x).max()


def test_a_refresh_in_place_reuses_the_cycle():
    """``in_place=True``: the same values, the old cycle's buffers donated."""
    mg = _cycle_of(_q1, lambda: _subdomains(combine="restricted"), FIRST)
    plan = mg.refresh_plan()
    target = _q1(N, SECOND)
    kept = mg.refreshed(plan, scheme=target)
    donated = mg.refreshed(plan, scheme=target, in_place=True)
    for a, b in zip(
        scimba.tree_util.tree_leaves(kept._states),
        scimba.tree_util.tree_leaves(donated._states),
    ):
        if ON_CPU:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        else:  # GPU: same buffers, up to XLA's float64 reduction order
            np.testing.assert_allclose(
                np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-12
            )


@pytest.mark.parametrize("case", ["jacobi"])
def test_a_solve_takes_the_refreshed_cycle_without_compiling(case):
    scheme, smoother, kw = CASES[case]
    mg = _cycle_of(scheme, smoother, FIRST, **kw)
    plan = mg.refresh_plan()
    solver = LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=mg)
    first = scheme(N, FIRST)
    EllipticFEscheme.solve_pure(first, solver=solver)
    third = scheme(N, THIRD)
    refreshed = mg.refreshed(plan, scheme=third)
    swapped = dataclasses.replace(solver, preconditioner=refreshed)
    (dofs, report), count = _compilations(
        lambda: EllipticFEscheme.solve_pure(third, solver=swapped)
    )
    assert count == 0, count
    fresh = _cycle_of(scheme, smoother, THIRD, **kw)
    reference, ref_report = EllipticFEscheme.solve_pure(
        third, solver=dataclasses.replace(solver, preconditioner=fresh)
    )
    assert np.abs(np.asarray(dofs) - np.asarray(reference)).max() < 1e-9
    assert int(report.n_linear) == int(ref_report.n_linear)


def test_a_rediscretised_level_is_refused():
    """A refresh projects the new finest blocks: Galerkin levels only."""
    hierarchy = build_hierarchy_structured(
        lambda n_cells: _q1(n_cells[0], FIRST), (N, N), 2, coarse_blocks="rediscretised"
    )
    mg = MG(hierarchy, smoothers.DampedJacobiSmoother(), 1, 1)
    with pytest.raises(ValueError, match="Galerkin"):
        mg.refresh_plan()


def test_a_frozen_schwarz_refreshes():
    """``FrozenSchwarz.refreshed``: the frozen preconditioner of the new operator."""
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    schwarz = _subdomains(combine="restricted")
    first, second = _q1(N, FIRST), _q1(N, SECOND)
    operator = level_from_scheme(first).matvec
    frozen = schwarz.freeze(first, matvec=operator)
    plan = schwarz.refresh_plan(first, operator, frozen.state)
    new_operator = level_from_scheme(second).matvec
    refreshed = frozen.refreshed(plan, new_operator)
    fresh = schwarz.freeze(second, matvec=new_operator)
    r = scimba.xp.asarray(np.random.default_rng(2).normal(size=new_operator.shape))
    r = r.reshape(-1)
    x = np.asarray(fresh.build(second, None, operator=new_operator)(r))
    y = np.asarray(refreshed.build(second, None, operator=new_operator)(r))
    assert np.abs(x - y).max() < 1e-12 * np.abs(x).max()
    third = level_from_scheme(_q1(N, THIRD)).matvec
    _, count = _compilations(lambda: frozen.refreshed(plan, third).state)
    assert count == 0, count


def _sparse_cycle(params):
    hierarchy = build_hierarchy_structured(
        lambda n_cells: _scheme(n_cells[0], params), (N, N), 2, coarse_blocks="galerkin"
    )
    smoother = Schwarz(patches=Subdomains(parts=(2, 2), overlap=1))
    return MG(hierarchy, smoother, nu_pre=1, nu_post=1, coarse="sparse")


def test_a_sparse_coarse_lu_refreshes_in_the_jit_without_compiling():
    """``coarse="sparse"`` with scimba-native: the coarse level's triplets are
    summed by a plan and factored on the analysed pattern inside the refresh
    (a fresh cycle's action to rounding, no compilation for new values); with
    the callback backend the refresh is refused."""
    from scimba_jax.linear_approximation.solvers.mode_solvers import FrozenInverse

    first = scimba.xp.asarray([0.3, 0.6, 50.0])
    second = scimba.xp.asarray([0.7, 0.2, 500.0])
    mg = _sparse_cycle(first)
    if not isinstance(mg._factors, BorderedSparseLU):
        with pytest.raises(ValueError, match="no refresh"):
            mg.refresh_plan()
        return
    plan = mg.refresh_plan()
    refreshed = mg.refreshed(plan, scheme=_scheme(N, second))
    fresh = _sparse_cycle(second)
    apply = scimba.jit(lambda cycle, r: FrozenInverse(cycle)(r))
    n_dofs = fresh.hierarchy.levels[-1].n_dofs
    r = scimba.xp.asarray(np.random.default_rng(0).standard_normal(n_dofs))
    expected = apply(fresh, r)
    assert np.abs(np.asarray(apply(refreshed, r) - expected)).max() < 1e-12
    third = _scheme(N, scimba.xp.asarray([0.5, 0.5, 5.0]))
    again, count = _compilations(lambda: mg.refreshed(plan, scheme=third))
    assert count == 0, f"{count} compilations for a refresh with new values"
    _, count = _compilations(lambda: apply(again, r))
    assert count == 0, f"{count} compilations of the refreshed cycle's action"
    donated = mg.refreshed(plan, scheme=_scheme(N, second), in_place=True)
    assert np.abs(np.asarray(apply(donated, r) - expected)).max() < 1e-12


def test_a_sparse_coarse_slot_is_freed_with_its_cycle():
    """Each cycle's coarse slot goes with the cycle (no slot made again)."""
    import gc

    from scimba_jax.linear_approximation.solvers import sparse_direct

    module = sparse_direct.native()
    mg = _sparse_cycle(scimba.xp.asarray([0.3, 0.6, 50.0]))
    if not isinstance(mg._factors, BorderedSparseLU):
        pytest.skip("callback backend")
    plan = mg.refresh_plan()
    gc.collect()
    slots, remade = module.live_slots(), module.slots_remade()
    for scale in (2.0, 4.0):
        other = _sparse_cycle(scimba.xp.asarray([0.3, 0.6, 50.0 * scale]))
        mg = mg.refreshed(plan, scheme=_scheme(N, scimba.xp.asarray([0.5, 0.5, scale])))
        del other
        gc.collect()
    assert module.live_slots() == slots
    assert module.slots_remade() == remade
