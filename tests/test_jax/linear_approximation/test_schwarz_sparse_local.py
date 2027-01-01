"""Schwarz with sparse local solves (``local_solver="sparse"``, scimba-native).

Same-run invariants: the sparse factors give the dense inverses' action to
round-off in every layout (colours stacked, restricted, additive), a refresh
equals a fresh set-up and compiles nothing, a batch of refreshes is the loop,
the ``auto`` rule takes sparse factors where they are the smaller, and without
the native backend the solver falls back on dense inverses.
"""

import gc
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers import sparse_direct
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains
from scimba_jax.linear_approximation.solvers.schwarz import refresh as layout
from scimba_jax.linear_approximation.solvers.schwarz.local import (
    SparseLocal,
    sparse_patch_plan,
    summed_structure,
)
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import FrozenSchwarz
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

sys.path.insert(0, str(Path(__file__).parent))
import test_multigrid_refresh as cases  # noqa: E402

NATIVE = (
    sparse_direct.native() is not None
    and sparse_direct.backend_of() == "ffi"
    and sparse_direct.platform() == "cpu"
)
native_only = pytest.mark.skipif(not NATIVE, reason="the native backend on the CPU")
LAYOUTS = ("multiplicative", "restricted", "additive")


def _schwarz(combine, solver, parts=(2, 2)):
    return Schwarz(
        patches=Subdomains(parts=parts, overlap=1), combine=combine, local_solver=solver
    )


@pytest.fixture(scope="module")
def operators():
    schemes = [cases._q1(cases.N, p) for p in (cases.FIRST, cases.SECOND, cases.THIRD)]
    return schemes, [level_from_scheme(s).matvec for s in schemes]


def _action(frozen, scheme, operator, r):
    return np.asarray(frozen.build(scheme, None, operator=operator)(r))


@pytest.mark.parametrize("combine", LAYOUTS)
def test_sparse_local_solves_are_the_dense_inverses(operators, combine):
    (scheme, *_), (operator, *_) = operators
    r = scimba.xp.asarray(np.random.default_rng(0).normal(size=operator.shape[0]))
    dense = _schwarz(combine, "inverse").freeze(scheme, matvec=operator)
    sparse = _schwarz(combine, "sparse").freeze(scheme, matvec=operator)
    expected = _action(dense, scheme, operator, r)
    got = _action(sparse, scheme, operator, r)
    assert sparse.state.sizes[1] == ("sparse" if NATIVE else "inverse")
    assert np.abs(got - expected).max() <= 1e-12 * np.abs(expected).max()


@native_only
@pytest.mark.parametrize("combine", LAYOUTS)
def test_a_sparse_refresh_is_a_fresh_set_up_and_compiles_nothing(operators, combine):
    schemes, ops = operators
    schwarz = _schwarz(combine, "sparse")
    frozen = schwarz.freeze(schemes[0], matvec=ops[0])
    plan = schwarz.refresh_plan(schemes[0], ops[0], frozen.state)
    refreshed = frozen.refreshed(plan, ops[1])
    fresh = schwarz.freeze(schemes[1], matvec=ops[1])
    r = scimba.xp.asarray(np.random.default_rng(1).normal(size=ops[1].shape[0]))
    expected = _action(fresh, schemes[1], ops[1], r)
    got = _action(refreshed, schemes[1], ops[1], r)
    assert np.abs(got - expected).max() <= 1e-12 * np.abs(expected).max()
    _, count = cases._compilations(lambda: frozen.refreshed(plan, ops[2]).state)
    assert count == 0, f"{count} compilations for a refresh with new values"


@native_only
def test_a_batch_of_sparse_refreshes_is_the_loop(operators):
    """``vmap`` over two operators' values: refresh and application (additive:
    the application reads no operator)."""
    schemes, ops = operators
    schwarz = _schwarz("additive", "sparse")
    frozen = schwarz.freeze(schemes[0], matvec=ops[0])
    plan = schwarz.refresh_plan(schemes[0], ops[0], frozen.state)
    r = scimba.xp.asarray(np.random.default_rng(2).normal(size=ops[0].shape[0]))

    def act(values):
        state = layout.refresh_layout(plan, frozen.state, values)
        return FrozenSchwarz(schwarz, state, None, None).build(
            schemes[0], None, operator=ops[0]
        )(r)

    values = jnp.stack([ops[1].coo()[0], ops[2].coo()[0]])
    batched = scimba.jit(scimba.vmap(act))(values)
    loop = jnp.stack([scimba.jit(act)(v) for v in values])
    assert jnp.abs(batched - loop).max() <= 1e-13 * jnp.abs(loop).max()


@native_only
def test_a_multigrid_with_sparse_local_solves_refreshes_without_compiling():
    first, second = cases.FIRST, cases.SECOND

    def cycle(params, solver):
        return cases._cycle_of(
            cases._q1, lambda: _schwarz("multiplicative", solver), params
        )

    mg = cycle(first, "sparse")
    plan = mg.refresh_plan()
    target = cases._q1(cases.N, second)
    refreshed = mg.refreshed(plan, scheme=target)
    solver = cases.LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=refreshed)
    dofs, report = cases.EllipticFEscheme.solve_pure(target, solver=solver)
    dense = cases.LinearKrylov(
        tol=1e-10, cg_solver="lax", preconditioner=cycle(second, "inverse")
    )
    reference, dense_report = cases.EllipticFEscheme.solve_pure(target, solver=dense)
    assert np.abs(np.asarray(dofs) - np.asarray(reference)).max() < 1e-9
    assert int(report.n_linear) == int(dense_report.n_linear)
    third = cases._q1(cases.N, cases.THIRD)
    _, count = cases._compilations(lambda: mg.refreshed(plan, scheme=third))
    assert count == 0, f"{count} compilations for a refresh with new values"


def test_the_rule_compares_the_bytes_of_dense_and_sparse_factors(operators):
    """``SparseLocal.cheaper``: a dense inverse reads 8 w^2 bytes per patch, a
    sparse LU 12 per entry of L + U; small overlapping blocks of a Q1 operator
    are nearly dense in their factors, one long strip is not."""
    (scheme, *_), (operator, *_) = operators
    n_dofs = operator.shape[0]
    _, _, _, indptr, columns = summed_structure(
        tuple(np.asarray(t) for t in operator.coo()), n_dofs
    )
    strip = np.arange(n_dofs)[None, :]  # one patch: the whole (banded) operator
    plan = sparse_patch_plan(indptr, columns, strip, np.ones_like(strip), n_dofs)
    assert SparseLocal.cheaper(plan)  # 9 entries per row against 81 per row
    # the four nodes of one cell: a full 4 x 4 block, 12 * 16 > 8 * 16
    cell = np.array([[0, 1, 9, 10]])
    plan = sparse_patch_plan(indptr, columns, cell, np.ones_like(cell), n_dofs)
    assert plan.nnz[0] == 16
    assert not SparseLocal.cheaper(plan)


@native_only
def test_auto_takes_sparse_factors_for_wide_patches():
    """Patches of more than ``BANDED_MIN_WIDTH`` unknowns of a Q1 operator: the
    sparse factors are smaller than the dense inverses (and the same action)."""
    scheme = cases._q1(32, cases.FIRST)
    operator = level_from_scheme(scheme).matvec
    auto = _schwarz("additive", "auto", parts=(1, 2)).freeze(scheme, matvec=operator)
    assert auto.state.sizes[1] == "sparse"
    dense = _schwarz("additive", "inverse", parts=(1, 2)).freeze(
        scheme, matvec=operator
    )
    r = scimba.xp.asarray(np.random.default_rng(3).normal(size=operator.shape[0]))
    expected = _action(dense, scheme, operator, r)
    got = _action(auto, scheme, operator, r)
    assert np.abs(got - expected).max() <= 1e-10 * np.abs(expected).max()


@native_only
def test_a_sparse_state_frees_its_slot(operators):
    (scheme, *_), (operator, *_) = operators
    module = sparse_direct.native()
    gc.collect()
    slots, factors = module.live_slots(), module.live_factors()
    frozen = _schwarz("additive", "sparse").freeze(scheme, matvec=operator)
    assert module.live_factors() > factors
    del frozen
    gc.collect()
    assert (module.live_slots(), module.live_factors()) == (slots, factors)
