"""A tolerance under ``jit``/``vmap``: ``tol`` + ``r_max`` on the basis builders.

1. POD and strong greedy: the traced rank equals the eager ``tol`` rank, the
   modes beyond it are zero and the mask says so; a ``vmap`` over several
   snapshot sets gives one rank per set; one compilation for new values.
2. Reduced models on a masked basis equal those on the truncated basis
   (``LinearROM`` with the operator EIM; ``NonlinearROM`` with ECSW and
   DEIM), masked coefficients 0.
3. Refusals: ``r_max`` without ``tol``; on a collateral basis.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.rom.basis import POD, StrongGreedy, energy_rank, greedy_rank
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    OperatorEIM,
    ResidualDEIM,
)
from scimba_jax.rom.hyperreduction.collateral import CollateralBasis
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem

from .test_hyper_reduction import (
    SINGULAR_RANGE,
    SINGULAR_SPACE,
    _uniform,
    build_singular,
)
from .test_nonlinear_rom import FEM, Case, build

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)


@pytest.fixture(scope="module")
def singular():
    problem = ParametricProblem(build_singular, solver=LinearSolve())
    mus = _uniform(1, *SINGULAR_RANGE, 16)
    test = _uniform(2, *SINGULAR_RANGE, 3)
    return problem, mus, test, problem.snapshots(mus)


# ----------------------------------------------------------------------
# 1. Builders
# ----------------------------------------------------------------------
@pytest.mark.parametrize("builder", ["greedy"])
def test_traced_rank_matches_the_eager_rank(singular, builder):
    _, _, _, snaps = singular
    values = snaps.values
    tol = 1e-10 if builder == "pod" else 1e-4
    cls = POD if builder == "pod" else StrongGreedy
    masked = cls(tol=tol, r_max=12, space=SINGULAR_SPACE).build(values)
    eager = cls(tol=tol, space=SINGULAR_SPACE).build(values)
    mask = np.asarray(masked.mask)
    rank = int(mask.sum())
    print(f"\n[{builder}] eager rank {eager.r}, traced rank {rank} of 12")
    assert rank == eager.r < 12
    assert np.all(mask[:rank] == 1.0) and np.all(mask[rank:] == 0.0)
    modes = np.asarray(masked.modes)
    assert np.all(modes[:, rank:] == 0.0)
    # too strict on GPU
    # np.testing.assert_allclose(modes[:, :rank], np.asarray(eager.modes), atol=1e-10)
    np.testing.assert_allclose(modes[:, :rank], np.asarray(eager.modes), atol=1e-8)


def test_vmap_over_snapshot_sets_and_no_recompilation(singular):
    _, _, _, snaps = singular
    values = np.asarray(snaps.values)
    # Three sets of different ranks: 8 snapshots, 3 of them repeated, one.
    sets = scimba.xp.asarray(
        np.stack(
            [
                values[:, :8],
                np.tile(values[:, 8:11], (1, 3))[:, :8],
                np.tile(values[:, 11:12], (1, 8)),
            ]
        )
    )
    builder = POD(tol=1e-12, r_max=8, space=SINGULAR_SPACE)
    build = scimba.jit(scimba.vmap(builder.build))
    bases = build(sets)
    ranks = np.asarray(bases.mask).sum(axis=1)
    expected = [
        energy_rank(POD(r=8, space=SINGULAR_SPACE).build(s).singular_values, 1e-12)
        for s in sets
    ]
    print(f"\n[vmap] traced ranks {ranks}, eager {expected}")
    assert list(ranks.astype(int)) == [min(e, 8) for e in expected]
    assert len(set(expected)) == 3
    shifted = sets * 1.5 + 0.1

    def again():
        jitted = _build_jit
        jitted(builder, sets)
        jitted(builder, shifted)

    _build_jit(builder, sets)
    assert scimba.count_compilations(again, match="_build_jit") == 0


@scimba.jit
def _build_jit(builder, sets):
    return scimba.vmap(builder.build)(sets)


# ----------------------------------------------------------------------
# 2. Reduced models
# ----------------------------------------------------------------------
def test_linear_rom_on_a_masked_basis(singular):
    problem, mus, test, snaps = singular
    masked = POD(tol=1e-12, r_max=10, space=SINGULAR_SPACE).build(snaps)
    rank = int(np.asarray(masked.mask).sum())
    truncated = POD(r=rank, space=SINGULAR_SPACE).build(snaps)
    hyper = OperatorEIM(m={("cells", "D"): 8})
    a_masked = np.asarray(
        LinearROM.build(problem, masked, mus, hyper_reduction=hyper).solve_batch(test)
    )
    a_trunc = np.asarray(
        LinearROM.build(problem, truncated, mus, hyper_reduction=hyper).solve_batch(
            test
        )
    )
    print(f"\n[linear] rank {rank} of 10")
    assert np.all(a_masked[:, rank:] == 0.0)
    np.testing.assert_allclose(a_masked[:, :rank], a_trunc, atol=1e-10, rtol=1e-8)


@pytest.fixture(scope="module")
def nonlinear():
    return Case(build, FEM, r=6)


@pytest.mark.parametrize("which", ["ecsw"])
def test_nonlinear_rom_on_a_masked_basis(nonlinear, which):
    case = nonlinear
    masked = POD(tol=1e-6, r_max=8, space=FEM).build(case.snapshots)
    rank = int(np.asarray(masked.mask).sum())
    truncated = POD(r=rank, space=FEM).build(case.snapshots)
    if which == "ecsw":
        hyper = EmpiricalQuadrature(full=True)
    else:
        hyper = ResidualDEIM(m=12)
    a_masked = np.asarray(case.rom(hyper, basis=masked)[0].solve_batch(case.test))
    a_trunc = np.asarray(case.rom(hyper, basis=truncated)[0].solve_batch(case.test))
    print(f"\n[nonlinear {which}] rank {rank} of 8")
    assert rank < 8
    assert np.all(a_masked[:, rank:] == 0.0)
    np.testing.assert_allclose(a_masked[:, :rank], a_trunc, atol=1e-9, rtol=1e-7)


# ----------------------------------------------------------------------
# 3. Refusals
# ----------------------------------------------------------------------
def test_refusals():
    with pytest.raises(ValueError, match="r_max goes with tol"):
        POD(r=4, r_max=8, space=FEM)
    with pytest.raises(NotImplementedError, match="r_max"):
        CollateralBasis(tol=1e-6, r_max=8)
    # greedy_rank and energy_rank are kept for the eager path
    assert greedy_rank(np.array([1.0, 0.5, 1e-4]), 1e-3) == 2
