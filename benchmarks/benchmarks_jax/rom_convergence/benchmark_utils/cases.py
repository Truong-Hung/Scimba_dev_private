"""The ROM problems and the reduced models of the benchmark.

They are the ones of ``tests/test_jax/rom`` (the tests directory goes on the
path, as for the other families): the problems are built once per process and
cached, a solver run is one reduced model at one rank.
"""

import functools
import sys
import time
from pathlib import Path

import numpy as np

_TESTS = Path(__file__).resolve().parents[4] / "tests" / "test_jax" / "rom"
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

import test_nonlinear_rom as NL  # noqa: E402, N812
import test_reduced_models as RM  # noqa: E402, N812

from scimba_jax.linear_approximation.solvers.newton import LinearSolve  # noqa: E402
from scimba_jax.rom.basis import POD  # noqa: E402
from scimba_jax.rom.detect import detect  # noqa: E402
from scimba_jax.rom.hyperreduction import (  # noqa: E402
    EmpiricalQuadrature,
    ResidualDEIM,
)
from scimba_jax.rom.linear import LinearROM  # noqa: E402
from scimba_jax.rom.problem import ParametricProblem  # noqa: E402

LINEAR = ("fem", "dg")


@functools.lru_cache(maxsize=None)
def linear_case(name):
    """Problem, training / test parameters, structure and snapshots."""
    if name == "fem":
        problem = ParametricProblem(RM.build_fem, solver=LinearSolve())
        mus = RM._uniform(1, *RM.FEM_RANGE, 12)
        test_mus = RM._uniform(6, *RM.FEM_RANGE, 5)
        space = RM.FEM_SPACE
    else:
        problem = ParametricProblem(RM.build_dg, solver=LinearSolve())
        low, high = [0.0, 0.2], [np.pi, 1.0]
        mus = RM._uniform(8, low, high, 16)
        test_mus = RM._uniform(9, low, high, 5)
        space = RM.DG_SPACE
    structure = detect(problem, mus)
    return dict(
        problem=problem,
        mus=mus,
        test_mus=test_mus,
        structure=structure,
        space=space,
        train=problem.snapshots(mus),
        test=problem.snapshots(test_mus),
    )


def linear_rom(name, rank, projection):
    """Error of the linear ROM, projection error of the basis, seconds."""
    case = linear_case(name)
    basis = POD(r=rank, space=case["space"]).build(case["train"])
    start = time.perf_counter()
    rom = LinearROM.build(
        case["problem"],
        basis,
        case["mus"],
        projection=projection,
        structure=case["structure"],
        residual_norm=True,
    )
    offline = time.perf_counter() - start
    start = time.perf_counter()
    error = RM._rom_error(rom, basis, case["test_mus"], case["test"])
    online = time.perf_counter() - start
    best = float(np.max(np.asarray(basis.projection_error(case["test"].values, True))))
    return dict(error=error, reference=best, offline=offline, online=online)


@functools.lru_cache(maxsize=None)
def nonlinear_case():
    """The nonlinear Q1 problem and its unreduced Galerkin ROM."""
    case = NL.Case(NL.build, NL.FEM, r=6)
    return case, case.reference()


def nonlinear_rom(rank, hyper, n_entities):
    """Distance of the hyper-reduced ROM to the unreduced one."""
    case, _ = nonlinear_case()
    basis = case.full_basis.truncate(rank)
    if hyper == "ecsw":
        method = EmpiricalQuadrature(n_entities=n_entities, tol=0.0)
    else:
        method = ResidualDEIM(m=n_entities)
    start = time.perf_counter()
    rom, _ = case.rom(method, basis=basis)
    offline = time.perf_counter() - start
    start = time.perf_counter()
    a = rom.solve_batch(case.test)
    online = time.perf_counter() - start
    return dict(
        error=case.error(a, basis),
        reference=case.error(case.reference(basis), basis),
        offline=offline,
        online=online,
    )
