"""``MG(precision="float32")``: a single-precision cycle under a double Krylov.

For every kind of hierarchy (structured FEM, nested unstructured FEM, DG) and
smoother, the float32 multigrid preconditions an FGMRES to the same solution
as the float64 one, in about as many iterations -- with the cycle's own
finest operator, and with the solver's handed over. A float64 temporary left
somewhere in a cycle shows here as a dtype error in a scan.
"""

import jax
import numpy as np
import pytest
from test_jax.linear_approximation import test_multigrid as fem
from test_jax.linear_approximation import test_multigrid_dg as dg

import scimba
from scimba_jax.linear_approximation.solvers.krylov import linear_solve
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    BlockJacobiSmoother,
    DampedJacobiSmoother,
    face_patches,
    line_patches,
)

jax.config.update("jax_enable_x64", True)

HIERARCHIES = {
    "FEM structured": lambda: fem._hierarchy(n_coarse=4, n_levels=3),
    "FEM nested": lambda: fem._nested_hierarchy(2),
    "DG cellwise": lambda: dg._hierarchy(n_coarse=4, n_levels=2),
}
SMOOTHERS = {
    "Jacobi": lambda: DampedJacobiSmoother(omega=2.0 / 3.0),
    "Schwarz faces": lambda: Schwarz(patches=face_patches),
    "Schwarz lines": lambda: Schwarz(patches=line_patches, omega=0.8),
    "block Jacobi": lambda: BlockJacobiSmoother(omega=0.8),
}
CASES = [
    ("FEM structured", "Jacobi"),
    ("FEM structured", "Schwarz faces"),
    ("FEM nested", "Jacobi"),
    ("DG cellwise", "Jacobi"),
    ("DG cellwise", "block Jacobi"),
]


@pytest.fixture(scope="module")
def hierarchies():
    built = {}

    def get(name):
        if name not in built:
            built[name] = HIERARCHIES[name]()
        return built[name]

    return get


def _solve(hierarchy, preconditioner, handed_over):
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(7).normal(size=fine.n_dofs))
    apply = preconditioner.build(operator=fine.matvec if handed_over else None)
    x, n_iter, _ = linear_solve("fgmres:20", fine.matvec, b, 1e-10, apply, 200)
    return x, int(n_iter)


@pytest.mark.parametrize(
    "case, handed_over",
    [(c, h) for c, h in zip(CASES, (True, False, False, False, True))],
    ids=[" / ".join(c) for c in CASES],
)
def test_a_float32_cycle_preconditions_to_the_same_solution(
    hierarchies, case, handed_over
):
    hierarchy = hierarchies(case[0])
    smoother = SMOOTHERS[case[1]]()
    double = MG(hierarchy, smoother, nu_pre=1, nu_post=1)
    single = MG(hierarchy, smoother, nu_pre=1, nu_post=1, precision="float32")
    assert scimba.tree_util.tree_leaves(single._factors)[0].dtype == scimba.xp.float32
    x, n = _solve(hierarchy, double, handed_over)
    x32, n32 = _solve(hierarchy, single, handed_over)
    assert x32.dtype == scimba.xp.float64
    # the Krylov's tolerance, 1e-10 absolute, on solutions of norm O(1)
    assert float(scimba.xp.linalg.norm(x32 - x) / scimba.xp.linalg.norm(x)) < 1e-8
    assert n32 <= n + 2


def test_relinearise_keeps_the_precision(hierarchies):
    hierarchy = hierarchies("FEM structured")
    single = MG(hierarchy, DampedJacobiSmoother(), precision="float32")
    again = single.relinearise(scimba.xp.zeros(hierarchy.finest.n_dofs))
    assert again.precision == "float32"
    assert scimba.tree_util.tree_leaves(again._factors)[0].dtype == scimba.xp.float32


def test_a_fas_cycle_refuses_a_lower_precision(hierarchies):
    with pytest.raises(ValueError, match="linear preconditioner"):
        MG(
            hierarchies("FEM structured"),
            DampedJacobiSmoother(nonlinear=True),
            fas=True,
            precision="float32",
        )


def test_fcg_is_pcg_under_a_fixed_preconditioner(hierarchies):
    """FCG(1) with a FIXED symmetric preconditioner reproduces PCG."""
    hierarchy = hierarchies("FEM structured")
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(3).normal(size=fine.n_dofs))
    apply = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0)).build()
    x_cg, n_cg, _ = linear_solve("lax", fine.matvec, b, 1e-10, apply, 200)
    x_fcg, n_fcg, _ = linear_solve("fcg", fine.matvec, b, 1e-10, apply, 200)
    # measured: the same count, iterates equal to rounding
    assert int(n_fcg) == int(n_cg)
    assert (
        float(scimba.xp.linalg.norm(x_fcg - x_cg) / scimba.xp.linalg.norm(x_cg)) < 1e-9
    )


def test_fcg_under_a_float32_multigrid(hierarchies):
    """A float32 cycle is not a fixed symmetric operator; FCG does not care."""
    hierarchy = hierarchies("FEM structured")
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(3).normal(size=fine.n_dofs))
    smoother = DampedJacobiSmoother(omega=2.0 / 3.0)
    reference, _, _ = linear_solve(
        "lax", fine.matvec, b, 1e-10, MG(hierarchy, smoother).build(), 200
    )
    single = MG(hierarchy, smoother, precision="float32").build()
    x_fcg, n_fcg, residual = linear_solve("fcg", fine.matvec, b, 1e-10, single, 200)
    _, n_cg, _ = linear_solve("lax", fine.matvec, b, 1e-10, single, 200)
    assert float(residual) <= 1e-10
    rel = float(
        scimba.xp.linalg.norm(x_fcg - reference) / scimba.xp.linalg.norm(reference)
    )
    assert rel < 1e-8
    assert int(n_fcg) <= int(n_cg)
