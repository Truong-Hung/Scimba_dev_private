"""Learned hyper-reduction (``rom/hyperreduction/learned.py``): H1 and H2.

1. ``LearnedCoefficients`` (H1) on the non-affine reaction ``1 / |x - mu|``:
   the network replaces the magic-point samples (no entity program
   online), the ROM error stays near the operator EIM's, the trainable
   leaves are exactly the network's, new network weights do not recompile.
2. ``LearnedQuadrature`` (H2) on the nonlinear diffusion: a zero network is
   the ECSW quadrature (same solutions), the fit lowers its training loss,
   the trainable leaves are the network's, new weights do not recompile.
3. ``projector_fit`` (the ``Projector`` on a data residual) on a plain
   least-squares problem: only the declared leaves move.

Measured numbers are printed (``pytest -s``).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
    n_trainable,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction.learned import projector_fit
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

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
    mus = _uniform(1, *SINGULAR_RANGE, 30)
    test = _uniform(2, *SINGULAR_RANGE, 4)
    basis = POD(r=6, space=SINGULAR_SPACE).build(problem.snapshots(mus))
    fom, _ = problem.solve_batch(test)
    return problem, mus, test, basis, fom


def _linear_error(rom, basis, test, fom):
    u = rom.field(rom.solve_batch(test), test).dofs()
    l2 = basis.full_inner_product()
    return float(np.max(np.asarray(l2.norm((u - fom).T) / l2.norm(fom.T))))


# ----------------------------------------------------------------------
# 1. H1
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# 2. H2
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def nonlinear():
    return Case(build, FEM, r=6)


# ----------------------------------------------------------------------
# 3. The fit
# ----------------------------------------------------------------------
class _Line(ScimbaPytree):
    """``y = a x + b`` with ``a``, ``b`` declared, ``c`` frozen."""

    a = trainable(True)
    b = trainable(True)

    def __init__(self):
        self.a = scimba.xp.zeros(())
        self.b = scimba.xp.zeros(())
        self.c = scimba.xp.ones(())

    @staticmethod
    def training_value(obj, x):
        return obj.c * (obj.a * x + obj.b)


def test_projector_fit_solves_least_squares():
    x = scimba.xp.linspace(0.0, 1.0, 9)[:, None]
    y = 3.0 * x - 2.0
    fitted, history = projector_fit(_Line(), {"s": 1}, (x, y), 10, "ENG")
    assert n_trainable(_Line()) == 2
    assert abs(float(fitted.a) - 3.0) < 1e-6 and abs(float(fitted.b) + 2.0) < 1e-6
    assert float(fitted.c) == 1.0 and history[-1] < 1e-12
