"""A thermal block on quadratic B-splines: a batch of solves and a gradient.

    -div(mu(x) grad u) = 1   on (0, 1)^2,    u = 0 on the boundary
    mu(x) = mu_k  on the vertical stripe k of three

The spline counterpart of the full-order solves of ``rom/thermal_block.py``
(Lagrange, one V-cycle per member): only the space changes,
``spline_derham_space(mesh, "h1", 2)``. Three things are shown.

* A batch of solves over the coefficients ``mu`` (``solve_pure_batch``, one
  ``vmap``), each member preconditioned by its own V-cycle (``per_solve``:
  the Galerkin coarse operators of THAT member, built inside the solve).
  The batch equals the loop of single solves, and a new batch of
  coefficients compiles nothing.
* The gradient of a quantity of interest (the mean temperature) with respect
  to ``mu``, through the solve (its adjoint), against central differences.
* The quantity of interest over a sweep of ``mu_1``, one batched call.
"""

import logging

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

xp = scimba.xp
N, P = 32, 2


class Stripes(ScimbaPytree):
    """``mu_k I`` on the vertical stripe ``k`` of three."""

    def __init__(self, mu):
        self.mu = xp.asarray(mu)

    def __call__(self, x):
        k = xp.clip(xp.floor(3 * x[0]), 0, 2).astype(int)
        return self.mu[k] * xp.eye(2)


def _one(x):
    return xp.ones(())


def _zero(x):
    return xp.zeros(1)


SPACES = {
    n: spline_derham_space(cartesian_mesh((n, n), quad_order=P + 2), "h1", P)
    for n in (N, N // 2, N // 4)
}


def thermal(n, mu):
    form = EllipticWeakForm(dim=2, A=Stripes(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)
    return EllipticFEscheme(model, SPACES[n])


def build(_shared, mu):
    return thermal(N, mu)


reference = xp.asarray([1.0, 1.0, 1.0])
hierarchy = build_hierarchy_structured(
    lambda n: thermal(int(n[0]), reference), (N, N), 3, coarse_blocks="galerkin"
)
solver = LinearKrylov(tol=1e-10, preconditioner=per_solve(MG(hierarchy, setup=False)))


@scimba.jit
def batch(mus):
    return EllipticFEscheme.solve_pure_batch(build, None, mus, solver=solver)


def count_compilations(fn):
    messages = []

    class Record(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("jax")
    handler, level = Record(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            out = fn()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return out, sum(m.startswith("Compiling") for m in messages)


rng = np.random.default_rng(0)
mus = xp.asarray(10.0 ** rng.uniform(-1, 1, (8, 3)))
dofs, report = batch(mus)
for b in range(3):
    one, single = EllipticFEscheme.solve_pure(build(None, mus[b]), solver=solver)
    gap = float(xp.abs(dofs[b] - one).max() / xp.abs(one).max())
    print(
        f"member {b}: batch vs single solve {gap:.1e}, "
        f"{int(report.n_linear[b])} / {int(single.n_linear)} CG iterations"
    )
(_, fresh), compiled = count_compilations(
    lambda: batch(xp.asarray(10.0 ** rng.uniform(-1, 1, (8, 3))))
)
print(
    f"a new batch of 8 coefficients: {compiled} compilations, "
    f"{int(np.asarray(fresh.n_linear).max())} CG iterations at most"
)


def mean_temperature(mu):
    dofs, _ = EllipticFEscheme.solve_pure(build(None, mu), solver=solver)
    return xp.mean(dofs)


mu = xp.asarray([1.0, 0.3, 4.0])
gradient = np.asarray(scimba.jit(scimba.grad(mean_temperature))(mu))
step = 1e-5
finite = [
    (
        float(mean_temperature(mu.at[k].add(step)))
        - float(mean_temperature(mu.at[k].add(-step)))
    )
    / (2 * step)
    for k in range(3)
]
print(f"d(mean u)/d mu, adjoint: {np.round(gradient, 6)}")
print(f"           finite diff.: {np.round(finite, 6)}")

sweep = np.geomspace(0.05, 20.0, 32)
mus = xp.asarray(np.stack([sweep, np.ones_like(sweep), np.ones_like(sweep)], 1))
dofs, _ = scimba.jit(
    lambda m: EllipticFEscheme.solve_pure_batch(build, None, m, solver=solver)
)(mus)
figure, ax = plt.subplots(figsize=(6, 4))
ax.semilogx(sweep, np.asarray(dofs).reshape(len(sweep), -1).mean(1), "o-")
ax.set_xlabel("mu_1 (mu_2 = mu_3 = 1)")
ax.set_ylabel("mean of the spline coefficients of u")
ax.set_title("Thermal block on quadratic B-splines, one batched solve")
figure.tight_layout()
plt.show()
