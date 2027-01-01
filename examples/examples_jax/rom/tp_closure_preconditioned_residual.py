"""Closure manifold and the metric of the residual (the TP of the course).

    -(kappa(u; mu) u')' = f(x; mu) on ]0, 1[,   u(0) = u(1) = 0,
    kappa = mu_0 + u^2,   f = 20 exp(-(x - mu_1)^2 / (2 sigma^2)),   sigma = 0.04,

``mu_0 in [0.05, 0.5]``, ``mu_1 in [0.25, 0.75]`` (a moving source), P1 FEM on
257 cells. The reduced model is the closure manifold ``u = Psi_r a + Psi_s
g(a)`` (4 resolved POD modes, 16 closure modes), fitted by LSPG:

    min_a || R(u(a)) ||_Y,   normal equations  J^T Y R = 0.

They are a Petrov-Galerkin projection whose test space is ``Y J``: the choice
of the metric ``Y`` IS the choice of the test space. With the Euclidean
``Y = I`` the minimiser is wrong (``R ~ -Delta e``: an ``H^2`` norm of the
error); with ``Y = P^T P``, ``P = L_0^{-1}`` the inverse of the LINEAR part (the
Laplacian), ``||P R|| ~ ||e||`` and the closure recovers its reconstruction
error. ``P`` can be the exact inverse, a multigrid cycle of the Laplacian, the
FOM's preconditioner: ``residual_metric=PreconditionedMetric(...)``.

Hyper-reduced (``ResidualDEIM``), ``P`` is applied OFFLINE to the ``m``
residual modes (``W = (P U)^T (P U)``, ``m`` applications) and the online stage
does not see it; without hyper-reduction (``hyper_reduction="none"``) it is
applied online, an ``O(N)`` cost the report states.

The closure ``g`` is the TP's network replaced by a closed-form fit (a tanh
layer with fixed random weights and a ridge-regression output: no training
loop). The reduced problem is started at the mean of the training coefficients
(the TP's ``u_ref``).
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import ResidualDEIM
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.manifold import FeatureManifold, FeatureMap
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.residual_metric import PreconditionedMetric
from scimba_jax.utils.scimba_pytree import ScimbaPytree

SIGMA, R, Q = 0.04, 4, 16


# 1. The PDE: mu is a leaf of the conductivity and of the source.
def zero(x):
    return scimba.xp.zeros(1)


def unit(x, u):
    return scimba.xp.eye(1)


class Kappa(ScimbaPytree):
    """``mu_0 + u^2``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return (self.mu[0] + u[0] * u[0]) * scimba.xp.eye(1)


class Source(ScimbaPytree):
    """``20 exp(-(x - mu_1)^2 / (2 sigma^2))``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d = (x[0] - self.mu[1]) / SIGMA
        return 20.0 * scimba.xp.exp(-0.5 * d * d)


def scheme_of(space, diffusion, source):
    form = NLEllipticWeakForm(dim=1, A=diffusion, f=source)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )


def build(space, mu):
    return scheme_of(space, Kappa(mu), Source(mu))


# 2. The space, the FOM (dense Newton) and the problem.
mesh = cartesian_mesh(n_cells=(257,), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = ParametricProblem(
    build,
    shared=space,
    solver=NewtonSolver(max_iter=30, tol=1e-12),
    matrix_free=False,
)

# 3. 400 training and 100 test parameters, the snapshots, a POD of 20 modes.
rng = np.random.default_rng(0)
low, high = [0.05, 0.25], [0.5, 0.75]
train_mus = scimba.xp.asarray(rng.uniform(low, high, (400, 2)))
test_mus = scimba.xp.asarray(rng.uniform(low, high, (100, 2)))
S = problem.snapshots(train_mus)
u_fom, report = problem.solve_batch(test_mus)
assert bool(report.converged.all())
full = POD(r=R + Q, space=space).build(S)
l2 = full.full_inner_product()


# 4. The closure manifold: B = [Psi_r | Psi_s diag(b) V^T], phi(a) = [a; a/s;
# tanh(W a / s + c)], V the ridge fit of the closure modes on random features.
class RandomFeatures(FeatureMap):
    def __init__(self, weights, bias, scale):
        self.weights, self.bias, self.scale = weights, bias, scale

    def __call__(self, z):
        s = z / self.scale
        return scimba.xp.concatenate(
            [z, s, scimba.xp.tanh(s @ self.weights + self.bias)]
        )


class FirstEntries(ScimbaPytree):
    """The encoder: the resolved coefficients ``Psi_r^T X u``."""

    def __init__(self, r):
        self.r = int(r)

    def __call__(self, c):
        return c[: self.r]


modes = np.asarray(full.modes)
coords = np.asarray(l2.apply(full.modes)).T @ np.asarray(S.values)
a_tr, b_tr = coords[:R].T, coords[R:].T
a_scale, b_scale = a_tr.std(0), b_tr.std(0)
K, RIDGE = 200, 1e-8
w_rf, c_rf = rng.normal(size=(R, K)), rng.uniform(-1.0, 1.0, K)
feats = np.concatenate([a_tr / a_scale, np.tanh((a_tr / a_scale) @ w_rf + c_rf)], 1)
gram = feats.T @ feats + RIDGE * len(feats) * np.eye(feats.shape[1])
v = np.linalg.solve(gram, feats.T @ (b_tr / b_scale))
big_b = np.concatenate([modes[:, :R], (modes[:, R:] * b_scale) @ v.T], axis=1)
manifold = FeatureManifold(
    RandomFeatures(
        scimba.xp.asarray(w_rf), scimba.xp.asarray(c_rf), scimba.xp.asarray(a_scale)
    ),
    scimba.xp.asarray(big_b),
    space=space,
    r=R,
    encoder=FirstEntries(R),
)
a_exact = np.asarray(manifold.coefficients(u_fom.T)).T
u_rec = np.stack([np.asarray(manifold.decode(a)) for a in a_exact])


def error(u):
    return float(np.mean(np.asarray(l2.norm((u - u_fom).T) / l2.norm(u_fom.T))))


print(f"reconstruction at the exact a:     {error(u_rec):.2e}")
print(
    "projection on 20 modes:            "
    f"{error(np.asarray(full.reconstruct(full.coefficients(u_fom.T)).T)):.2e}"
)

# 5. The metrics: Y = I, and P = L_0^{-1}, the inverse of the linear part (the
# Laplacian of the same space), applied through its energy product.
energy = InnerProduct.energy(scheme_of(space, unit, zero))
metrics = {
    "Y = I": InnerProduct.identity(energy.n),
    "Y = P^T P, P = L_0^-1": PreconditionedMetric.inverse_of(energy),
}
a0 = scimba.xp.asarray(np.mean(np.asarray(manifold.coefficients(S.values)), axis=1))


@scimba.jit
def solve_one(rom, mu):
    return rom.solve_pure(mu, a0)[0]


for hyper_name, hyper in (
    ("no hyper-reduction", "none"),
    ("DEIM m=60", ResidualDEIM(m=60)),
):
    for name, metric in metrics.items():
        rom, rep = NonlinearROM.build(
            problem,
            None,
            train_mus,
            manifold=manifold,
            snapshots=S,
            hyper_reduction=hyper,
            projection="lspg",
            residual_metric=metric,
            return_report=True,
        )
        z = scimba.xp.stack([solve_one(rom, mu) for mu in test_mus])
        u = np.asarray(
            scimba.vmap(lambda zz, mm: rom.field(zz, mm).dofs())(z, test_mus)
        )
        cost = rep.get("metric_cost", rep.get("online_cost"))
        print(f"{hyper_name:20s} {name:24s} error {error(u):.2e}   [{cost}]")
