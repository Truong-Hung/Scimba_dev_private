"""The case of the course TP (``correction_tp_reduction_fermeture``), in scimba.

Nonlinear parametric elliptic problem on ``]0, 1[``, ``u(0) = u(1) = 0``:

    -(kappa(u; mu) u')' = f(x; mu),   kappa = mu_0 + u^2,
    f = 20 exp(-(x - mu_1)^2 / (2 sigma^2)),   sigma = 0.04,

``mu_0 in [0.05, 0.5]``, ``mu_1 in [0.25, 0.75]`` (a moving source), P1 FEM on
257 cells (256 interior nodes, the TP's ``n``). The reduced model is a CLOSURE
manifold ``u = Psi_r a + Psi_s g(a)``: ``r = 4`` resolved POD modes, the 16
next ones written as a function of the first four. ``g`` is a closed-form
random-feature regression (a tanh layer with fixed random weights, ridge fit of
the output: the TP's MLP trained with Adam, without a training loop), a
:class:`~scimba_jax.rom.manifold.base.FeatureManifold` with
``B = [Psi_r | Psi_s diag(b) V^T]`` and ``phi(a) = [a; a/s; tanh(W a/s + c)]``.

The reduced problem is solved from the mean of the training coefficients (the
TP's ``u_ref``: this POD is not centred, a start at ``a = 0`` is ``u = 0``).
``TPCase(center="mean")`` centres the POD instead (``CenteredManifold``: the mean
snapshot ``u_ref`` is a constant column of the modes), and
``solve(initial="zero")`` starts at ``a = 0``.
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
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.manifold import (
    CenteredManifold,
    FeatureManifold,
    FeatureMap,
    center_snapshots,
)
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree

SIGMA = 0.04
LOW, HIGH = [0.05, 0.25], [0.5, 0.75]
R, Q = 4, 16  # resolved modes, closure modes (N = 20 in the TP)


def zero(x):
    return scimba.xp.zeros(1)


def identity_diffusion(x, u):
    return scimba.xp.eye(1)


class Kappa(ScimbaPytree):
    """``(mu_0 + u^2)``."""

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


def build(space, mu):
    form = NLEllipticWeakForm(dim=1, A=Kappa(mu), f=Source(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )


def make_space(n_cells=257):
    mesh = cartesian_mesh(n_cells=(n_cells,), quad_order=3)
    return VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


def laplacian_energy(space):
    """The energy product of the LINEAR part ``-u''`` (``L_0`` of the TP)."""
    form = NLEllipticWeakForm(dim=1, A=identity_diffusion, f=zero)
    scheme = EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )
    return InnerProduct.energy(scheme)


class RandomFeatures(FeatureMap):
    """``phi(a) = [a; a / s; tanh(W a / s + c)]``."""

    def __init__(self, weights, bias, scale):
        self.weights = weights
        self.bias = bias
        self.scale = scale

    def __call__(self, z):
        s = z / self.scale
        return scimba.xp.concatenate(
            [z, s, scimba.xp.tanh(s @ self.weights + self.bias)]
        )


class FirstEntries(ScimbaPytree):
    """The encoder: the first ``r`` coefficients ``Psi_r^T X u`` of ``B^T X u``."""

    def __init__(self, r):
        self.r = int(r)

    def __call__(self, c):
        return c[: self.r]


def closure_manifold(full, space, snapshots, r=R, k=200, ridge=1e-8, seed=1):
    """``u = Psi_r a + Psi_s g(a)`` with ``g`` a ridge fit on random tanh features."""
    inner = full.full_inner_product()
    modes = np.asarray(full.modes)
    values = np.asarray(getattr(snapshots, "values", snapshots))
    coords = np.asarray(inner.apply(full.modes)).T @ values  # (N, S)
    a, b = coords[:r].T, coords[r:].T
    a_scale, b_scale = a.std(0), b.std(0)
    rng = np.random.default_rng(seed)
    weights, bias = rng.normal(size=(r, k)), rng.uniform(-1.0, 1.0, k)
    feats = np.concatenate([a / a_scale, np.tanh((a / a_scale) @ weights + bias)], 1)
    gram = feats.T @ feats + ridge * len(feats) * np.eye(feats.shape[1])
    v = np.linalg.solve(gram, feats.T @ (b / b_scale))  # (r + k, q)
    big_b = np.concatenate([modes[:, :r], (modes[:, r:] * b_scale) @ v.T], axis=1)
    phi = RandomFeatures(
        scimba.xp.asarray(weights), scimba.xp.asarray(bias), scimba.xp.asarray(a_scale)
    )
    return FeatureManifold(
        phi, scimba.xp.asarray(big_b), space=space, r=r, encoder=FirstEntries(r)
    )


@scimba.jit
def _solve_one(rom, mu, a0):
    return rom.solve_pure(mu, a0)[0]


class TPCase:
    """The FOM, 400 training and 100 test parameters, the POD of ``R + Q`` modes."""

    def __init__(self, n_train=400, n_test=100, n_cells=257, center=None):
        self.space = make_space(n_cells)
        self.problem = ParametricProblem(
            build,
            shared=self.space,
            solver=NewtonSolver(max_iter=30, tol=1e-12),
            matrix_free=False,
        )
        rng = np.random.default_rng(0)
        self.train = scimba.xp.asarray(rng.uniform(LOW, HIGH, (n_train, 2)))
        self.test = scimba.xp.asarray(rng.uniform(LOW, HIGH, (n_test, 2)))
        self.snapshots = self.problem.snapshots(self.train)
        self.fom, report = self.problem.solve_batch(self.test)
        assert bool(report.converged.all())
        fitted = self.snapshots
        if center is not None:
            fitted, u_ref = center_snapshots(self.snapshots, center)
        self.full = POD(r=R + Q, space=self.space).build(fitted)
        self.l2 = self.full.full_inner_product()
        self.energy = laplacian_energy(self.space)
        self.manifold = closure_manifold(self.full, self.space, fitted)
        if center is not None:
            self.manifold = CenteredManifold(self.manifold, u_ref)
        coeffs = self.manifold.coefficients(
            getattr(self.snapshots, "values", self.snapshots)
        )
        self.a0 = scimba.xp.asarray(np.mean(np.asarray(coeffs), axis=1))

    def error(self, u):
        """Mean relative L2 error of ``(B, N)`` fields against the FOM."""
        gap = self.l2.norm((u - self.fom).T) / self.l2.norm(self.fom.T)
        return float(np.mean(np.asarray(gap)))

    def solve(self, rom, mus=None, initial="mean"):
        """``(B, N)`` fields of the solves (``initial``: ``"mean"`` or ``"zero"``)."""
        mus = self.test if mus is None else mus
        a0 = self.a0 if initial == "mean" else None
        z = scimba.xp.stack([_solve_one(rom, mu, a0) for mu in mus])
        return np.asarray(scimba.vmap(lambda zz, mm: rom.field(zz, mm).dofs())(z, mus))
