"""The parametric benchmarks of the continuous decoder (phase C1).

- P1: ``-Delta u = f`` on ``(-pi/2, pi/2)^2``, ``u = 0`` on the boundary,
  ``u = exp(-r2/2) sin(k x) sin(k y)``, ``r2 = (x-mu1)^2 + (y-mu2)^2``,
  ``k = 2``, ``mu in [-0.5, 0.5]^2``.
- P2: ``-div(D grad u) = f`` on the unit square, ``u = 0`` on the boundary,
  ``D = [[eps x^2 + y^2, (eps-1) x y], [(eps-1) x y, x^2 + eps y^2]]``,
  ``f = exp(-((x-mu1)^2 + (y-mu2)^2) / (0.025 sigma^2))``,
  ``mu = (mu1, mu2, eps, sigma)``.
- P3: ``-Delta u = 0`` on the annulus ``0.25 < |x| < 1``, Dirichlet
  ``g_E = 1 - ln(mu)/ln(4)`` on the outer circle, Robin ``du/dn + u = g_R``,
  ``g_R = 2 + (4 - ln(mu))/ln(4)`` on the inner one (``n`` the outward normal
  of the domain); exact ``u = 1 - ln(mu |x|)/ln(4)``, ``mu in [2.4, 2.6]``.

Module-level builds (stable identities); ``mu`` is a leaf of every callable.
"""

from __future__ import annotations

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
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
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Robin
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree

KAPPA = 2.0
P1_LOW, P1_HIGH = [-0.5, -0.5], [0.5, 0.5]
P2_LOW, P2_HIGH = [0.4, 0.4, 0.01, 0.1], [0.6, 0.6, 1.0, 0.8]
P2_TEST = [
    [0.51, 0.54, 0.52, 0.55],
    [0.48, 0.53, 0.41, 0.89],
    [0.46, 0.52, 0.05, 0.12],
]
P3_LOW, P3_HIGH = [2.4], [2.6]
P3_INNER, P3_OUTER = 0.25, 1.0
BOXES = {"P1": (P1_LOW, P1_HIGH), "P2": (P2_LOW, P2_HIGH), "P3": (P3_LOW, P3_HIGH)}


def zero(x):
    return scimba.xp.zeros(1)


def identity2(x, u):
    return scimba.xp.eye(2)


# -- P1 ---------------------------------------------------------------------
def p1_exact_np(x, y, mu):
    """The exact P1 solution (numpy or jnp, broadcast)."""
    xp = scimba.xp
    r2 = (x - mu[0]) ** 2 + (y - mu[1]) ** 2
    return xp.exp(-r2 / 2) * xp.sin(KAPPA * x) * xp.sin(KAPPA * y)


class P1Source(ScimbaPytree):
    """``f = -Delta u`` of the P1 solution (closed form)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        xp, k = scimba.xp, KAPPA
        dx, dy = x[0] - self.mu[0], x[1] - self.mu[1]
        r2 = dx * dx + dy * dy
        g = xp.exp(-r2 / 2)
        s = xp.sin(k * x[0]) * xp.sin(k * x[1])
        t = dx * xp.cos(k * x[0]) * xp.sin(k * x[1]) + dy * xp.sin(k * x[0]) * xp.cos(
            k * x[1]
        )
        return g * ((2 - r2 + 2 * k * k) * s + 2 * k * t)


def build_p1(variables, mu):
    form = NLEllipticWeakForm(dim=2, A=identity2, f=P1Source(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def p1_space(n_nodes=33):
    """P1 Lagrange on ``n_nodes x n_nodes`` nodes of ``(-pi/2, pi/2)^2``."""
    h = np.pi / 2
    mesh = cartesian_mesh(
        n_cells=(n_nodes - 1, n_nodes - 1), quad_order=3, bounds=[(-h, h), (-h, h)]
    )
    return VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


def p1(n_nodes=33):
    """The P1 problem."""
    return ParametricProblem(
        build_p1,
        shared=p1_space(n_nodes),
        solver=NewtonSolver(max_iter=3, tol=1e-12),
        matrix_free=False,
    )


# -- P2 ---------------------------------------------------------------------
class P2Diffusion(ScimbaPytree):
    """The anisotropic tensor ``D(x; eps)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u=None):
        eps = self.mu[2]
        a, b = x[0], x[1]
        off = (eps - 1.0) * a * b
        return scimba.xp.stack(
            [
                scimba.xp.stack([eps * a * a + b * b, off]),
                scimba.xp.stack([off, a * a + eps * b * b]),
            ]
        )


class P2Source(ScimbaPytree):
    """The Gaussian source of width ``sigma``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d2 = (x[0] - self.mu[0]) ** 2 + (x[1] - self.mu[1]) ** 2
        return scimba.xp.exp(-d2 / (0.025 * self.mu[3] ** 2))


def build_p2(variables, mu):
    form = NLEllipticWeakForm(dim=2, A=P2Diffusion(mu), f=P2Source(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def p2_space(n_nodes=33):
    """P1 Lagrange on ``n_nodes x n_nodes`` nodes of the unit square."""
    mesh = cartesian_mesh(n_cells=(n_nodes - 1, n_nodes - 1), quad_order=3)
    return VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


def p2(n_nodes=33):
    """The P2 problem."""
    return ParametricProblem(
        build_p2,
        shared=p2_space(n_nodes),
        solver=NewtonSolver(max_iter=3, tol=1e-12),
        matrix_free=False,
    )


# -- P3 ---------------------------------------------------------------------
def p3_exact_np(x, y, mu):
    """The exact P3 solution."""
    xp = scimba.xp
    return 1.0 - xp.log(mu[0] * xp.sqrt(x * x + y * y)) / np.log(4.0)


class P3Outer(ScimbaPytree):
    """``g_E = 1 - ln(mu)/ln(4)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return (1.0 - scimba.xp.log(self.mu[0]) / np.log(4.0)) * scimba.xp.ones(1)


class P3Inner(ScimbaPytree):
    """``g_R = 2 + (4 - ln(mu))/ln(4)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return (2.0 + (4.0 - scimba.xp.log(self.mu[0])) / np.log(4.0)) * scimba.xp.ones(
            1
        )


def build_p3(variables, mu):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", NLEllipticWeakForm(dim=2, A=identity2))
    model.add_boundary_condition("outer", Dirichlet(P3Outer(mu)))
    model.add_boundary_condition("inner", Robin(1.0, P3Inner(mu)))
    return EllipticFEscheme(model, variables)


def p3_space(mesh_size=0.1):
    """P1 Lagrange on an unstructured quad annulus (straight-sided cells)."""
    from scimba_jax.linear_approximation.basis.dof_map import (
        UnstructuredLagrangeDofMap,
    )
    from scimba_jax.linear_approximation.meshes.gmsh_shapes import gmsh_quad_disk
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized

    gm = gmsh_quad_disk(radius=P3_OUTER, mesh_size=mesh_size, order=1, hole=P3_INNER)
    mesh = gm.unstructured_mesh(UnitSquareTensorized(dim=2, order=3))
    return lagrange_space(mesh, 1, dof_map=UnstructuredLagrangeDofMap)


def p3(mesh_size=0.1):
    """The P3 problem."""
    return ParametricProblem(
        build_p3,
        shared=p3_space(mesh_size),
        solver=NewtonSolver(max_iter=3, tol=1e-12),
        matrix_free=False,
    )


# -- parameters -------------------------------------------------------------
def uniform(name, seed, n):
    """``n`` uniform parameters of the box of ``name``, ``(n, p)``."""
    low, high = BOXES[name]
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(low, high, (n, len(low))))


def latin_hypercube(name, seed, n):
    """``n`` Latin-hypercube parameters of the box of ``name``, ``(n, p)``."""
    low, high = (np.asarray(v, dtype=float) for v in BOXES[name])
    rng = np.random.default_rng(seed)
    p = len(low)
    cut = (np.arange(n)[:, None] + rng.uniform(size=(n, p))) / n
    for j in range(p):
        cut[:, j] = cut[rng.permutation(n), j]
    return scimba.xp.asarray(low + cut * (high - low))


def rescale(name, mus):
    """``mu`` rescaled to ``[-1, 1]^p``."""
    low, high = (np.asarray(v, dtype=float) for v in BOXES[name])
    return 2.0 * (np.asarray(mus) - low) / (high - low) - 1.0


# -- a coordinate decoder linear in z (tests) -------------------------------
class ModalNetwork(ScimbaPytree):
    """``(z, x) -> sum_i z_i phi_i(x)``, ``phi_i`` tabulated at the DOFs.

    ``x`` is matched to its DOF (nearest coordinate), so at the DOFs the
    decoder is exactly ``Phi z``: the linear ROM seen as a coordinate decoder.
    """

    def __init__(self, modes, coordinates):
        self.modes = scimba.xp.asarray(modes)
        self.coordinates = np.asarray(coordinates, dtype=np.float64)
        self.r = int(self.modes.shape[1])

    def __call__(self, inputs):
        z, x = inputs[: self.r], inputs[self.r :]
        d2 = scimba.xp.sum((scimba.xp.asarray(self.coordinates) - x) ** 2, axis=1)
        return (self.modes[scimba.xp.argmin(d2)] @ z)[None]


def linear_reference(problem, modes, mu, projection, inner):
    """The linear reduced solve of a linear problem on ``lifting + Phi a``."""
    lift = problem.lifting(mu)
    r0 = problem.residual(mu, lift)
    k = scimba.jacfwd(lambda u: problem.residual(mu, u))(lift)
    a_mat = k @ modes
    if projection == "galerkin":
        a = -scimba.xp.linalg.solve(modes.T @ a_mat, modes.T @ r0)
    else:
        mass = inner.apply(scimba.xp.eye(lift.shape[0]))
        w = scimba.xp.linalg.solve(mass, a_mat)
        a = -scimba.xp.linalg.solve(w.T @ a_mat, w.T @ r0)
    return lift + modes @ a


class PerturbedModalNetwork(ScimbaPytree):
    """``Phi(x) z + eps * scale * m(z, x)``: smooth, nonlinear, near the POD map."""

    def __init__(self, modes, coordinates, mlp, eps=0.05, scale=1.0):
        self.modal = ModalNetwork(modes, coordinates)
        self.mlp = mlp
        self.eps = float(eps)
        self.scale = float(scale)

    def __call__(self, inputs):
        return self.modal(inputs) + self.eps * self.scale * self.mlp(inputs)


class ModalFeatures(ScimbaPytree):
    """``phi(z) = Phi z`` as a feature map with ``at`` (POD on the full-decode route)."""

    def __init__(self, modes):
        self.modes = scimba.xp.asarray(modes)

    def __call__(self, z):
        return self.modes @ z

    def jacobian(self, z):
        return self.modes

    def at(self, z, index):
        return self.modes[index] @ z


class LinearEncoder(ScimbaPytree):
    """``u -> Phi^T X u``."""

    def __init__(self, projection):
        self.projection = scimba.xp.asarray(projection)

    def __call__(self, u):
        return self.projection @ u


def pod_manifold(problem, basis, free):
    """The POD manifold as a ``FeatureManifold(modes=None)``: not resolved to the
    basis, so ``hyper_reduction="none"`` (exact Galerkin and LSPG) applies."""
    from scimba_jax.rom.manifold.base import FeatureManifold, FeatureMap

    class _Modal(ModalFeatures, FeatureMap):
        pass

    proj = basis.inner_product.apply(basis.modes).T
    return FeatureManifold(
        _Modal(basis.full_modes()), None, space=problem.shared,
        r=int(basis.n_reduced), encoder=LinearEncoder(proj), free=free,
    )
