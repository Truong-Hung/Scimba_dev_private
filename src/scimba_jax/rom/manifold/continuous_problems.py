"""Three parametric elliptic benchmarks for the continuous decoder (P1 FEM).

- :func:`poisson_problem` (P1): ``-Lap u = f`` on ``(-pi/2, pi/2)^2``, ``u = 0``
  on the boundary, ``mu = (mu1, mu2) in [-0.5, 0.5]^2``; manufactured
  ``u = exp(-r2/2) sin(k x) sin(k y)``, ``r2 = (x-mu1)^2 + (y-mu2)^2``, ``k = 2``.
- :func:`anisotropic_problem` (P2): ``-div(D grad u) = f`` on ``(0, 1)^2``,
  ``u = 0``, ``mu = (mu1, mu2, eps, sigma)``, ``D = [[eps x^2 + y^2, (eps-1) x y],
  [(eps-1) x y, x^2 + eps y^2]]``, ``f = exp(-((x-mu1)^2 + (y-mu2)^2) /
  (0.025 sigma^2))``. No closed form.
- :func:`annulus_problem` (P3): ``-Lap u = 0`` on ``0.25 < |x| < 1``, Dirichlet
  ``u = 1 - ln(mu)/ln 4`` on the outer circle, Robin ``du/dn + u = 2 + (4 -
  ln mu)/ln 4`` on the inner one (``n`` outward of the domain), ``mu in [2.4,
  2.6]``; exact ``u = 1 - ln(mu |x|)/ln 4``. Quadrilaterals of an
  ``UnstructuredMesh`` wrapped in angle (the polygon approximates the circles).

Module-level builds: stable identities (statics of every program). ``mu`` is
a leaf of the data objects.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Robin
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "ANISOTROPIC_BOX",
    "ANISOTROPIC_TESTS",
    "ANNULUS_BOX",
    "KAPPA",
    "POISSON_BOX",
    "anisotropic_diffusion",
    "anisotropic_problem",
    "annulus_exact",
    "annulus_problem",
    "latin_hypercube",
    "poisson_exact",
    "poisson_problem",
    "poisson_source",
]

KAPPA = 2.0
LN4 = float(np.log(4.0))
POISSON_BOX = ([-0.5, -0.5], [0.5, 0.5])
ANISOTROPIC_BOX = ([0.4, 0.4, 0.01, 0.1], [0.6, 0.6, 1.0, 0.8])
ANISOTROPIC_TESTS = np.array(
    [[0.51, 0.54, 0.52, 0.55], [0.48, 0.53, 0.41, 0.89], [0.46, 0.52, 0.05, 0.12]]
)
ANNULUS_BOX = ([2.4], [2.6])
R_IN, R_OUT = 0.25, 1.0


def latin_hypercube(n: int, box: tuple, seed: int) -> np.ndarray:
    """``n`` Latin hypercube points in a box (host, seeded).

    Args:
        n: Number of points.
        box: ``(low, high)`` sequences of length ``p``.
        seed: Seed of the numpy generator.

    Returns:
        ``(n, p)`` numpy array.
    """
    low, high = np.asarray(box[0], float), np.asarray(box[1], float)
    rng = np.random.default_rng(seed)
    p = low.shape[0]
    strata = np.stack([rng.permutation(n) for _ in range(p)], axis=1)
    unit = (strata + rng.uniform(size=(n, p))) / n
    return low + unit * (high - low)


def _zero_vec(x: Any) -> Any:
    return scimba.xp.zeros_like(x[..., :1])


def _zero(x: Any) -> Any:
    return scimba.xp.zeros(())


def _identity(x: Any) -> Any:
    return scimba.xp.eye(2)


# -- P1 ----------------------------------------------------------------------
def poisson_exact(x: Any, mu: Any) -> Any:
    """The manufactured solution of P1.

    Args:
        x: ``(..., 2)``.
        mu: ``(2,)``.

    Returns:
        ``(...)``.
    """
    a, b = x[..., 0] - mu[0], x[..., 1] - mu[1]
    return (
        scimba.xp.exp(-(a * a + b * b) / 2)
        * scimba.xp.sin(KAPPA * x[..., 0])
        * scimba.xp.sin(KAPPA * x[..., 1])
    )


def poisson_source(x: Any, mu: Any) -> Any:
    """``f = -Lap u`` of P1 in closed form.

    Args:
        x: ``(..., 2)``.
        mu: ``(2,)``.

    Returns:
        ``(...)``.
    """
    xp = scimba.xp
    a, b = x[..., 0] - mu[0], x[..., 1] - mu[1]
    r2 = a * a + b * b
    sx, sy = xp.sin(KAPPA * x[..., 0]), xp.sin(KAPPA * x[..., 1])
    cx, cy = xp.cos(KAPPA * x[..., 0]), xp.cos(KAPPA * x[..., 1])
    return xp.exp(-r2 / 2) * (
        (2 - r2 + 2 * KAPPA**2) * sx * sy + 2 * KAPPA * (a * cx * sy + b * sx * cy)
    )


class PoissonSource(ScimbaPytree):
    """P1's ``f(x; mu)``, ``(1,)``."""

    def __init__(self, mu: Any) -> None:
        self.mu = mu

    def __call__(self, x: Any) -> Any:
        return poisson_source(x, self.mu)[..., None]


def build_poisson(space: Any, mu: Any) -> Any:
    """The P1 scheme of one parameter.

    Args:
        space: The FE space.
        mu: ``(2,)``.

    Returns:
        An ``EllipticFEscheme``.
    """
    form = EllipticWeakForm(dim=2, A=_identity, c=_zero_vec, f=PoissonSource(mu))
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero_vec)
    return EllipticFEscheme(model, space)


def _square_space(n_nodes: int, bounds: list) -> Any:
    mesh = cartesian_mesh(
        n_cells=(n_nodes - 1, n_nodes - 1), quad_order=3, bounds=bounds
    )
    return VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


def poisson_problem(n_nodes: int = 33) -> ParametricProblem:
    """P1 on ``n_nodes x n_nodes`` nodes (Q1 on a Cartesian mesh).

    Args:
        n_nodes: Nodes per side.

    Returns:
        The problem.
    """
    space = _square_space(n_nodes, [(-np.pi / 2, np.pi / 2)] * 2)
    return ParametricProblem(build_poisson, shared=space, solver=LinearSolve())


# -- P2 ----------------------------------------------------------------------
def anisotropic_diffusion(x: Any, mu: Any) -> Any:
    """``D(x; mu)`` of P2, ``(2, 2)``.

    Args:
        x: ``(2,)``.
        mu: ``(4,)``.

    Returns:
        ``(2, 2)``.
    """
    eps = mu[2]
    x0, x1 = x[..., 0], x[..., 1]
    off = (eps - 1.0) * x0 * x1
    return scimba.xp.stack(
        [
            scimba.xp.stack([eps * x0 * x0 + x1 * x1, off], -1),
            scimba.xp.stack([off, x0 * x0 + eps * x1 * x1], -1),
        ],
        -2,
    )


class AnisotropicDiffusion(ScimbaPytree):
    """P2's ``D(x; mu)``."""

    def __init__(self, mu: Any) -> None:
        self.mu = mu

    def __call__(self, x: Any) -> Any:
        return anisotropic_diffusion(x, self.mu)


class GaussianSource(ScimbaPytree):
    """P2's ``f(x; mu)``, ``(1,)``."""

    def __init__(self, mu: Any) -> None:
        self.mu = mu

    def __call__(self, x: Any) -> Any:
        a, b = x[..., 0] - self.mu[0], x[..., 1] - self.mu[1]
        width = 0.025 * self.mu[3] ** 2
        return scimba.xp.exp(-(a * a + b * b) / width)[..., None]


def build_anisotropic(space: Any, mu: Any) -> Any:
    """The P2 scheme of one parameter.

    Args:
        space: The FE space.
        mu: ``(4,)``.

    Returns:
        An ``EllipticFEscheme``.
    """
    form = EllipticWeakForm(
        dim=2, A=AnisotropicDiffusion(mu), c=_zero_vec, f=GaussianSource(mu)
    )
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero_vec)
    return EllipticFEscheme(model, space)


def anisotropic_problem(n_nodes: int = 33) -> ParametricProblem:
    """P2 on ``n_nodes x n_nodes`` nodes.

    Args:
        n_nodes: Nodes per side.

    Returns:
        The problem.
    """
    space = _square_space(n_nodes, [(0.0, 1.0)] * 2)
    return ParametricProblem(build_anisotropic, shared=space, solver=LinearSolve())


# -- P3 ----------------------------------------------------------------------
def annulus_exact(x: Any, mu: Any) -> Any:
    """``1 - ln(mu |x|) / ln 4``.

    Args:
        x: ``(..., 2)``.
        mu: ``(1,)``.

    Returns:
        ``(...)``.
    """
    radius = scimba.xp.sqrt(x[..., 0] ** 2 + x[..., 1] ** 2)
    return 1.0 - scimba.xp.log(mu[0] * radius) / LN4


class OuterData(ScimbaPytree):
    """``g_E = 1 - ln(mu)/ln 4``."""

    def __init__(self, mu: Any) -> None:
        self.mu = mu

    def __call__(self, x: Any) -> Any:
        return (1.0 - scimba.xp.log(self.mu[0]) / LN4) + 0.0 * x[..., :1]


class InnerData(ScimbaPytree):
    """``g_R = 2 + (4 - ln mu)/ln 4``."""

    def __init__(self, mu: Any) -> None:
        self.mu = mu

    def __call__(self, x: Any) -> Any:
        return (2.0 + (4.0 - scimba.xp.log(self.mu[0])) / LN4) + 0.0 * x[..., :1]


def build_annulus(space: Any, mu: Any) -> Any:
    """The P3 scheme of one parameter.

    Args:
        space: The FE space (boundary groups ``inner`` and ``outer``).
        mu: ``(1,)``.

    Returns:
        An ``EllipticFEscheme``.
    """
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_zero))
    model.add_boundary_condition("outer", Dirichlet(OuterData(mu)))
    model.add_boundary_condition("inner", Robin(1.0, InnerData(mu)))
    return EllipticFEscheme(model, space)


def annulus_space(n_radial: int, n_angular: int) -> Any:
    """Q1 quadrilaterals of the annulus, wrapped in angle (host).

    Args:
        n_radial: Cells across the ring.
        n_angular: Cells around it.

    Returns:
        A Lagrange space on an ``UnstructuredMesh`` with the boundary groups
        ``inner`` and ``outer``.
    """
    radius = np.linspace(R_IN, R_OUT, n_radial + 1)
    angle = 2 * np.pi * np.arange(n_angular) / n_angular
    nodes = np.array([[r * np.cos(t), r * np.sin(t)] for r in radius for t in angle])

    def index(i: int, j: int) -> int:
        return i * n_angular + (j % n_angular)

    cells = np.array(
        [
            [index(i, j), index(i, j + 1), index(i + 1, j), index(i + 1, j + 1)]
            for i in range(n_radial)
            for j in range(n_angular)
        ]
    )
    mesh = UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=UnitSquareTensorized(dim=2, order=3), order=1
    )
    middle = 0.5 * (R_IN + R_OUT)
    mesh.label_boundary("inner", lambda x: np.linalg.norm(x, axis=-1) < middle)
    mesh.label_boundary("outer", lambda x: np.linalg.norm(x, axis=-1) > middle)
    return lagrange_space(mesh, 1, dof_map=UnstructuredLagrangeDofMap)


def annulus_problem(n_radial: int = 8, n_angular: int = 32) -> ParametricProblem:
    """P3 on ``n_radial x n_angular`` quadrilaterals.

    Args:
        n_radial: Cells across the ring.
        n_angular: Cells around it.

    Returns:
        The problem.
    """
    space = annulus_space(n_radial, n_angular)
    return ParametricProblem(build_annulus, shared=space, solver=LinearSolve())
