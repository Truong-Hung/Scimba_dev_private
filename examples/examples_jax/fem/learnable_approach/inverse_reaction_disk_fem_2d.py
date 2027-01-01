"""Recovering a reaction field on the unit disk through a differentiable FEM solve.

    -Delta u + c(x) u = f(x)   on the unit disk,   u = g on the circle

``u`` is observed at scattered points and ``c`` is unknown. The exact data are

    u = 2 - r^2,    c = 10 r (1 - r),    f = 4 + c u.

``c`` is a small MLP of ``(x, y)`` behind a softplus (so that ``c >= 0`` and the
problem stays coercive). It is a pytree child of the finite element scheme (Q2
Lagrange on a curved O-grid mesh), so the gradient of the data misfit goes
through the implicit differentiation of the linear solve. The fit is done by the
``Projector`` with the natural gradient optimiser (ENG).

``u`` never vanishes on the disk (it runs from 1 to 2): the data determine
``c = (f + Delta u) / u`` pointwise, which is why this manufactured solution is
used rather than ``1 - r^2``.

The figure shows the exact field, the reconstructed one and their difference.
The same problem is run on four discretisations (DG / FEM, unstructured /
multipatch) by the benchopt family ``benchmarks/benchmarks_jax/inverse_reaction``.

Usage: ``python inverse_reaction_disk_fem_2d.py [--no-plot]``.
"""

import sys
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearSolve
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    DGEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_inverse_linear_problem import (  # noqa: E501
    LaplacianReactionWeakFormLearnableCoeff,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)

DIM, ORDER, QUAD_ORDER = 2, 2, 4
MESH_N = 4  # refinement of the O-grid
N_OBS, OBS_RADIUS = 200, 0.97  # observations, kept off the discrete circle
N_EPOCHS = 100
C_AMPLITUDE = 10.0
DAMPING = 1e-6  # regularisation of the ENG Gram matrix
SEED = 0


def radius(x):
    """``|x|``, with a finite derivative at the origin."""
    return scimba.xp.sqrt(scimba.xp.maximum(x[0] ** 2 + x[1] ** 2, 1e-30))


def u_exact(x):
    """``2 - r^2``: radial, quadratic and never zero on the disk."""
    return scimba.xp.array([2.0 - (x[0] ** 2 + x[1] ** 2)])


def c_exact(x):
    """``10 r (1 - r)``: zero at the centre and on the circle."""
    return C_AMPLITUDE * radius(x) * (1.0 - radius(x))


def f_source(x):
    """``-Delta u + c u`` with ``-Delta(2 - r^2) = 4``."""
    return 4.0 + c_exact(x) * (2.0 - (x[0] ** 2 + x[1] ** 2))


def positive(*args):
    """Softplus: the learned coefficient stays positive."""
    return scimba.nn.softplus(args[0])


# Observations of u (noise free).
generator = np.random.default_rng(1)
r = OBS_RADIUS * np.sqrt(generator.uniform(size=N_OBS))
angle = generator.uniform(0.0, 2.0 * np.pi, size=N_OBS)
points = scimba.xp.asarray(np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1))
observations = scimba.vmap(u_exact)(points)

# The learnable coefficient and the finite element scheme that carries it.
key = scimba.random.key(SEED)
network = MLP(in_size=DIM, out_size=1, hidden_sizes=[16, 16], key=key)
coefficient = ApproximationSpace(
    {"x": DIM}, [(network, "scalar", None)], post_processing=positive
)

macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=MESH_N, order=2)
mesh = UnstructuredMesh.from_macro_mesh(
    macro, UnitSquareTensorized(dim=DIM, order=QUAD_ORDER)
)
weak_model = AbstractPhysicalWeakModel(dim=DIM)
weak_model.add_weak_form(
    "main",
    LaplacianReactionWeakFormLearnableCoeff(dim=DIM, c=coefficient, f=f_source),
)
weak_model.add_boundary_condition("boundary", Dirichlet(u_exact))
scheme = EllipticFEscheme(
    weak_model, lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap)
)
space = DGEllipticApproximationSpace(
    dims={"x": DIM, "dofsl": 1},
    list_assemblers=[scheme],
    model_type="x_dofsl",
    newton_kwargs={"solver": LinearSolve(tol=1e-7)},
)


# The loss is the data misfit only: the physics is inside the differentiable solve.
class DataFittingModel(AbstractPhysicalModel):
    """Data residual on the observations of ``u``."""

    def __init__(self, domain, data):
        super().__init__(main_domain=domain)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x_dofsl", data=data
        )


domain = Disk2D(center=(0.0, 0.0), radius=1.0, is_main_domain=True)
model = DataFittingModel(domain, data=(points, observations))
sampler = TensorizedSampler(
    [DomainSampler(domain)], bc=False, data_samplers=model.data_residuals
)

start = time.perf_counter()
projector = Projector(
    model, space, sampler, optimizer="ENG", matrix_regularization=DAMPING
)
key, projector = projector.project(
    key, space, N_EPOCHS, n_dl_colloc=len(points), verbose=False
)
elapsed = time.perf_counter() - start


def coefficient_of(sp, x):
    """``c_theta`` as the assembly reads it (softplus included)."""
    c_weak = sp.assemblers[0].pde.weak_forms["main"].c
    (c_fn,) = c_weak.create_variables()
    return c_fn(c_weak, x)[0]


learned = scimba.vmap(lambda x: coefficient_of(projector.space, x))(points)
truth = scimba.vmap(c_exact)(points)
error = float(scimba.xp.linalg.norm(learned - truth) / scimba.xp.linalg.norm(truth))
best_constant = float(
    scimba.xp.linalg.norm(truth.mean() - truth) / scimba.xp.linalg.norm(truth)
)
print(
    f"FEM Q{ORDER} disk, {int(scimba.xp.size(scheme.variables.dofsl))} DOFs, {N_OBS} observations: relative error "
    f"on c {error:.2e} (best constant {best_constant:.2e}), "
    f"{N_EPOCHS} ENG epochs in {elapsed:.1f} s"
)

if "--no-plot" not in sys.argv:
    n = 120
    axis = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(axis, axis)
    grid = scimba.xp.asarray(np.stack([xx.ravel(), yy.ravel()], axis=1))
    inside = (xx**2 + yy**2 < 0.97**2).ravel()
    c_true = np.asarray(scimba.vmap(c_exact)(grid)).copy()
    c_learned = np.asarray(
        scimba.vmap(lambda x: coefficient_of(projector.space, x))(grid)
    ).copy()
    c_true[~inside] = np.nan
    c_learned[~inside] = np.nan
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    vmax = np.nanmax(c_true)
    for a, field, title in (
        (ax[0], c_true, "True $c$"),
        (ax[1], c_learned, "Reconstructed $c_\\theta$"),
    ):
        image = a.pcolormesh(
            xx, yy, field.reshape(n, n), vmin=0.0, vmax=vmax, cmap="viridis"
        )
        a.set_title(title)
        fig.colorbar(image, ax=a)
    diff = (c_learned - c_true).reshape(n, n)
    lim = np.nanmax(np.abs(diff))
    image = ax[2].pcolormesh(xx, yy, diff, vmin=-lim, vmax=lim, cmap="RdBu_r")
    ax[2].set_title("Error $c_\\theta - c$")
    fig.colorbar(image, ax=ax[2])
    for a in ax:
        a.set_aspect("equal")
        a.plot(points[:, 0], points[:, 1], "k.", ms=1.5, alpha=0.4)
    plt.tight_layout()
    plt.show()
