r"""Training a closure of a nonlinear FE solve from data, through the solve.

    -Delta u + 3 u^3 = f   on (0, 1)^2,   u = 0 on the boundary,
    u = sin(pi x) sin(pi y) + 0.3 sin(3 pi x) sin(2 pi y).

The space is Q1 on 8 x 8 cells, closed by ``g`` on Q2 over the same mesh
(``ClosureOp``, hierarchical surplus: ``g`` holds what Q1 cannot):
``u = u_h + g``, the residual tested on Q1 (``ClosedScheme``). Here
``g = N_theta`` interpolated at the Q2 nodes (``FieldClosure``), ``N`` a small
MLP of ``x``. The closed solve sits inside a ``GalerkinEllipticApproximationSpace``
(as a learned basis does): the optimiser never sees the DOFs, and the
``Projector`` (ENG) fits ``u_h + g`` to 400 values of the exact solution.
On this nonlinear problem ``g`` also moves ``u_h``.

Measured (CPU), relative L2 error on a 41 x 41 grid:

=============================  =========
plain Q1 FE                     3.4e-02
plain Q2 FE (reference)         2.7e-03
closed, untrained               8.3e-02
closed, trained (1000 epochs)   5.2e-03
=============================  =========

25 ms per epoch, one compiled training program (0 compilation for a further
call with the same number of epochs). A non-local ``G(alpha)`` (an MLP on the
81 DOFs) trains the same way and reaches 5.3e-03, at 360 ms per epoch: on one
problem it can only learn one ``gamma``; its point is a family of problems.
Checked in ``tests/test_jax/linear_approximation/test_closed_scheme_training.py``.
"""

# %%
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.closed_scheme import (
    ClosedScheme,
    FieldClosure,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    GalerkinEllipticApproximationSpace,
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
from scimba_jax.physical_models.abstract_postprocessing_op import ClosureOp
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual

jax.config.update("jax_enable_x64", True)
xp = scimba.xp
PI = np.pi
N_CELLS, N_OBS, N_EPOCHS = 8, 400, 1000


def u_exact(x):
    """The manufactured solution."""
    a = xp.sin(PI * x[0]) * xp.sin(PI * x[1])
    b = xp.sin(3 * PI * x[0]) * xp.sin(2 * PI * x[1])
    return (a + 0.3 * b).reshape(1)


def f(x):
    """``-Delta u + 3 u^3`` of the manufactured solution."""
    a = xp.sin(PI * x[0]) * xp.sin(PI * x[1])
    b = xp.sin(3 * PI * x[0]) * xp.sin(2 * PI * x[1])
    return 2 * PI**2 * a + 0.3 * 13 * PI**2 * b + 3.0 * (a + 0.3 * b) ** 3


def model():
    """``-Delta u + 3 u^3 = f``, ``u = 0`` on the boundary."""
    form = NLEllipticWeakForm(
        dim=2, A=lambda x, u: xp.eye(2), c=lambda x, u: 3.0 * u[0] ** 2, f=f
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: xp.zeros(1)
    )


class DataFit(AbstractPhysicalModel):
    """No PDE residual: the values of ``u`` at observation points."""

    def __init__(self, domain, data):
        super().__init__(main_domain=domain)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x_dofsl", data=data
        )


# %% the closed scheme: Q1 carrying g on Q2, g = N(x) at the Q2 nodes
mesh = cartesian_mesh([N_CELLS, N_CELLS], quad_order=6)
closure_space = VariablesFE(basis=lagrange_basis(mesh, 2), nb_variables=1)
space = VariablesFE(
    basis=lagrange_basis(mesh, 1),
    nb_variables=1,
    post_processing=ClosureOp(closure_space),
)
key = scimba.random.key(0)
network = MLP(2, 1, hidden_sizes=[16, 16], key=key)
closed = ClosedScheme(
    EllipticFEscheme(model(), space), FieldClosure(network, closure_space)
)
approximation = GalerkinEllipticApproximationSpace(
    dims={"x": 2, "dofsl": 1},
    list_assemblers=[closed],
    model_type="x_dofsl",
    newton_kwargs={"tol": 1e-10, "max_iter": 20},
)

# %% data and projector
domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
x_obs = xp.asarray(np.random.default_rng(1).uniform(0.0, 1.0, (N_OBS, 2)))
data_model = DataFit(domain, (x_obs, scimba.vmap(u_exact)(x_obs)))
sampler = TensorizedSampler(
    [DomainSampler(domain)], bc=False, data_samplers=data_model.data_residuals
)
projector = Projector(data_model, approximation, sampler)

(u_fn,) = approximation.create_variables()
side = np.linspace(0.0, 1.0, 41)
grid = xp.asarray(np.stack(np.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2))
u_ref = scimba.vmap(u_exact)(grid)[:, 0]


def relative_error(trained):
    """Relative L2 error of ``u_h + g`` on the grid."""
    (dofs,) = trained.get_intermediate_values()
    u = scimba.vmap(u_fn, in_axes=(None, 0, None))(trained, grid, dofs)[:, 0]
    return float(xp.linalg.norm(u - u_ref) / xp.linalg.norm(u_ref)), u


def plain_fe(order):
    """The plain FE solution of degree ``order`` on the grid, and its error."""
    scheme = EllipticFEscheme(
        model(), VariablesFE(basis=lagrange_basis(mesh, order), nb_variables=1)
    )
    EllipticFEscheme.solve(scheme, tol=1e-10)
    u = scheme.variables.evaluate(grid)[:, 0]
    return u, float(xp.linalg.norm(u - u_ref) / xp.linalg.norm(u_ref))


u_fe, error_fe = plain_fe(1)  # the space the closure corrects
_, error_q2 = plain_fe(2)  # the reference: the closure's own space, solved
error_before, _ = relative_error(approximation)

start = time.perf_counter()
key, projector = projector.project(key, approximation, N_EPOCHS, n_dl_colloc=N_OBS)
elapsed = time.perf_counter() - start
error_after, u_after = relative_error(projector.space)
print(f"plain Q1 FE:       {error_fe:.2e}")
print(f"plain Q2 FE:       {error_q2:.2e}  (reference)")
print(f"closed, untrained: {error_before:.2e}")
print(
    f"closed, trained:   {error_after:.2e}  ({elapsed / N_EPOCHS * 1e3:.0f} ms/epoch)"
)

# %% errors
figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, values, title in zip(
    axes, (u_fe - u_ref, u_after - u_ref), ("Q1 FE - u", "u_h + g (trained) - u")
):
    drawing = ax.contourf(
        side, side, np.asarray(values).reshape(41, 41).T, levels=48, cmap="RdBu_r"
    )
    figure.colorbar(drawing, ax=ax, fraction=0.046)
    ax.set_title(title)
    ax.set_aspect("equal")
figure.tight_layout()
plt.show()
