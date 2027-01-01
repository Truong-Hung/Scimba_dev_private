r"""Physics-informed U-Net on the 2D Laplacian: data + Deep Ritz.

Same family of manufactured solutions as
``discrete_no/unet_source_to_solution.py``, but the operator is now a
**PhysicNO**:

===============  ==========================================================
encoder          evaluates the PDE's callables on the grid (here the
                 source; the BOUNDARY data are left out, their right-hand
                 side receiving the normal on top of the point)
propagator       a U-Net: grid -> grid, these are the DOFs
decoder          the Q1 expansion on the grid
===============  ==========================================================

The decoder makes the solution evaluable EVERYWHERE, hence differentiable,
hence able to carry a residual, which the purely discrete version could not.

**The loss is mixed**: a DATA term (the solution observed at sensor points) and
a physical **Deep Ritz** term,

.. math::  E(u) = \int_\Omega \Big(\tfrac12 |\nabla u|^2 - f u\Big).

⚠ Two precautions, which go together:

- Q1 is C0, so its SECOND derivatives vanish inside the cells: a strong
  residual ``-Delta u = f`` would be identically zero and the loss would see
  nothing. Deep Ritz only needs FIRST derivatives, which is what makes it
  compatible with this basis.
- the energy must be INTEGRATED, not squared: its minimum is negative, and a
  MSE would minimise ``|E|``, hence push towards ``E = 0``. Hence
  :class:`ScimbaMean`, which averages the integrand keeping its sign.
"""

import functools

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.physic_no.grid_based.physic_informed_unet import (
    PhysicInformedUnet,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import ScimbaMean, ScimbaMSE
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.utils.functional_fields import (
    ParametricField,
    make_functional_field_class,
)

jax.config.update("jax_enable_x64", True)

N_GRID = 32  # points per direction of the DOF grid
N_MODES = 3  # Fourier modes of the solution family
N_TRAIN, N_TEST = 64, 16
N_SENSORS = 200  # points where the solution is observed
N_EPOCHS_ADAM, N_EPOCHS_BROYDEN, BATCH_SIZE = 1000, 200, 16
N_COLLOC, N_BC_COLLOC = 600, 100
WEIGHT_DATA, WEIGHT_RITZ, WEIGHT_BC = 1.0, 1.0e-2, 1.0

domain = HypercubeND([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
grid_data = GridData(2, HypercubeND([(0.0, 1.0), (0.0, 1.0)]), (N_GRID, N_GRID))
boundary_class = make_functional_field_class("laplacian_boundary")


class DeepRitzResidual(InteriorResidual):
    r"""The Deep Ritz integrand, :math:`\tfrac12|\nabla u|^2 - f u`.

    The source appears INSIDE the integrand, not as a right-hand side: this is
    why the associated loss ignores the right-hand side.

    Args:
        domain: the domain,
        f_rhs: the source,
        model_type: the variables; default ``"x"``.
    """

    def __init__(self, domain, f_rhs=None, model_type="x"):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *variables):
        """Build the integrand.

        Args:
            *variables: the variables of the approximation space.

        Returns:
            the integrand, as a parametric function.
        """
        u = variables[0]
        gradient = u.gradient("x")

        def source_of_x(*args):
            # The parametric function receives more than the point: for a NO
            # space, the intermediate values (the propagator's output) follow
            # the features. The source only depends on x, hence this
            # adaptation, local to the residual, which alone knows its own
            # argument convention.
            return self.f_rhs(args[0])

        return gradient.dot(gradient) * 0.5 - u * source_of_x


class LaplacianRitzWithData(AbstractPhysicalModel):
    """2D Laplacian: Deep Ritz energy, Dirichlet boundary, and observations.

    Args:
        main_domain: the domain,
        f_rhs: the source,
        f_bc_rhs: the boundary value,
        data: the pair (sensor points, observed values),
        model_type: the variables; default ``"x"``.
    """

    def __init__(self, main_domain, f_rhs=None, f_bc_rhs=None, data=(), model_type="x"):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            self.main_domain.get_label(): DeepRitzResidual(
                domain=main_domain, f_rhs=f_rhs, model_type=model_type
            )
        }
        for boundary in self.boundaries:
            self.physical_residuals[boundary] = DirichletResidual(
                domain=self.boundaries[boundary],
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )
        self.add_data_residual(
            "data",
            CollocDataResidual(
                size=1, model_type=model_type, data=data, batchable_args=False
            ),
        )


# ── The solution family, and the sources DEDUCED from it ─────────────────────

modes = scimba.xp.arange(1, N_MODES + 1)
eigenvalues = scimba.xp.pi**2 * (modes[:, None] ** 2 + modes[None, :] ** 2)


def basis(x):
    """The products of sines the family is a series of, ``(k, l)``."""
    return (
        scimba.xp.sin(scimba.xp.pi * modes * x[0])[:, None]
        * scimba.xp.sin(scimba.xp.pi * modes * x[1])[None, :]
    )


def family_solution(coefficients, x):
    """The member of the family with these series coefficients."""
    return scimba.xp.sum(coefficients * basis(x))[None]


def family_source(coefficients, x):
    """Its source, exact: the Laplacian of a sine series scales each term."""
    return scimba.xp.sum(coefficients * eigenvalues * basis(x))[None]


def zero_boundary(x, normal):
    """The boundary condition, zero.

    Boundary right-hand sides receive the NORMAL on top of the point, hence the
    two-argument signature.

    Args:
        x: the boundary point,
        normal: the outward normal.

    Returns:
        zero.
    """
    del x, normal
    return scimba.xp.zeros(1)


def make_batch(key, n_models, sensors):
    """Draw a family of PDEs and the matching observations.

    Args:
        key: the generator state,
        n_models: how many models,
        sensors: the observation points.

    Returns:
        (new key, list of models, exact values at the sensors, list of exact
        solutions as callables).
    """
    key, subkey = scimba.random.split(key)
    coefficients = scimba.random.normal(subkey, (n_models, N_MODES, N_MODES))
    coefficients = coefficients / (modes[None, :, None] * modes[None, None, :])

    models, exact, solutions = [], [], []
    for index in range(n_models):
        # ONE function for the family, the coefficients as data
        # (`ParametricField`): the batch evaluates its sources at once, where a
        # registry of functions is evaluated branch by branch under vmap.
        solution = functools.partial(family_solution, coefficients[index])
        values = scimba.vmap(solution)(sensors)
        exact.append(values)
        solutions.append(solution)
        models.append(
            LaplacianRitzWithData(
                main_domain=domain,
                f_rhs=ParametricField(family_source, coefficients[index]),
                f_bc_rhs=boundary_class(zero_boundary),
                data=(sensors, values),
            )
        )
    return key, models, scimba.xp.stack(exact), solutions


key = scimba.random.key(0)
key, key_sensors = scimba.random.split(key)
sensors = scimba.random.uniform(key_sensors, (N_SENSORS, 2))


key, train_models, train_exact, _ = make_batch(key, N_TRAIN, sensors)
key, test_models, test_exact, test_solutions = make_batch(key, N_TEST, sensors)

# ── The operator, the space, the projector ───────────────────────────────────

n_fields = PhysicInformedUnet.count_encoded_fields(train_models[0], grid_data)
key, key_net = scimba.random.split(key)
operator = PhysicInformedUnet(
    grid_data,
    n_fields,
    1,
    key_net,
    levels=2,
    base_channels=8,
    use_coordinates=True,
)
space = PhysicNOApproximationSpace(
    dims={"x": 2}, list_models=[operator], model_type="x"
)

sampler = TensorizedSampler([DomainSampler(domain)], model_type="x", bc=True)

interior_label = domain.get_label()
losses = {
    interior_label: (ScimbaMean(WEIGHT_RITZ),),
    **{boundary: (ScimbaMSE(WEIGHT_BC),) for boundary in train_models[0].boundaries},
    "data": (ScimbaMSE(WEIGHT_DATA),),
}
projector = ContinuousBatchedProjector(
    train_models, space, sampler, optimizer="Adam", learning_rate=1.0e-3, losses=losses
)

print("=" * 74)
print("PHYSICS-INFORMED U-Net  --  2D Laplacian, data + Deep Ritz")
print("=" * 74)
print(f"  DOF grid         : {N_GRID}x{N_GRID}   ({N_GRID * N_GRID} Q1 dofs)")
print(f"  encoded channels : {n_fields}  (the interior right-hand sides)")
print(f"  trained params   : {operator.ndof()}")
print(f"  PDEs             : {N_TRAIN} for training, {N_TEST} for testing")
print(f"  training         : {N_EPOCHS_ADAM} Adam then {N_EPOCHS_BROYDEN} SS-Broyden")

key, projector = projector.project(
    key, space, N_EPOCHS_ADAM, BATCH_SIZE, N_COLLOC, N_BC_COLLOC
)

# ── Error on the TEST set ────────────────────────────────────────────────────


def relative_errors(trained, models, exact, points):
    """Relative L2 error at the sensors, model by model.

    The PDEs are STACKED then evaluated at once, as in the DeepONet example: a
    Python loop would dispatch one call per model.

    Args:
        trained: the trained projector,
        models: the list of PDEs,
        exact: the exact values at the sensors,
        points: the observation points.

    Returns:
        the array of relative errors.
    """
    batched = AbstractPhysicalModel.create_batch(models)
    predicted = scimba.vmap(trained.evaluate, in_axes=(0, None))(batched, points)
    numerator = scimba.xp.linalg.norm(predicted - exact, axis=(1, 2))
    denominator = scimba.xp.linalg.norm(exact, axis=(1, 2))
    return numerator / denominator


def report(trained, label):
    """Print the training and test errors.

    Args:
        trained: the trained projector,
        label: the name of the stage.

    Returns:
        the mean test error.
    """
    on_train = relative_errors(trained, train_models, train_exact, sensors)
    on_test = relative_errors(trained, test_models, test_exact, sensors)
    print(
        f"  {label:<12s} training {float(on_train.mean()):.3e}"
        f"    test {float(on_test.mean()):.3e}"
    )
    return float(on_test.mean())


print()
error_adam = report(projector, "Adam")

# ── Second stage: SS-Broyden RESUMES from the space trained by Adam ───────────
# A quasi-Newton method starts where Adam stopped; building it on a fresh
# space would throw the first training away.
trained_space = projector.space
projector_broyden = ContinuousBatchedProjector(
    train_models, trained_space, sampler, optimizer="SS-Broyden", losses=losses
)
key, projector_broyden = projector_broyden.project(
    key, trained_space, N_EPOCHS_BROYDEN, BATCH_SIZE, N_COLLOC, N_BC_COLLOC
)
error_broyden = report(projector_broyden, "SS-Broyden")
print(f"\n  gain of the second stage : {error_adam / error_broyden:.2f}x")

projector = projector_broyden  # the plots show the final result
test_errors = relative_errors(projector, test_models, test_exact, sensors)

# ── Plots: exact, predicted, error, on three test PDEs ───────────────────────

n_plot = 64
axis_values = scimba.xp.linspace(0.0, 1.0, n_plot)
mesh_x, mesh_y = scimba.xp.meshgrid(axis_values, axis_values, indexing="ij")
plot_points = scimba.xp.stack([mesh_x.reshape(-1), mesh_y.reshape(-1)], axis=-1)
X, Y = np.array(mesh_x), np.array(mesh_y)

figure, axes = plt.subplots(3, 3, figsize=(14, 11))
for column in range(3):
    exact = np.array(scimba.vmap(test_solutions[column])(plot_points)[:, 0]).reshape(
        n_plot, n_plot
    )
    predicted = np.array(
        projector.evaluate(test_models[column], plot_points)[:, 0]
    ).reshape(n_plot, n_plot)
    error = np.abs(predicted - exact)
    relative = np.linalg.norm(error) / np.linalg.norm(exact)

    # Scale shared by BOTH fields: bounded by the exact one alone, an overshoot
    # of the prediction would fall outside the levels.
    shared = np.linspace(
        min(exact.min(), predicted.min()), max(exact.max(), predicted.max()), 21
    )
    for row, (field, title, cmap) in enumerate(
        (
            (exact, "exact u", "viridis"),
            (predicted, "predicted u", "viridis"),
            (error, f"|error|  (rel. {relative:.1e})", "magma"),
        )
    ):
        axis = axes[row, column]
        image = axis.contourf(
            X, Y, field, levels=shared if row < 2 else 20, cmap=cmap, extend="both"
        )
        figure.colorbar(image, ax=axis, fraction=0.046)
        axis.set_title(f"{title}  (test PDE {column})", fontsize=10)
        axis.set_aspect("equal")

figure.suptitle(
    f"U-Net + Q1, data + Deep Ritz, test relative error {float(test_errors.mean()):.2e}"
)
plt.tight_layout()
plt.show()
