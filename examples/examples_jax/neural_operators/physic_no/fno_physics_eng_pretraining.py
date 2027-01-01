r"""Physics pre-training of a full FNO: Adam against ENG, with rows subsampled in space.

Problem: ``-Delta u = f`` on the unit square, ``u = 0`` on the boundary, for a
family of inputs ``f``. The solutions are NOT finite sine sums,

    u_c(x, y) = x (1 - x) y (1 - y) (c_0 + c_1 x + c_2 y + c_3 x y + c_4 x^2 + c_5 y^2),

``c ~ N(0, 1)``, and ``f = -Delta u_c`` is computed by autodiff. The decoder of the
``PhysicInformedFNO`` is a sine series with ``N_MODES`` modes per direction, so
the residual cannot reach zero: the error plateau measures the method, not an
exact fit.

The operator (32x32 grid, a few thousand weights) is trained from scratch on the
physics loss only (strong residual at ``N_COLLOC`` random points per step, drawn
afresh each step and shared by the inputs of the step), for the same wall-clock
budget per run. Rows compared:

* Adam on ``ADAM_MODELS`` inputs per step;
* ENG (``ContinuousBatchedProjector(optimizer="ENG")``) with ``S`` inputs per step and
  either all the step's points or ``points_per_model`` of them per input,
  drawn independently per input. The Gram and the gradient use the same rows,
  weighted so that their sum estimates the loss without bias; the line search
  evaluates the loss on all the points of the step.

Printed for each row: seconds per step, number of rows of the Gauss-Newton
system, the size of its Jacobian and of the kernel (points side), and the mean
relative L2 error on ``N_TEST`` held-out inputs at a few fractions of the budget,
and the best error any operator with this decoder can reach (``decoder_floor``).

Run:  python fno_physics_eng_pretraining.py [budget_seconds] [row_name]
(default 60 s per row, every row; about 6 minutes on a laptop CPU). The numbers
of ``optimizers/doc_math/05_physics_neural_operators.html`` were taken with 120 s
per row, one row per process (for the peak memory).
"""

# %%
import functools
import resource
import sys
import timeit

import jax

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.physic_no.grid_based.field_encoding import (
    interior_rhs_callables,
)
from scimba_jax.neural_operator.physic_no.grid_based.physic_informed_fno import (
    PhysicInformedFNO,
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
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import Evaluator
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.utils.functional_fields import ParametricField
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

jax.config.update("jax_enable_x64", True)

N_GRID, N_MODES, CHANNELS, N_LAYERS = 32, 6, 6, 3
N_TRAIN, N_TEST, N_COLLOC, ADAM_MODELS = 128, 8, 1024, 32
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
ONLY = sys.argv[2] if len(sys.argv) > 2 else None
# (name, optimizer, inputs per step, options)
ROWS = [
    ("Adam", "Adam", ADAM_MODELS, {"learning_rate": 3e-3}),
    ("ENG S=4 all points", "ENG", 4, {}),
    ("ENG S=4 256 pts", "ENG", 4, {"points_per_model": 256}),
    ("ENG S=4 100 pts", "ENG", 4, {"points_per_model": 100}),
    ("ENG S=16 64 pts", "ENG", 16, {"points_per_model": 64}),
]
ENG_OPTIONS = {"matrix_regularization": 1e-3}

domain = HypercubeND([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
grid_data = GridData(2, HypercubeND([(0.0, 1.0), (0.0, 1.0)]), (N_GRID, N_GRID))
sensors = grid_data.grid.reshape(-1, 2)
side = scimba.xp.linspace(0.0, 1.0, 41)
EVAL = scimba.xp.stack(scimba.xp.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2)


# %% The PDE family, the model and the operator


def solution(c, x):
    """``x(1-x) y(1-y)`` times a quadratic polynomial in ``(x, y)``."""
    bubble = x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1])
    poly = c[0] + c[1] * x[0] + c[2] * x[1] + c[3] * x[0] * x[1]
    poly = poly + c[4] * x[0] * x[0] + c[5] * x[1] * x[1]
    return (bubble * poly)[None]


def source(c, x):
    """``-Delta u_c`` by autodiff."""
    hess = scimba.hessian(lambda y: solution(c, y)[0])(x)
    return -scimba.xp.trace(hess)[None]


class StrongLaplacianResidual(InteriorResidual):
    """``-Delta u = f`` pointwise."""

    def __init__(self, domain, f_rhs):
        super().__init__(domain=domain, size=1, model_type="x", f_rhs=f_rhs)

    def construct_residual(self, *variables):
        return -variables[0].laplacian("x")


class LaplacianStrong(AbstractPhysicalModel):
    """Strong residual only: the sine basis makes ``u = 0`` on the boundary."""

    def __init__(self, main_domain, f_rhs):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            main_domain.get_label(): StrongLaplacianResidual(main_domain, f_rhs)
        }


class UnbiasedProjection(ScimbaPytree):
    """``Q`` without bias, so that ``Q(0) = 0`` and ``u = 0`` on the boundary."""

    weight = trainable(True)

    def __init__(self, in_channels, out_channels, key):
        self.weight = scimba.random.normal(
            key, (in_channels, out_channels)
        ) / scimba.xp.sqrt(in_channels)

    def __call__(self, value):
        return value @ self.weight


def new_space(key, scale):
    """A fresh ``PhysicInformedFNO`` (sine basis) in its approximation space."""
    key_net, key_projection = scimba.random.split(key)
    operator = PhysicInformedFNO(
        grid_data, 1, 1, key_net, channels=CHANNELS, n_modes=N_MODES,
        n_layers=N_LAYERS, basis="sine", input_scale=scale,
        projection=UnbiasedProjection(CHANNELS, 1, key_projection),
        final_channel_mlp=False, final_activation=False,
    )  # fmt: skip
    return PhysicNOApproximationSpace(
        dims={"x": 2}, list_models=[operator], model_type="x"
    )


def models_of(coefficients):
    return [LaplacianStrong(domain, ParametricField(source, c)) for c in coefficients]


train_models = models_of(scimba.random.normal(scimba.random.key(1), (N_TRAIN, 6)))
test_coefficients = scimba.random.normal(scimba.random.key(2), (N_TEST, 6))
test_models = models_of(test_coefficients)
references = [
    scimba.vmap(functools.partial(solution, c))(EVAL) for c in test_coefficients
]
scale = float(
    scimba.xp.std(
        scimba.xp.stack(
            [
                scimba.vmap(f)(sensors)
                for m in train_models
                for f in interior_rhs_callables(m)
            ]
        )
    )
)
sampler = TensorizedSampler([DomainSampler(domain)], model_type="x", bc=False)


def test_error(space):
    """Mean relative L2 error on the held-out inputs."""
    total = 0.0
    for model, reference in zip(test_models, references):
        betas = space.get_intermediate_values(model)
        values = Evaluator(model, space).evaluate_variables(space, EVAL, *betas)
        total += float(
            scimba.xp.linalg.norm(values - reference) / scimba.xp.linalg.norm(reference)
        )
    return total / len(test_models)


def decoder_floor():
    """Mean relative error of the best fit of the references in the decoder span.

    Least squares of each held-out solution on ``sin(k pi x) sin(l pi y)``,
    ``k, l <= N_MODES``, at the evaluation points: no operator of this decoder
    does better (measured 9.6e-3 for 6 modes).
    """
    modes = scimba.xp.arange(1, N_MODES + 1)
    sx = scimba.xp.sin(scimba.xp.pi * EVAL[:, 0:1] * modes[None, :])
    sy = scimba.xp.sin(scimba.xp.pi * EVAL[:, 1:2] * modes[None, :])
    basis = (sx[:, :, None] * sy[:, None, :]).reshape(EVAL.shape[0], -1)
    total = 0.0
    for reference in references:
        coef = scimba.xp.linalg.lstsq(basis, reference)[0]
        total += float(
            scimba.xp.linalg.norm(basis @ coef - reference)
            / scimba.xp.linalg.norm(reference)
        )
    return total / len(references)


# %% One row: train for BUDGET seconds, report the error along the way


def run(name, optimizer, n_models, options):
    space = new_space(scimba.random.key(0), scale)
    if optimizer != "Adam":
        options = {**ENG_OPTIONS, **options}
    projector = ContinuousBatchedProjector(
        train_models, space, sampler, optimizer=optimizer, **options
    )
    n_theta = projector.optimizer.n_theta
    counts = dict(n_colloc=N_COLLOC, n_bc_colloc=0, n_dl_colloc=0)
    keys = iter(scimba.random.split(scimba.random.key(7), 100000))
    chunk = 20 if optimizer == "Adam" else 1
    start = timeit.default_timer()
    projector.project(next(keys), space, 1, n_models, **counts)  # compilation
    compile_time = timeit.default_timer() - start
    marks = [BUDGET * f for f in (0.1, 0.25, 0.5, 1.0)]
    elapsed, epochs, curve = 0.0, 0, []
    while elapsed < BUDGET:
        start = timeit.default_timer()
        _, projector = projector.project(
            next(keys), projector.space, chunk, n_models, **counts
        )
        jax.block_until_ready(jax.tree_util.tree_leaves(projector.space))
        elapsed += timeit.default_timer() - start
        epochs += chunk
        while marks and elapsed >= marks[0]:
            marks.pop(0)
            curve.append((elapsed, test_error(projector.space)))
    rows = n_models * options.get("points_per_model", N_COLLOC)
    if optimizer == "Adam":
        sizes = "-"
    else:
        sizes = f"J {rows * n_theta * 8 / 2**20:.0f} MB, K {rows**2 * 8 / 2**20:.0f} MB"
    errors = "  ".join(f"{t:5.0f}s {e:.2e}" for t, e in curve)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    print(
        f"{name:20s} P={n_theta} rows={rows if optimizer != 'Adam' else '-'} "
        f"compile {compile_time:.1f}s  {elapsed / epochs:.3f} s/step  {sizes}  "
        f"error: {errors}  (process peak RSS {peak:.2f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    print(f"{N_TRAIN} training inputs, {N_COLLOC} points per step, budget {BUDGET}s")
    untrained = test_error(new_space(scimba.random.key(0), scale))
    print(
        f"error: untrained operator {untrained:.2e}, decoder floor {decoder_floor():.2e}"
    )
    for name, optimizer, n_models, options in ROWS:
        if ONLY is None or ONLY == name:
            run(name, optimizer, n_models, options)
