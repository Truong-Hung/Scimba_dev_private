r"""Neural operator with a finite-difference encoder and a Gaussian RBF decoder.

A family of 100 reaction-diffusion problems on :math:`(0, 1)`,

.. math::

    -D_i(x)\, u'' + a_i(x)\, u = f_i(x), \qquad u(0) = u(1) = 0,

with :math:`D_i = e^{-ix} + 0.1`, :math:`a_i = 1 + 0.5 \cos(ix)` and
:math:`f_i = \sin((i + 1)\pi x)`. The operator ``DFsolver``:

- encoder: solves the problem by centred finite differences on 64 interior
  nodes, the reaction term scaled by a parameter :math:`\tau`, giving the nodal
  values :math:`\alpha = u_h`;
- propagator: the identity;
- decoder: :math:`u(x) = \sum_i \alpha_i \exp(-|x - x_i|^2 / 2\sigma^2)`.

Only :math:`\tau` and :math:`\sigma` are trainable; they are fitted to the PDE
residuals of the family with Adam, then with SS-BFGS from scratch.
"""

from __future__ import annotations

import inspect
import timeit

# from abc import abstractmethod
from typing import Callable

import scimba

# from jax.flatten_util import ravel_pytree
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (
    AbstractPhysicNO,
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    F_RHS_TYPE,
    NDARRAY_TYPE,
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.utils.functional_fields import (
    AbstractFunctionalField,
    ParametricField,
    make_functional_field_class,
)
from scimba_jax.utils.scimba_pytree import dynamic, trainable


def solve_reaction_diffusion_fd(
    grid: NDARRAY_TYPE, tau: NDARRAY_TYPE, D: Callable, a: Callable, f: Callable
) -> NDARRAY_TYPE:
    print(">>> TRACING solve_reaction_diffusion_fd")
    # dof shape (N,1) → each f(x) returns (1,) → .ravel() forces (N,)
    f_h = scimba.vmap(f)(grid).ravel()  # (N,)
    a_h = scimba.vmap(a)(grid).ravel()  # (N,)
    d_h = scimba.vmap(D)(grid).ravel()  # (N,)

    h = scimba.xp.squeeze(grid[1] - grid[0])  # grid step

    # Line i : -D_i/h² u_{i-1} + (2D_i/h² + a_i) u_i - D_i/h² u_{i+1} = f_i
    diag_main = 2.0 * d_h / h**2 + tau * a_h  # (N,)
    diag_lower = -d_h[1:] / h**2  # (N-1,): under the diagonal
    diag_upper = -d_h[:-1] / h**2  # (N-1,): over the diagonal

    A = (
        scimba.xp.diag(diag_main, 0)
        + scimba.xp.diag(diag_lower, -1)
        + scimba.xp.diag(diag_upper, 1)
    )  # (N, N)
    # print("A: ", A)

    return scimba.xp.linalg.solve(A, f_h)  # (N,): values at inner nodes


def _build_d_default(size: int) -> NDARRAYS_FUNC_TYPE:
    def d_one(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.ones((size,), dtype=scimba.xp.float64)

    return d_one


def _build_a_default(size: int) -> NDARRAYS_FUNC_TYPE:
    def a_zeros(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.zeros((size,), dtype=scimba.xp.float64)

    return a_zeros


F_TYPE = NDARRAYS_FUNC_TYPE | AbstractFunctionalField | ParametricField | None


class ReactionDiffusion1DResidual(InteriorResidual):
    D: AbstractFunctionalField = dynamic()
    a: AbstractFunctionalField = dynamic()

    def __init__(
        self,
        domain: VolumetricDomain,
        D: F_TYPE = None,
        a: F_TYPE = None,
        f_rhs: F_TYPE = None,
        model_type="x",
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)
        self.D = self._construct_d_a(D, _build_d_default)
        self.a = self._construct_d_a(a, _build_a_default)

    def _construct_d_a(
        self, func: F_TYPE, default: Callable
    ) -> AbstractFunctionalField | ParametricField:
        if isinstance(func, (AbstractFunctionalField, ParametricField)):
            return func
        else:
            functional_field_class = make_functional_field_class("auto")
            if func is None:
                return functional_field_class(default(1))
            else:
                return functional_field_class(func)

    def construct_residual(
        self, *rho: PARAM_FUNC_TYPE, precomputed: dict | None = None
    ) -> PARAM_FUNC_TYPE:
        rho_ = rho[0]
        assert isinstance(rho_, ParamScalarFunction)
        lap = rho_.laplacian("x")

        def nd(x):
            return self.D(x)

        def na(x):
            return self.a(x)

        return -lap * nd + rho_ * na


class ReactionDiffusionDirichlet1D(AbstractPhysicalModel):
    def __init__(
        self,
        main_domain: VolumetricDomain,
        D: F_TYPE = None,
        a: F_TYPE = None,
        f_rhs: F_RHS_TYPE = None,
        f_bc_rhs: F_RHS_TYPE = None,
        model_type="x",
    ):
        super().__init__(main_domain=main_domain)
        assert isinstance(self.main_domain, VolumetricDomain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ReactionDiffusion1DResidual(
                domain=main_domain, D=D, a=a, f_rhs=f_rhs, model_type=model_type
            ),
        }
        for boundary in self.boundaries:
            self.physical_residuals[boundary] = DirichletResidual(
                domain=self.boundaries[boundary],
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )


class DFsolver(AbstractPhysicNO):
    """Finite-difference encoder and Gaussian decoder; ``tau`` and ``sigma`` trainable.

    Args:
        grid: The interior finite-difference nodes, frozen.
        tau: Initial scaling of the reaction term in the solve.
        sigma: Initial width of the Gaussian decoder.
    """

    # ⚠ Explicitly False, and it HAS to be: an approximation space declares
    # its models trainable, so anything inside one inherits that status.
    # A field that must escape it says so -- declaring only the exceptions.
    grid: NDARRAY_TYPE = trainable(False)  # the discretisation: data, batchable
    # ⚠ Declared, not selected by a hand-written partition: these two are the
    # only reals the optimiser may move here.
    tau: NDARRAY_TYPE = trainable(True)
    sigma: NDARRAY_TYPE = trainable(True)

    def __init__(self, grid: NDARRAY_TYPE, tau: float = 1.0, sigma: float = 1.0):
        super().__init__(model_type="x", model_size=1, type_model="scalar")

        self.grid = grid
        self.tau = scimba.xp.array(tau, dtype=scimba.xp.float64)
        self.sigma = scimba.xp.array(sigma, dtype=scimba.xp.float64)

    def ndof(self) -> int:
        return 2

    def alpha_shape(self) -> tuple[int, ...]:
        return self.grid.shape

    def beta_shape(self) -> tuple[int, ...]:
        return self.alpha_shape()

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        assert isinstance(physical_model, ReactionDiffusionDirichlet1D)
        assert physical_model.main_domain is not None
        label = physical_model.main_domain.get_label()
        residual = physical_model.physical_residuals[label]
        assert isinstance(residual, ReactionDiffusion1DResidual)
        jitted_solve = scimba.jit(solve_reaction_diffusion_fd)
        return jitted_solve(
            grid=self.grid,
            tau=scimba.xp.array(self.tau),
            D=residual.D,
            a=residual.a,
            f=residual.f_rhs,
        )

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        # x : (d_x,), dof : (N, d_x) → diffs : (N, d_x)
        x = args[0]
        diffs = x - self.grid
        G = scimba.xp.exp(
            -scimba.xp.sum(diffs**2, axis=-1) / (2.0 * self.sigma**2)
        )  # (N,)
        # print("decoder output shape: ", scimba.xp.sum(alpha * G, keepdims=True).shape)
        return scimba.xp.sum(beta * G, keepdims=True)  # (1,)

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return alpha


def diffusion_family(i, x):
    """``D_i(x) = exp(-i x) + 0.1``."""
    return scimba.xp.exp(-i * x) + 0.1


def reaction_family(i, x):
    """``a_i(x) = 1 + cos(i x) / 2``."""
    return 1.0 + 0.5 * scimba.xp.cos(i * x)


def source_family(i, x):
    """``f_i(x) = sin((i + 1) pi x)``."""
    return scimba.xp.sin((i + 1) * scimba.xp.pi * x)


def test_no_projector(N_dof=64, d_x=1, B_total=100, N_query=100, batch_size=50, d_u=1):
    print("\n\n######### ", inspect.currentframe().f_code.co_name)
    print("\n\n")
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    # Three families indexed by i: one function each, i as data
    # (`ParametricField`), so the batch evaluates them at once, where a
    # registry of B_total functions per coefficient is evaluated branch by
    # branch under vmap.
    pdes = [
        ReactionDiffusionDirichlet1D(
            main_domain=domain_x,
            D=ParametricField(diffusion_family, scimba.xp.asarray(float(i))),
            a=ParametricField(reaction_family, scimba.xp.asarray(float(i))),
            f_rhs=ParametricField(source_family, scimba.xp.asarray(float(i))),
        )
        for i in range(B_total)
    ]

    key = scimba.random.key(0)

    dof = scimba.xp.linspace(0, 1, N_dof + 2)[1:-1].reshape(N_dof, d_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model],
        model_type="x",
    )

    space2 = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model],
        model_type="x",
    )

    space3 = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model],
        model_type="x",
    )

    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")

    projector = ContinuousBatchedProjector(pdes, space, x_sampler)

    loss_func = projector.build_losses_function()
    loss_func = scimba.jit(loss_func)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, x_samples = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query
    )

    start = timeit.default_timer()
    losses = loss_func(space, x_samples, batched_pdes)
    scimba.block_until_ready(losses["interior"])
    stop = timeit.default_timer()
    print("\n\nFirst evaluation:", stop - start, "\n\n")
    print("Losses: ", losses)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, x_samples = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query
    )

    start = timeit.default_timer()
    losses = loss_func(space2, x_samples, batched_pdes)
    scimba.block_until_ready(losses["interior"])
    stop = timeit.default_timer()
    print("\n\nSecond evaluation:", stop - start, "\n\n")
    print("Losses: ", losses)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, x_samples = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query
    )

    start = timeit.default_timer()
    losses = loss_func(space3, x_samples, batched_pdes)
    scimba.block_until_ready(losses["interior"])
    stop = timeit.default_timer()
    print("\n\nThird evaluation:", stop - start, "\n\n")
    print("Losses: ", losses)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, x_samples = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query
    )

    grad_loss_func = projector.build_grad_loss_function()

    start = timeit.default_timer()
    grad_loss = grad_loss_func(space, x_samples, batched_pdes)
    scimba.block_until_ready(grad_loss)
    stop = timeit.default_timer()
    print("\n\nFirst evaluation grad:", stop - start, "\n\n")
    print(" grad_loss.shape: ", grad_loss.shape)
    print(" grad_loss: ", grad_loss)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, x_samples = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query
    )

    start = timeit.default_timer()
    grad_loss = grad_loss_func(space2, x_samples, batched_pdes)
    scimba.block_until_ready(grad_loss)
    stop = timeit.default_timer()
    print("\n\nSecond evaluation grad:", stop - start, "\n\n")
    print(" grad_loss.shape: ", grad_loss.shape)
    print(" grad_loss: ", grad_loss)

    one_step_optim = projector.build_one_step_optim(batch_size, N_query, N_query)

    nspace = space
    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, projector.optimizer)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nFirst evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, opt)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nSecond evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, opt)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nThird evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, opt)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nFourth evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    N_EPOCHS_ADAM = 1000

    print("\n\n@@@@@@@@@@@@@@@@@@@@ train with Adam @@@@@@@@@@@@@@@@")
    start = timeit.default_timer()
    key, projector = projector.project(
        key, space, N_EPOCHS_ADAM, batch_size, N_query, N_query
    )
    scimba.block_until_ready(projector.best_loss["total"])
    stop = timeit.default_timer()
    print("\n\nTime for %d optimization step:" % N_EPOCHS_ADAM, stop - start)
    print("Best Loss: \n\n", projector.best_loss["total"])

    projector.plot([pdes[1], pdes[2]], equal_aspect=False)

    print("\n\n@@@@@@@@@@@@@@@@@@@@ train with SS-BFGS @@@@@@@@@@@@@@@@")

    N_EPOCHS_SSBFGS = 100
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model],
        model_type="x",
    )

    # jax.config.update("jax_log_compiles", True)

    projector = ContinuousBatchedProjector(
        pdes,
        space,
        x_sampler,
        optimizer="SS-BFGS",
    )

    one_step_optim = projector.build_one_step_optim(batch_size, N_query, N_query)

    nspace = space
    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, projector.optimizer)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nFirst evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, opt)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nSecond evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, opt)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nThird evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    start = timeit.default_timer()
    loss, nspace, key, opt = one_step_optim(nspace, key, opt)
    scimba.block_until_ready(loss["total"])
    stop = timeit.default_timer()
    print("\n\nFourth evaluation one_step_optim jitted:", stop - start, "\n\n")
    print("new loss: ", loss)

    start = timeit.default_timer()
    key, projector = projector.project(
        key, space, N_EPOCHS_SSBFGS, batch_size, N_query, N_query
    )
    scimba.block_until_ready(projector.best_loss["total"])
    stop = timeit.default_timer()
    print("\n\nTime for %d optimization step:" % N_EPOCHS_SSBFGS, stop - start)
    print("Best Loss: \n\n", projector.best_loss["total"])

    projector.plot([pdes[1], pdes[2]], equal_aspect=False)

    # jax.config.update("jax_log_compiles", False)


#
#
# jax.config.update("jax_log_compiles", True)

test_no_projector()
