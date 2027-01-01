from __future__ import annotations

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    SAMPLE_TYPE,
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    default_combine,
    default_partition,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.nonlinear_approximation.optimizers.matrix_free_ng import (
    AbstractMatrixFreeENGOptimizer,
    MatrixFreeENGOptimizer,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND
from scimba_jax.physical_models.temporal_pde.linearized_euler import LinearizedEuler

NDARRAY_TYPE = scimba.xp.ndarray

N_COLLOC = 11


class DummyMatrixFreeENGOptimizer(AbstractMatrixFreeENGOptimizer):
    def preconditioned_grad(
        self,
        space: AbstractApproxSpace,
        cur_grad: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[NDARRAY_TYPE, DummyMatrixFreeENGOptimizer]:
        """Applies preconditioning to grad."""

        return cur_grad, self


def f_rhs(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def exact_sol(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[:, 0:1], xy[:, 1:2]
    return scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


def post_processing(
    approx: scimba.xp.ndarray, xy: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return approx * (x + 1.0) * (1.0 - x) * (y + 1.0) * (1.0 - y)


def get_pinn_strong_bc():
    key = scimba.random.key(0)

    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x)], bc=False)
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[8, 8], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
        post_processing=post_processing,
    )
    model = LaplacianDirichletND(
        domain_x, lambda *args: f_rhs(*args), bc="strong", model_type="x"
    )

    pinn = Projector(model, space, sampler)

    return pinn


def get_pinn_weak_bc():
    key = scimba.random.key(0)

    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True)
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[8, 8], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
    )
    model = LaplacianDirichletND(
        domain_x, lambda *args: f_rhs(*args), bc="weak", model_type="x"
    )

    pinn = Projector(model, space, sampler)

    return pinn


@pytest.fixture(scope="module")
def pinn_strong_bc():
    yield get_pinn_strong_bc()


@pytest.fixture(scope="module")
def pinn_weak_bc():
    yield get_pinn_weak_bc()


def exact_solution(t, x):
    D = 0.02
    coeff = 1 / (4 * scimba.xp.pi * D) ** 0.5
    p_plus_u = coeff * scimba.xp.exp(-((x - t - 1) ** 2) / (4 * D))
    p_minus_u = coeff * scimba.xp.exp(-((x + t - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return scimba.xp.concatenate((p, u), axis=-1)


def initial_solution(x):
    return exact_solution(scimba.xp.zeros_like(x), x)


def get_pinn_weak_bc_system():
    key = scimba.random.key(0)

    t_min, t_max = 0.0, 0.5
    domain_t = (t_min, t_max)
    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)

    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
        ],
        model_type="t_x",
    )
    nn = MLP(in_size=2, out_size=2, hidden_sizes=[8, 8], key=key)
    space = ApproximationSpace({"x": 1}, [(nn, "vec", 2)], model_type="t_x")
    model = LinearizedEuler(
        main_domain=domain_x,
        time_domain=domain_t,
        f_ic_rhs=lambda *args: initial_solution(*args),
    )
    custom_weights = {
        "interior": [1.0, 2.0],
        "boundary": [10.0, 20.0],
        "ic interior": [10.0, 20.0],
    }

    pinn = Projector(
        model,
        space,
        sampler,
        weights=custom_weights,
    )

    return pinn


@pytest.fixture(scope="module")
def pinn_weak_bc_system():
    yield get_pinn_weak_bc_system()


def test_abstractmatrixfreeengoptimizer_build_g_matrix_product_func(pinn_strong_bc):
    pinn = pinn_strong_bc
    opt = DummyMatrixFreeENGOptimizer(
        pinn.space,
        pinn.losses_function,
        pinn.evaluator,
        pinn.losses,
        default_partition,
        default_combine,
    )
    key = scimba.random.key(0)

    key, sample_dict = pinn.sampler.sample(key, N_COLLOC)
    theta, unravel = scimba.ravel(pinn.space)

    cur_gram = opt.gram_matrix_function(pinn.space, sample_dict)
    g_vector_m = opt.build_g_vector_product_m_func(cur_gram)
    g_matrix_m = opt.build_g_matrix_product_func(g_vector_m)

    assert callable(g_matrix_m)

    key, nkey = scimba.random.split(key, 2)
    grad = scimba.random.normal(nkey, shape=(theta.shape[0], theta.shape[0]))

    prod_0 = g_matrix_m(grad)

    g_matrix_m1 = opt.build_g_vector_product_m_func(cur_gram)
    prod_1 = g_matrix_m1(grad)

    # print("prod_0: ", prod_0)
    # print("prod_1: ", prod_1)
    assert prod_0.shape == prod_1.shape
    assert scimba.xp.allclose(prod_0, prod_1)


@scimba.jit
def _preconditioned_grad(opt, space, grad, sample_dict):
    # Jitted, the optimiser as an ARGUMENT, as its own step calls it: eager,
    # the Krylov solve compiled every operation on its own.
    return opt.preconditioned_grad(space, grad, sample_dict)


@scimba.jit
def _gram_matrix(opt, space, sample_dict):
    return opt.gram_matrix_function(space, sample_dict)


@scimba.jit
def _g_vector_product_mf(opt, space, sample_dict, vector):
    return opt.build_g_vector_product_mf_func(space, sample_dict)(vector)


def test_matrixfreeengoptimizer_preconditioned_grad(pinn_weak_bc, pinn_weak_bc_system):
    RTOL = 1e-8
    pinn = pinn_weak_bc
    opt = MatrixFreeENGOptimizer(
        pinn.space,
        pinn.losses_function,
        pinn.evaluator,
        pinn.losses,
        default_partition,
        default_combine,
        matrix_free=True,
        debug=True,
        maxit=1000,
        rtol=RTOL,
    )

    key = scimba.random.key(0)

    key, sample_dict = pinn.sampler.sample(key, N_COLLOC)

    theta, unravel = scimba.ravel(pinn.space)

    for _ in range(1):
        key, nkey = scimba.random.split(key, 2)
        nspace = unravel(scimba.random.normal(nkey, shape=theta.shape))
        cur_grad = pinn.optimizer.grad_loss_function(nspace, sample_dict)

        precond_grad, new_opt = _preconditioned_grad(opt, nspace, cur_grad, sample_dict)
        assert isinstance(precond_grad, NDARRAY_TYPE)
        assert isinstance(new_opt, MatrixFreeENGOptimizer)
        assert precond_grad.shape == cur_grad.shape
        assert (new_opt.last_cg_exit >= 0) and (
            new_opt.last_cg_exit <= new_opt.maxit + 1
        )

        if new_opt.last_cg_exit <= new_opt.maxit:
            cur_gram = _gram_matrix(opt, nspace, sample_dict)
            r = cur_grad - cur_gram @ precond_grad
            assert scimba.xp.linalg.norm(r) <= scimba.xp.linalg.norm(cur_grad) * RTOL

    pinn = pinn_weak_bc_system
    opt = MatrixFreeENGOptimizer(
        pinn.space,
        pinn.losses_function,
        pinn.evaluator,
        pinn.losses,
        default_partition,
        default_combine,
        matrix_free=True,
        debug=True,
        maxit=5000,
        rtol=RTOL,
    )

    key = scimba.random.key(0)

    key, sample_dict = pinn.sampler.sample(key, N_COLLOC)

    theta, unravel = scimba.ravel(pinn.space)

    for _ in range(1):
        key, nkey = scimba.random.split(key, 2)
        nspace = unravel(scimba.random.normal(nkey, shape=theta.shape))
        cur_grad = pinn.optimizer.grad_loss_function(nspace, sample_dict)

        precond_grad, new_opt = _preconditioned_grad(opt, nspace, cur_grad, sample_dict)
        assert isinstance(precond_grad, NDARRAY_TYPE)
        assert isinstance(new_opt, MatrixFreeENGOptimizer)
        assert precond_grad.shape == cur_grad.shape
        assert (new_opt.last_cg_exit >= 0) and (
            new_opt.last_cg_exit <= new_opt.maxit + 1
        )

        if new_opt.last_cg_exit <= new_opt.maxit:
            cur_gram = _gram_matrix(opt, nspace, sample_dict)
            r = cur_grad - cur_gram @ precond_grad
            assert scimba.xp.linalg.norm(r) <= scimba.xp.linalg.norm(cur_grad) * RTOL


def test_matrix_free_product_is_the_gram_with_strong_conditions(pinn_strong_bc):
    """``A^T A v + eps v`` matrix-free equals the assembled Gram, strong conditions."""
    pinn = pinn_strong_bc
    opt = DummyMatrixFreeENGOptimizer(
        pinn.space,
        pinn.losses_function,
        pinn.evaluator,
        pinn.losses,
        default_partition,
        default_combine,
    )
    key, sample_dict = pinn.sampler.sample(scimba.random.key(0), N_COLLOC)
    theta, _ = scimba.ravel(pinn.space)
    vector = scimba.random.normal(key, theta.shape)

    prod_mf = _g_vector_product_mf(opt, pinn.space, sample_dict, vector)
    prod_m = _gram_matrix(opt, pinn.space, sample_dict) @ vector
    assert scimba.xp.allclose(prod_mf, prod_m, rtol=1e-8, atol=1e-10)


def test_block_diagonal_gram_is_the_diagonal_of_the_gram():
    """The blocks assembled alone are the Gram's diagonal blocks, exactly."""
    from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (  # noqa: E501
        FiniteBasisApproximationSpace,
        make_cartesian_window_function,
    )

    box = [(-1.0, 1.0), (-1.0, 1.0)]
    domain_x = Square2D(box, is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x)], bc=False)
    window, n_subdomains = make_cartesian_window_function(box, 2)
    networks = [
        MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(i))
        for i in range(n_subdomains)
    ]
    space = FiniteBasisApproximationSpace(
        {"x": 2},
        [(networks, "scalar", None)],
        window_function=window,
        model_type="x",
        post_processing=post_processing,
    )
    model = LaplacianDirichletND(domain_x, f_rhs, bc="strong", model_type="x")
    pinn = Projector(
        model,
        space,
        sampler,
        optimizer="MFENG",
        block_diagonal_preconditioning=True,
        n_subdomains=n_subdomains,
    )
    _, sample = sampler.sample(scimba.random.key(0), N_COLLOC)
    blocks = pinn.optimizer.block_diagonal_gram(space, sample)
    gram = pinn.optimizer.gram_matrix_function(space, sample)
    size = gram.shape[0] // n_subdomains
    for i in range(n_subdomains):
        part = gram[i * size : (i + 1) * size, i * size : (i + 1) * size]
        assert scimba.xp.allclose(blocks[i], part, rtol=0.0, atol=1e-12)


def test_eng_adaptive_regularization_switches_to_armijo_with_a_warning(
    pinn_strong_bc,
):
    """The switch from the default log-grid is announced, naming the choice."""
    with pytest.warns(UserWarning, match="linesearch='armijo'"):
        pinn = Projector(
            pinn_strong_bc.model,
            pinn_strong_bc.space,
            pinn_strong_bc.sampler,
            optimizer="ENG",
            adaptive_matrix_regularization=True,
        )
    assert pinn.optimizer.linesearch == "armijo"
    pinn = Projector(
        pinn_strong_bc.model,
        pinn_strong_bc.space,
        pinn_strong_bc.sampler,
        optimizer="ENG",
        adaptive_matrix_regularization=True,
        linesearch="strong-wolfe",
    )
    assert pinn.optimizer.linesearch == "strong-wolfe"
