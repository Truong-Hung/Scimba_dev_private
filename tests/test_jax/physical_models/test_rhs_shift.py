"""``rhs_shift``: fit ``f o phi`` with ``phi`` a non-local map, PINN and kernel.

The right-hand side of a residual is vmapped point by point; ``rhs_shift``
is applied to the whole batch of collocation points before that, once. The
trial function, the residual and the assembly keep the unshifted points.
"""

import jax
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import Evaluator
from scimba_jax.physical_models.function_approximator.function_approximator import (
    FunctionApproximator,
)

jax.config.update("jax_enable_x64", True)

A = scimba.xp.array([0.15, 0.1])


def gauss(x, mu):
    return scimba.xp.exp(-scimba.xp.sum((x - 0.35) ** 2) / (2 * 0.1**2))[None]


def shift(x, mu):  # on the BATCH: (n, 2) -> (n, 2); mu untouched
    return x + A, mu


def test_rhs_is_evaluated_at_the_shifted_batch():
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    model = FunctionApproximator(domain, 1, "x_mu", gauss, rhs_shift=shift)
    net = MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    space = ApproximationSpace(
        {"x": 2, "mu": 0}, [(net, "scalar", None)], model_type="x_mu"
    )
    evaluator = Evaluator(model, space)
    label = domain.get_label()
    x = scimba.random.uniform(scimba.random.key(1), (7, 2))
    mu = scimba.xp.zeros((7, 0))
    got = evaluator.evaluate_rhs_physical_residual(label, x, mu)
    want = scimba.vmap(gauss)(x + A, mu)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want))
    # while the left-hand side (u) is taken at the UNSHIFTED points
    lhs = evaluator.evaluate_physical_residual(label, space, x, mu)
    np.testing.assert_allclose(np.asarray(lhs), np.asarray(space.evaluate(x, mu)))


def test_without_shift_nothing_changes():
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    model = FunctionApproximator(domain, 1, "x_mu", gauss)
    assert model.physical_residuals[domain.get_label()].rhs_shift is None
    net = MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    space = ApproximationSpace(
        {"x": 2, "mu": 0}, [(net, "scalar", None)], model_type="x_mu"
    )
    x = scimba.random.uniform(scimba.random.key(1), (7, 2))
    mu = scimba.xp.zeros((7, 0))
    got = Evaluator(model, space).evaluate_rhs_physical_residual(
        domain.get_label(), x, mu
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(scimba.vmap(gauss)(x, mu)))


def test_kernel_collocation_takes_the_shift_too():
    """Same option on the kernel path: the rhs at ``phi(x)``, the lhs at ``x``."""
    from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
    from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
    from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
    from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
        EllipticCollocationScheme,
    )
    from scimba_jax.linear_approximation.variables.collocation_variables import (
        CollocationVariables,
    )
    from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

    segment = Segment1D((0.0, 1.0), is_main_domain=True)
    interior = scimba.xp.array([[0.2], [0.5], [0.8]])
    boundary = scimba.xp.array([[0.0], [1.0]])
    centers = scimba.xp.concatenate([interior, boundary], axis=0)

    def f_rhs(x, mu):
        return scimba.xp.sin(3.0 * x)

    def f_bc(x, n, mu):
        return scimba.xp.zeros(1)

    def make(shift):
        basis = KernelBasis(
            dim=1,
            output_dim=1,
            kernel_function=GaussianKernel(sigma=0.3),
            centers=centers,
            basis_type="scalar",
        )
        variables = CollocationVariables(basis=basis, nb_variables=1)
        pde = LaplacianDirichletND(segment, f_rhs, bc="weak", f_bc_rhs=f_bc)
        pde.physical_residuals["interior"].rhs_shift = shift
        return EllipticCollocationScheme(pde, variables, interior, boundary)

    a = 0.05
    plain, shifted = make(None), make(lambda x, mu: (x + a, mu))
    r0, r1 = plain.assembly_scheme(), shifted.assembly_scheme()
    # same lhs (dofsl are zero: the residual IS minus the rhs), rhs at x + a
    np.testing.assert_allclose(
        np.asarray(r0[:3]), -np.asarray(scimba.xp.sin(3.0 * interior))
    )
    np.testing.assert_allclose(
        np.asarray(r1[:3]), -np.asarray(scimba.xp.sin(3.0 * (interior + a)))
    )
    np.testing.assert_allclose(
        np.asarray(r1[3:]), np.asarray(r0[3:])
    )  # boundary untouched
