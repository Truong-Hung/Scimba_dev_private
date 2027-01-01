"""Slow runs moved from tests/test_jax/linear_approximation/test_parameter_jacobian.py (each over 10 s cold); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_parameter_jacobian import SPACES

import scimba
from scimba_jax.linear_approximation.galerkin.galerkin import (
    forward_parameter_jacobian,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)


@pytest.mark.parametrize("kind", sorted(SPACES))
def bench_the_local_parameter_jacobian_is_the_forward_one(kind):
    """Equal to the forward Jacobian (volume, faces, Dirichlet rows)."""
    space = SPACES[kind]()
    scheme = space.assemblers[0]
    cls = type(scheme)
    assert getattr(cls, "parameter_jacobian", None) is not None
    active, frozen = auto_partition(space)
    theta, unravel = scimba.ravel(active)

    def scheme_of(params):
        return auto_combine(unravel(params), frozen).assemblers[0]

    dofs, _ = cls.solve_pure(scheme, matrix_free=False)
    assembly_fn = cls._make_assembly_fn()
    local = cls.parameter_jacobian(scheme_of, theta, dofs, 4)
    assert local is not None, "the local Jacobian declined: too few parameters"
    forward = forward_parameter_jacobian(
        lambda p: assembly_fn(scheme_of(p), dofs).reshape(-1), theta, 4
    )
    scale = float(scimba.xp.abs(forward).max())
    assert scale > 0.0
    assert float(scimba.xp.abs(local - forward).max()) < 1e-12 * scale


def bench_the_collocation_closed_form_is_the_reverse_mode_one():
    """``-(J^T J + lambda I)^-1 J^T dR/dtheta`` equals the ``jacrev`` of the solve.

    Both are the Gauss-Newton adjoint the collocation solve declares (not the
    exact derivative of a least squares with a nonzero residual). A small,
    well-conditioned system: on the 500-basis benchmark configuration the two
    differ by 3e-4, the attainable precision there (kappa^2 eps with kappa
    2.6e6), as does a third computation by the normal equations in numpy.
    """
    from scimba_jax.domains.meshless_domains.domains_2d import Square2D
    from scimba_jax.linear_approximation.basis.random_network_basis import DeepBasis
    from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
        EllipticCollocationScheme,
    )
    from scimba_jax.linear_approximation.variables.collocation_variables import (
        CollocationVariables,
    )
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        AbstractApproxSpace,
    )
    from scimba_jax.nonlinear_approximation.approximation_spaces.collocation_approximation_spaces import (  # noqa: E501
        CollocationEllipticApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        DomainSampler,
        TensorizedSampler,
    )
    from scimba_jax.physical_models.elliptic_pde.laplacians import (
        LaplacianDirichletND,
    )

    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    pde = LaplacianDirichletND(
        domain,
        lambda xy, mu=None: scimba.xp.sin(scimba.xp.pi * xy[0:1]),
        bc="weak",
        f_bc_rhs=lambda xy, n, mu=None: scimba.xp.zeros_like(xy[0:1]),
    )
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
    _, sample = sampler.sample(scimba.random.key(0), 40, 20)
    basis = DeepBasis(
        dim=2,
        output_dim=1,
        n_basis=8,
        hidden_sizes=[6],
        key=scimba.random.key(1),
        basis_type="scalar",
    )
    scheme = EllipticCollocationScheme(
        pde,
        CollocationVariables(basis=basis, nb_variables=1),
        sample["interior"][0],
        sample["boundary"][0],
        weights={"interior": [1.0], "boundary": [10.0]},
        matrix_regularization=1e-6,
    )
    space = CollocationEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1},
        list_assemblers=[scheme],
        model_type="x_dofsl",
        newton_kwargs={"max_iter": 1, "tol": 1e-10},
    )
    closed = space.jac_intermediate_value_theta(0, auto_partition, auto_combine)
    reverse = AbstractApproxSpace.jac_intermediate_value_theta(
        space, 0, auto_partition, auto_combine
    )
    scale = float(scimba.xp.abs(reverse).max())
    # rtol = 1e-9 #does not work on gpu
    rtol = 1e-8
    assert scale > 0.0
    assert float(scimba.xp.abs(closed - reverse).max()) < rtol * scale
