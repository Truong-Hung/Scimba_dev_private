"""Slow runs moved from tests/test_jax/linear_approximation/test_container_learnable_coefficient.py (each took more than 10 s)."""

from test_jax.linear_approximation.test_container_learnable_coefficient import (
    CONTAINERS,
    DGEllipticApproximationSpace,
    _network,
    auto_combine,
    auto_partition,
    pytest,
    scimba,
)


# BACKEND DIFFERENCE (torch): the oracle, the generic jacrev of the solve (a
# vmap of its backward rule over one cotangent per DOF), stops in the fast
# assembly's jet probe (SecondDerivativeError: torch computes the jvp under
# that vmap in reverse mode). The gradient through the same solve works (the
# test above), and the implicit Jacobian, the production path, needs no jacrev.
@pytest.mark.skipif(
    scimba.get_backend() == "torch",
    reason="the jacrev oracle of the solve stops in the jet probe on torch",
)
@pytest.mark.parametrize("kind", sorted(CONTAINERS))
def bench_the_implicit_jacobian_of_the_dofs_is_the_reverse_mode_one(kind):
    """``d dofs / d theta = -K^-1 dF/dtheta`` equals the ``scimba.jacrev`` of the solve.

    The override exists for memory: ``jacrev`` back-propagates one cotangent
    per DOF through the whole assembly (measured 34.8 GB on a 3D Q2 problem
    of 729 DOFs and 353 parameters, against 1.2 GB for the whole process with
    the implicit one).
    """
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        AbstractApproxSpace,
    )

    coefficient, _ = _network()
    container, _ = CONTAINERS[kind](coefficient)
    space = DGEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1}, list_assemblers=[container], model_type="x_dofsl"
    )
    implicit = space.jac_intermediate_value_theta(0, auto_partition, auto_combine)
    reverse = AbstractApproxSpace.jac_intermediate_value_theta(
        space, 0, auto_partition, auto_combine
    )
    assert implicit.shape == reverse.shape
    scale = float(scimba.xp.abs(reverse).max())
    assert scale > 0.0
    assert float(scimba.xp.abs(implicit - reverse).max()) < 1e-9 * scale
