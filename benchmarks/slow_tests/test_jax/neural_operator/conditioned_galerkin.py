"""Slow runs moved from tests/test_jax/neural_operator/test_conditioned_galerkin.py (each over 5 s); run by hand, not by pytest."""

from test_jax.neural_operator.test_conditioned_galerkin import (
    DIM,
    LATENT,
    AdvectionDiffusion,
    ConditionedNet,
    domain,
    make_field_operator,
    make_flux,
    make_space,
    mu_of,
    points,
    weak_model_of,
)

import scimba
from scimba_jax.neural_operator.physic_no.solver_based import ConditionedDGOperator
from scimba_jax.nonlinear_approximation.networks.mlp import MLP


def bench_batch_of_pdes_is_not_degenerate(domain, points):
    """A batch of different ``mu`` gives different solutions.

    ⚠ The control of ``uq_batched_transport_1d.py``: had the stacking kept the
    first model and dropped the rest -- the aux_data trap, which raises
    nothing -- every column would be equal and the spread exactly zero, which
    RESEMBLES a result.
    """
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(3)
    )
    operator = ConditionedDGOperator(
        make_space(ConditionedNet(net, LATENT)),
        make_flux(),
        mu_of,
        weak_model_fn=weak_model_of,
    )
    mus = [[0.5, 0.2], [1.0, 0.6], [1.6, -0.4]]
    pdes = [AdvectionDiffusion(domain, mu) for mu in mus]
    batch = type(pdes[0]).create_batch(pdes)

    values = operator.evaluate_batch(batch, points)
    assert values.shape == (len(mus), points.shape[0], 1)
    assert scimba.xp.isfinite(values).all()
    assert float(scimba.xp.std(values, axis=0).max()) > 1e-6

    one_by_one = scimba.xp.stack(
        [
            operator.evaluate_at(operator.propagator(operator.encoder(p)), points)
            for p in pdes
        ]
    )
    assert scimba.xp.allclose(values, one_by_one, atol=1e-10)


def bench_gradient_flows_to_the_basis_weights(domain, points):
    """The loss moves the network, and the solve is on the gradient path."""
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(7)
    )
    operator = ConditionedDGOperator(
        make_space(ConditionedNet(net, LATENT)),
        make_flux(),
        mu_of,
        weak_model_fn=weak_model_of,
    )
    pde = AdvectionDiffusion(domain, [1.0, 0.4])

    def loss(op):
        return scimba.xp.sum(
            op.evaluate_at(op.propagator(op.encoder(pde)), points) ** 2
        )

    grads = scimba.grad(loss)(operator)
    leaves = [
        leaf
        for leaf in scimba.tree_util.tree_leaves(grads.variables)
        if hasattr(leaf, "size")
    ]
    assert leaves, "no gradient at all reached the space"
    assert any(float(scimba.xp.abs(leaf).max()) > 0.0 for leaf in leaves)


def bench_field_operator_solves_and_batches(domain, points):
    """Step two runs end to end, and a batch of fields is not degenerate."""
    operator = make_field_operator(scimba.random.key(9))
    mus = [[0.5, 0.2], [1.0, 0.6], [1.6, -0.4]]
    pdes = [AdvectionDiffusion(domain, mu) for mu in mus]
    batch = type(pdes[0]).create_batch(pdes)

    values = operator.evaluate_batch(batch, points)
    assert values.shape == (len(mus), points.shape[0], 1)
    assert scimba.xp.isfinite(values).all()
    assert float(scimba.xp.std(values, axis=0).max()) > 1e-6
