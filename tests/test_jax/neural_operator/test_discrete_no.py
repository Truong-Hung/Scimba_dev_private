"""Tests for neural operators between discrete function spaces."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.discrete_no.pointwise_operators import (
    PointwiseLinearOperator,
    PointwiseMLPOperator,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
    DiscreteBatchedProjector,
    DiscreteResidualRows,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.no_projectors import (
    NOProjector,
)

jax.config.update("jax_enable_x64", True)

W_TRUE = scimba.xp.array([[1.0, 2.0], [0.0, -1.0], [3.0, 0.5]])


def _data(key, n_samples=64, n_points=32):
    inputs = scimba.random.normal(key, (n_samples, n_points, 3))
    return inputs, inputs @ W_TRUE


def test_operator_is_shape_agnostic():
    """The abstract contract says nothing about how the points are laid out."""
    operator = PointwiseLinearOperator(3, 2, scimba.random.key(0))

    assert isinstance(operator, AbstractNeuralOperator)
    assert operator(scimba.xp.ones((17, 3))).shape == (17, 2)  # nuage plat
    assert operator(scimba.xp.ones((5, 7, 3))).shape == (5, 7, 2)  # grille 2D
    assert scimba.vmap(operator)(scimba.xp.ones((4, 17, 3))).shape == (4, 17, 2)  # lot


def test_ndof_counts_exactly_the_declared_parameters():
    """n_theta must equal the sum of the declared fields, exactly."""
    assert PointwiseLinearOperator(3, 2, scimba.random.key(0)).ndof() == 3 * 2 + 2
    expected = 3 * 8 + 8 + 8 * 8 + 8 + 8 * 2 + 2
    assert PointwiseMLPOperator(3, 2, [8, 8], scimba.random.key(0)).ndof() == expected


def test_evaluate_matches_a_manual_vmap():
    """`evaluate` is exactly the operator applied sample by sample."""
    key = scimba.random.key(0)

    inputs, targets = _data(key, n_samples=8, n_points=16)
    operator = PointwiseLinearOperator(3, 2, key)
    projector = NOProjector(operator, (inputs, targets))
    expected = scimba.xp.stack([operator(sample) for sample in inputs])
    assert scimba.xp.allclose(projector.evaluate(), expected)


def test_mismatched_sample_axes_are_refused():
    """The only shape the projector checks is the one it owns: the sample axis."""
    key = scimba.random.key(0)

    operator = PointwiseLinearOperator(3, 2, key)
    inputs = scimba.xp.ones((8, 16, 3))
    targets = scimba.xp.ones((7, 16, 2))
    with pytest.raises(ValueError, match="sample axis"):
        NOProjector(operator, (inputs, targets))


def test_unknown_optimizer_is_refused():
    """A wrong optimizer name fails at construction, not at training time."""
    key = scimba.random.key(0)

    inputs, targets = _data(key, n_samples=8, n_points=16)
    operator = PointwiseLinearOperator(3, 2, key)
    with pytest.raises(NotImplementedError, match="unknown or unavailable optimizer"):
        NOProjector(operator, (inputs, targets), optimizer="DSGNAR")


def test_old_name_is_the_new_class():
    """The backward-compatible name is an alias, not a copy."""
    assert NOProjector is DiscreteBatchedProjector


def test_eng_direction_is_the_dense_gauss_newton_step():
    """ENG on (sample, node) rows: its direction is the dense GN one."""
    key = scimba.random.key(0)
    inputs, targets = _data(key, n_samples=4, n_points=6)
    operator = PointwiseMLPOperator(3, 2, [4], scimba.random.key(1))
    weight = 1.0
    projector = DiscreteBatchedProjector(operator, (inputs, targets), optimizer="ENG")
    batch = {"data": (inputs, targets)}
    (label, _, res, _, jac, n_rows) = DiscreteResidualRows().residual_jacobians(
        operator, batch, projector.partition, projector.combine
    )[0]
    assert n_rows == 4 * 6 * 2

    # Dense reference: jacfwd of the whole loss residual on the flat theta.
    active, frozen = projector.partition(operator)
    theta, unravel = scimba.ravel(active)

    def residual(th):
        op = projector.combine(unravel(th), frozen)
        return (scimba.vmap(op)(inputs) - targets).reshape(-1)

    jac_ref = scimba.jacfwd(residual)(theta)
    assert scimba.xp.allclose(res.reshape(-1), residual(theta))
    assert scimba.xp.allclose(jac.reshape(n_rows, -1), jac_ref, atol=1e-12)

    # The loss is w/n |r|^2: its Gauss-Newton matrix is 2 w/n J^T J.
    loss = projector.losses_function(operator, batch)["total"]
    assert scimba.xp.allclose(loss, weight * (residual(theta) ** 2).mean())

    # The optimizer's own scaled system is the loss-scaled one.
    from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
        scaled_system,
    )

    a, b = scaled_system(projector.optimizer, operator, batch)
    assert scimba.xp.allclose(a.T @ a, weight / n_rows * jac_ref.T @ jac_ref)
    assert scimba.xp.allclose((b**2).sum(), loss)


def test_eng_trains_and_reaches_rounding_level_on_a_linear_problem():
    """A realisable linear problem: a few ENG steps drive the loss to ~0."""
    key = scimba.random.key(0)
    inputs, targets = _data(key, n_samples=8, n_points=16)
    operator = PointwiseLinearOperator(3, 2, scimba.random.key(1))
    projector = DiscreteBatchedProjector(operator, (inputs, targets), optimizer="ENG")
    _, trained = projector.project(key, operator, 10, batch_size=4)
    history = trained.losses.losses_history["total"]
    assert float(history[-1]) < 1e-6 * float(history[0])


@pytest.mark.parametrize("side", ["params", "points"])
def test_eng_direction_matches_dense_jacfwd(side):
    """grad = 2 J^T r and direction = (J^T J + eps I)^-1 grad, J dense jacfwd.

    The loss is the mean of the squared residuals, so with the scaled rows
    ``r / sqrt(n)`` the Gram is ``J^T J / n``. Measured 4e-16 (gradient) and
    3e-14 (direction); tolerance 1e-9, as the continuous projector's ENG test.
    """
    eps = 1e-3
    key = scimba.random.key(0)
    inputs, targets = _data(key, n_samples=4, n_points=6)
    operator = PointwiseMLPOperator(3, 2, [4], scimba.random.key(1))
    projector = DiscreteBatchedProjector(
        operator,
        (inputs, targets),
        optimizer="ENG",
        gram_side=side,
        matrix_regularization=eps,
    )
    batch = {"data": (inputs, targets)}
    active, frozen = projector.partition(operator)
    theta, unravel = scimba.ravel(active)
    n = scimba.xp.size(targets)

    def rows(th):
        op = projector.combine(unravel(th), frozen)
        return (scimba.vmap(op)(inputs) - targets).reshape(-1) / n**0.5

    r, jac = rows(theta), scimba.jacfwd(rows)(theta)
    grad, direction, _ = scimba.jit(projector.optimizer.grad_and_precond_grad)(
        operator, batch
    )
    grad_ref = 2.0 * jac.T @ r
    direction_ref = scimba.xp.linalg.solve(
        jac.T @ jac + eps * scimba.xp.eye(scimba.xp.size(theta)), grad_ref
    )
    rel = scimba.xp.linalg.norm
    assert rel(grad - grad_ref) / rel(grad_ref) < 1e-9
    assert rel(direction - direction_ref) / rel(direction_ref) < 1e-9


def test_projectors_with_different_weights_have_different_losses():
    """Regression: the loss was memoised without its weights (silent wrong result)."""
    key = scimba.random.key(0)
    inputs, targets = _data(key, n_samples=4, n_points=6)
    operator = PointwiseMLPOperator(3, 2, [4], scimba.random.key(1))
    expected = ((scimba.vmap(operator)(inputs) - targets) ** 2).mean()
    batch = {"data": (inputs, targets)}
    values = {}
    for weight in (1.0, 2.0, 5.0):  # the first one fills the cache
        projector = DiscreteBatchedProjector(operator, (inputs, targets), weight=weight)
        values[weight] = projector.losses_function(operator, batch)["total"]
        assert scimba.xp.allclose(values[weight], weight * expected)
    # the same weight shares the compiled function
    again = DiscreteBatchedProjector(operator, (inputs, targets), weight=2.0)
    assert (
        again.losses_function
        is DiscreteBatchedProjector(
            operator, (inputs, targets), weight=2.0
        ).losses_function
    )


# ---- nodes_per_sample (row subsampling of ENG and co.) --------------------------


def _subsampling_setup(n_samples=2, n_points=2, nodes=2, **kwargs):
    """Tiny problem: M = n_points * 2 entries per sample, ``nodes`` drawn."""
    from scimba_jax.nonlinear_approximation.numerical_solvers.batched_projectors import (  # noqa: E501
        ROW_INDICES_KEY,
    )

    key = scimba.random.key(0)
    inputs, targets = _data(key, n_samples=n_samples, n_points=n_points)
    operator = PointwiseMLPOperator(3, 2, [4], scimba.random.key(1))
    projector = DiscreteBatchedProjector(
        operator, (inputs, targets), optimizer="ENG", nodes_per_sample=nodes, **kwargs
    )
    return projector, operator, inputs, targets, ROW_INDICES_KEY


def test_node_subsampling_is_unbiased_by_enumeration():
    """The mean over every draw of the rows' loss and Gram is the full one."""
    import itertools

    from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
        scaled_system,
    )

    projector, operator, inputs, targets, rows_key = _subsampling_setup(nodes=2)
    batch = (inputs, targets)
    full = projector.losses_function(operator, {"data": batch})["total"]
    n_entries = scimba.xp.size(targets[0])  # 4
    subsets = list(itertools.combinations(range(n_entries), 2))
    losses, grams = [], []
    for combo in itertools.product(subsets, repeat=inputs.shape[0]):
        sample_dict = {"data": batch, rows_key: {"data": scimba.xp.array(combo)}}
        a, b = scaled_system(projector.optimizer, operator, sample_dict)
        losses.append(b @ b)
        grams.append(a.T @ a)
    # the full Gram, from all the rows
    dense = DiscreteBatchedProjector(operator, (inputs, targets), optimizer="ENG")
    a_full, b_full = scaled_system(dense.optimizer, operator, {"data": batch})
    assert scimba.xp.allclose(scimba.xp.mean(scimba.xp.stack(losses)), full)
    assert scimba.xp.allclose(
        scimba.xp.mean(scimba.xp.stack(grams), axis=0), a_full.T @ a_full
    )
    assert scimba.xp.allclose(b_full @ b_full, full)


@pytest.mark.parametrize("side", ["params", "points"])
def test_node_subsampling_direction_matches_dense_on_the_same_rows(side):
    """grad = 2 J^T r, direction = (J^T J + eps I)^-1 grad on the drawn rows."""
    eps = 1e-3
    projector, operator, inputs, targets, rows_key = _subsampling_setup(
        n_samples=4, n_points=6, nodes=5, gram_side=side, matrix_regularization=eps
    )
    batch = {"data": (inputs, targets)}
    _, indices = projector.optimizer.evaluator.draw_row_indices(
        scimba.random.key(7), batch
    )
    assert indices["data"].shape == (4, 5)
    packed = {**batch, rows_key: indices}
    active, frozen = projector.partition(operator)
    theta, unravel = scimba.ravel(active)
    n_rows = 4 * 5

    def rows(th):
        op = projector.combine(unravel(th), frozen)
        res = (scimba.vmap(op)(inputs) - targets).reshape(4, -1)
        picked = scimba.xp.take_along_axis(res, indices["data"], axis=1)
        return picked.reshape(-1) / n_rows**0.5

    r, jac = rows(theta), scimba.jacfwd(rows)(theta)
    grad, direction, _ = scimba.jit(projector.optimizer.grad_and_precond_grad)(
        operator, packed
    )
    grad_ref = 2.0 * jac.T @ r
    direction_ref = scimba.xp.linalg.solve(
        jac.T @ jac + eps * scimba.xp.eye(scimba.xp.size(theta)), grad_ref
    )
    rel = scimba.xp.linalg.norm
    assert rel(grad - grad_ref) / rel(grad_ref) < 1e-9
    assert rel(direction - direction_ref) / rel(direction_ref) < 1e-9


def test_node_subsampling_off_is_bit_identical():
    """None, or a count of at least M, leaves the training and the key untouched."""
    key = scimba.random.key(0)
    inputs, targets = _data(key, n_samples=8, n_points=4)
    runs = []
    for nodes in (None, 100):
        operator = PointwiseMLPOperator(3, 2, [4], scimba.random.key(1))
        projector = DiscreteBatchedProjector(
            operator, (inputs, targets), optimizer="ENG", nodes_per_sample=nodes
        )
        new_key, trained = projector.project(key, operator, 5, batch_size=4)
        theta, _ = scimba.ravel(projector.partition(trained.operator)[0])
        runs.append((new_key, trained.losses.losses_history["total"], theta))
    assert (runs[0][0] == runs[1][0]).all()
    assert (runs[0][1] == runs[1][1]).all()
    assert (runs[0][2] == runs[1][2]).all()


def test_node_subsampling_trains_and_is_refused_by_native_optimizers():
    """Subsampled ENG lowers the loss; Adam does not take the option."""
    key = scimba.random.key(0)
    inputs, targets = _data(key, n_samples=8, n_points=16)
    operator = PointwiseLinearOperator(3, 2, scimba.random.key(1))
    projector = DiscreteBatchedProjector(
        operator, (inputs, targets), optimizer="ENG", nodes_per_sample=8
    )
    _, trained = projector.project(key, operator, 10, batch_size=4)
    history = trained.losses.losses_history["total"]
    assert float(history[-1]) < 1e-3 * float(history[0])
    with pytest.raises(ValueError, match="nodes_per_sample"):
        DiscreteBatchedProjector(
            operator, (inputs, targets), optimizer="Adam", nodes_per_sample=8
        )
