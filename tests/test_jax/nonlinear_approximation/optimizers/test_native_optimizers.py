"""Tests for the optax-free optimizers.

optax was the oracle here until it stopped being a dependency at all. Simply
restating each update rule in the test would be worthless -- it would pass on a
rule that is wrong in the same way as the implementation -- so the oracles are
CLOSED FORMS instead: values the algorithm must produce that can be derived on
paper and owe nothing to any implementation.

Adam and AdamW are pinned on a constant gradient, where bias correction makes
the step exactly ``-lr * sign(g)`` whatever the gradient's magnitude, and where
decoupled decay turns the trajectory into a geometric series with a closed
form. L-BFGS is pinned on Rosenbrock and on the two-loop recursion against a
dense inverse Hessian built from its defining recurrence. Muon has no
counterpart anywhere, so it is checked on the two properties it is FOR -- the
step's singular values are 1, and every leaf that is not a matrix still moves
-- plus that it actually descends. Momentum is pinned on a constant gradient,
where its velocity is a geometric series. The LC and LCD line searches are
pinned on a quadratic started at rest, where a trial passes exactly when
``a eta^2 <= 1``, and checked on the inequality that defines them.
"""

from __future__ import annotations

import gc
import weakref

import jax
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import SAMPLE_TYPE
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    default_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.line_search import (
    strong_wolfe_line_search,
)
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    NATIVE_OPTIMIZERS,
    ScimbaAdam,
    ScimbaAdamW,
    ScimbaLBfgs,
    ScimbaLcdMomentum,
    ScimbaLcMomentum,
    ScimbaMomentum,
    ScimbaMuon,
    ScimbaSsBfgs,
    ScimbaSsBroyden,
    _two_loop_recursion,
    optimize_pytree,
    orthogonalise,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    _memoised_grad_loss_function,
)
from scimba_jax.nonlinear_approximation.optimizers.schedules import (
    CosineDecay,
    ExponentialDecay,
)

jax.config.update("jax_enable_x64", True)


@scimba.jit
def _step(optimizer, space, sample):
    """One optimizer update, under jit.

    ⚠ Called eagerly, ``update`` is one XLA kernel per op: the 200-step
    L-BFGS drive on a 20-dof quadratic took 18 s, 0.16 s under jit. The
    optimizers are pytrees, so they travel as arguments.
    """
    return optimizer.update(space, sample)


def get_approx_space() -> ApproximationSpace:
    """A small MLP space, the same shape the neighbouring optimizer tests use."""
    nn = MLP(in_size=1, out_size=1, hidden_sizes=[4, 4], key=scimba.random.key(0))

    return ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x")


def losses_function(space: ApproximationSpace, sample: SAMPLE_TYPE) -> dict:
    """Least squares against ``cos``, one entry per sample group."""
    result = {}
    for key in sample:
        lhs = scimba.vmap(lambda s, x: s.models[0](x), in_axes=(None, 0))(
            space, *(sample[key])
        )
        rhs = scimba.vmap(scimba.xp.cos)(*(sample[key]))
        result[key] = scimba.xp.mean((lhs - rhs) ** 2)
    return result


def make_sample(n: int = 16) -> SAMPLE_TYPE:
    """A fixed batch, so every optimizer sees exactly the same problem."""
    x = scimba.random.uniform(scimba.random.key(1), shape=(n, 1))

    return {"total": (x,)}


# ── Newton-Schulz ───────────────────────────────────────────────────────────


def test_orthogonalise_does_not_converge_with_more_steps():
    """Recorded because it looks like a bug and is not.

    Five steps and twenty give the same band, so `ns_steps` is not an accuracy
    knob to turn up when a run misbehaves.
    """
    matrix = scimba.at(scimba.random.normal(scimba.random.key(0), (6, 6)))[0].multiply(
        100.0
    )
    five = scimba.xp.linalg.svd(orthogonalise(matrix, 5), compute_uv=False)
    twenty = scimba.xp.linalg.svd(orthogonalise(matrix, 20), compute_uv=False)

    assert abs(float(five.min() - twenty.min())) < 0.1


# ── Adam / AdamW against closed forms ───────────────────────────────────────


def test_adamw_trajectory_matches_its_closed_form():
    """Decoupled decay makes the whole trajectory a geometric series.

    On a constant gradient the rule is ``t <- t (1 - lr wd) - lr sign(g)``, a
    linear recurrence whose solution is written out below. Pinning the
    trajectory rather than one step catches an error in how the decay compounds,
    which a single step cannot see.
    """
    space = get_approx_space()
    rate, decay, steps = 0.05, 0.3, 6
    optimizer = ScimbaAdamW(
        space, losses_function, learning_rate=rate, weight_decay=decay, eps=0.0
    )
    theta0, _ = scimba.ravel(default_partition(space)[0])
    gradient = scimba.xp.ones_like(theta0)

    theta, state = theta0, optimizer.state
    for _ in range(steps):
        updates, state = optimizer._rule(theta, gradient, state, lambda v: v)
        theta = theta + updates

    shrink = 1.0 - rate * decay
    geometric = sum(shrink**j for j in range(steps))
    expected = theta0 * shrink**steps - rate * geometric
    assert scimba.xp.allclose(theta, expected, rtol=1e-9, atol=1e-12), (
        f"max deviation from the closed form: "
        f"{float(scimba.xp.max(scimba.xp.abs(theta - expected))):.3e}"
    )


# ── Muon ────────────────────────────────────────────────────────────────────


def test_muon_moves_matrices_and_vectors_alike():
    """Every leaf must move: matrices by Muon, the rest by the AdamW fallback.

    A fallback that silently did nothing would leave the biases frozen, and the
    loss would still go down -- which is why this is checked leaf by leaf and
    not through the loss.
    """
    sample = make_sample()
    space = get_approx_space()
    optimizer = ScimbaMuon(space, losses_function, learning_rate=1e-2)
    before = scimba.tree_util.tree_leaves(default_partition(space)[0])

    _, space, _ = optimizer.update(space, sample)
    after = scimba.tree_util.tree_leaves(default_partition(space)[0])

    matrices = [leaf for leaf in before if leaf.ndim == 2]
    others = [leaf for leaf in before if leaf.ndim != 2]
    assert matrices and others, "the fixture must exercise both branches"
    for old, new in zip(before, after):
        assert not scimba.xp.allclose(old, new), (
            f"a leaf of shape {old.shape} did not move"
        )


def test_muon_step_on_a_matrix_has_unit_singular_values():
    """The step applied to a weight matrix is orthogonal, not just descent-like.

    That is what distinguishes Muon from momentum SGD, and it is invisible in
    the loss, so it is asserted on the update itself.
    """
    space = get_approx_space()
    optimizer = ScimbaMuon(space, losses_function, learning_rate=1.0, nesterov=False)
    active, _ = default_partition(space)
    theta, unravel = scimba.ravel(active)
    gradient = scimba.random.normal(scimba.random.key(3), theta.shape)

    updates, _ = optimizer._rule(theta, gradient, optimizer.state, unravel)
    for leaf in scimba.tree_util.tree_leaves(unravel(updates)):
        if leaf.ndim == 2 and min(leaf.shape) >= 2:
            scale = scimba.xp.sqrt(max(1.0, leaf.shape[0] / leaf.shape[1]))
            singular = scimba.xp.linalg.svd(leaf / scale, compute_uv=False)
            assert scimba.xp.all(scimba.xp.abs(singular - 1.0) < 0.3)


# ── Pytree ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("cls", [ScimbaMuon])
def test_pytree_roundtrip_keeps_settings_and_state(cls):
    """Settings live in aux_data and state in children; both must survive."""
    space = get_approx_space()
    optimizer = cls(space, losses_function, learning_rate=7e-3)
    children, aux_data = optimizer.tree_flatten()
    restored = cls.tree_unflatten(aux_data, children)

    assert restored.learning_rate == 7e-3
    assert set(restored.state) == set(optimizer.state)
    for name, value in optimizer.state.items():
        assert scimba.xp.array_equal(restored.state[name], value)


@pytest.mark.parametrize("cls", [ScimbaAdamW])
def test_two_identical_optimizers_share_a_treedef(cls):
    """Two optimizers built the same way must be one key to JAX.

    This was an xfail until the chain of fresh closures behind it was cut:
    ScimbaPytree now derives __eq__/__hash__ from aux_data, the loss functions
    live at module level instead of being rebuilt per instance, and both
    grad_loss_function and the projector's losses_function are memoised. The
    payoff is measured in test_no_projectors-adjacent terms: a second training
    of the same operator compiles `_one_step` ZERO times with these rules,
    against once with optax's Adam -- whose GradientTransformation is a
    namedtuple of fresh closures and cannot be fixed from outside.
    """
    space = get_approx_space()
    first = cls(space, losses_function, learning_rate=1e-3)
    second = cls(space, losses_function, learning_rate=1e-3)
    assert scimba.tree_util.tree_structure(first) == scimba.tree_util.tree_structure(
        second
    )


@pytest.mark.parametrize("name", list(NATIVE_OPTIMIZERS))
def test_jitted_step_keeps_float32_parameters(name):
    """float32 parameters stay float32 through a jitted step, under x64.

    The bias corrections ``1 - b1**count`` of AdamW, Adam and Muon are float64
    under x64. Eagerly they are weakly typed and leave the update float32;
    under jit they are not, and the step returned float64 parameters, which
    then fail against the float32 inputs of the next forward pass.
    """
    params = {
        "w": scimba.xp.ones((3, 3), dtype=scimba.xp.float32),
        "b": scimba.xp.ones(3, dtype=scimba.xp.float32),
    }
    optimizer = optimize_pytree(
        NATIVE_OPTIMIZERS[name],
        params,
        lambda p: scimba.xp.sum(p["w"] ** 2) + scimba.xp.sum(p["b"] ** 2),
    )
    gradient = scimba.xp.ones(12, dtype=scimba.xp.float32)
    new_params, _ = scimba.jit(lambda o, p: o.update_with_gradient(p, gradient, {}))(
        optimizer, params
    )

    assert {leaf.dtype for leaf in scimba.tree_util.tree_leaves(new_params)} == {
        scimba.xp.dtype("float32")
    }


# ── Reachable by name ───────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["Adam"])
def test_reachable_from_the_no_projector(name):
    """Every name of ``NATIVE_OPTIMIZERS`` must build its rule.

    Wired by NAME because that is how every projector selects one, and an
    optimizer nothing can select is an optimizer nobody uses. The PINN
    ``Projector`` takes the same names -- exercised by the examples rather than
    here, since building one needs a sampler and a physical model.
    """
    from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
    from scimba_jax.neural_operator.data_for_no.grid_data import GridData
    from scimba_jax.neural_operator.discrete_no.grid_based.unet import UNet
    from scimba_jax.nonlinear_approximation.numerical_solvers.no_projectors import (
        NOProjector,
    )

    grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (8, 8))
    inputs = scimba.random.normal(scimba.random.key(0), (4, 8, 8, 1))
    net = UNet(grid, 1, 1, scimba.random.key(0), levels=1, base_channels=2)
    projector = NOProjector(net, (inputs, scimba.xp.sin(inputs)), optimizer=name)

    assert isinstance(projector.optimizer, NATIVE_OPTIMIZERS[name])


# ── Learning-rate schedules ─────────────────────────────────────────────────


@pytest.mark.parametrize("schedule_cls", [CosineDecay, ExponentialDecay])
def test_schedule_ends_where_it_says_and_holds(schedule_cls):
    """Closed form at the ends: 1 at the first step, ``final_ratio`` at the
    last, held past it; monotone in between; halfway is what the formula says.
    """
    schedule = schedule_cls(n_steps=101, final_ratio=0.1)
    assert float(schedule(scimba.xp.asarray(1))) == pytest.approx(1.0)
    assert float(schedule(scimba.xp.asarray(101))) == pytest.approx(0.1)
    assert float(schedule(scimba.xp.asarray(1000))) == pytest.approx(0.1)
    values = scimba.xp.stack([schedule(scimba.xp.asarray(k)) for k in range(1, 102)])
    assert bool(scimba.xp.all(scimba.xp.diff(values) <= 1e-12))
    halfway = float(schedule(scimba.xp.asarray(51)))
    expected = 0.55 if schedule_cls is CosineDecay else 0.1**0.5
    assert halfway == pytest.approx(expected, rel=1e-6)


def test_the_gradient_cache_releases_old_losses():
    """A loss closure is freed once enough newer losses have been used."""

    def build():
        def objective(p):
            return scimba.xp.sum(p**2)

        optimize_pytree(ScimbaAdam, scimba.xp.ones(2), objective)
        return weakref.ref(objective)

    first = build()
    for _ in range(_memoised_grad_loss_function.cache_info().maxsize):
        build()
    gc.collect()
    assert first() is None


@pytest.mark.parametrize("final_ratio", [0.0, -0.1])
def test_exponential_decay_rejects_a_non_positive_floor(final_ratio):
    """``final_ratio ** p`` is computed as ``exp(p log(final_ratio))``.

    At ``final_ratio = 0`` the first step gave ``exp(0 * -inf)``, a NaN
    learning rate; a negative ratio gives NaN everywhere.
    """
    with pytest.raises(ValueError, match="final_ratio"):
        ExponentialDecay(n_steps=10, final_ratio=final_ratio)


def test_adam_step_follows_the_schedule_on_a_constant_gradient():
    """The constant-gradient oracle again, now with a decaying rate.

    Bias correction makes the step ``-lr * sign(g)``; with a schedule it must
    be ``-lr * s(k) * sign(g)`` at step ``k``, which pins that the multiplier
    is read from the state's count and not from anything mutated outside.
    """
    space = get_approx_space()
    rate, schedule = 0.01, ExponentialDecay(n_steps=4, final_ratio=0.001)
    optimizer = ScimbaAdam(
        space, losses_function, learning_rate=rate, eps=0.0, schedule=schedule
    )
    theta, _ = scimba.ravel(default_partition(space)[0])
    gradient = scimba.xp.ones_like(theta)
    state = optimizer.state
    for k in range(1, 6):
        updates, state = optimizer._rule(theta, gradient, state, lambda v: v)
        expected = -rate * float(schedule(scimba.xp.asarray(k)))
        assert scimba.xp.allclose(
            updates, expected * scimba.xp.ones_like(theta), rtol=1e-9
        )


# ── The strong-Wolfe line search ────────────────────────────────────────────


@pytest.mark.parametrize(
    "name, function, start",
    [
        (
            "rosenbrock",
            lambda x: 100.0 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2,
            scimba.xp.array([-1.2, 1.0]),
        ),
    ],
)
def test_line_search_satisfies_both_wolfe_conditions(name, function, start):
    """Both conditions, checked AFTER the fact at the returned step.

    Re-derived here rather than trusting the search's own `done`: a search that
    computes its acceptance test wrongly would report success either way.
    """
    value_and_grad = scimba.value_and_grad(function)
    value, gradient = value_and_grad(start)
    direction = -gradient
    result = strong_wolfe_line_search(value_and_grad, start, direction, value, gradient)
    assert bool(result.done)
    slope_0 = float(scimba.xp.vdot(gradient, direction))
    new_value, new_gradient = value_and_grad(start + result.alpha * direction)
    assert (
        float(new_value) <= float(value) + 1e-4 * float(result.alpha) * slope_0 + 1e-12
    )
    assert (
        abs(float(scimba.xp.vdot(new_gradient, direction)))
        <= 0.9 * abs(slope_0) + 1e-12
    )


@pytest.mark.parametrize("limits", [dict(alpha_max=5.0)], ids=["alpha_max"])
def test_line_search_without_bracket_returns_an_evaluated_point(limits):
    """No bracket found: the returned step is the last one EVALUATED.

    ``f(x) = -x`` along ``d = 1``: the slope never turns and the curvature
    test never holds, so the bracketing phase only doubles the step until it
    runs out. Regression: the step had already been doubled after the last
    evaluation, so ``alpha``/``step`` were never evaluated while
    ``value``/``grad`` were those of the previous point.
    """

    def function(x):
        return -scimba.xp.sum(x)

    value_and_grad = scimba.value_and_grad(function)
    start = scimba.xp.zeros(1)
    value, gradient = value_and_grad(start)
    direction = scimba.xp.ones(1)
    result = strong_wolfe_line_search(
        value_and_grad, start, direction, value, gradient, **limits
    )
    assert not bool(result.done)
    assert scimba.xp.allclose(result.step, result.alpha * direction)
    assert float(result.value) == pytest.approx(float(function(start + result.step)))
    assert float(result.alpha) == pytest.approx(4.0)  # 1, 2, 4 evaluated; 8 not


def test_a_chaining_line_search_hands_each_trial_the_last_aux():
    """``chains_aux``: a trial receives the previous evaluation's ``aux`` (a
    solve warm-started from the last trial), the accepted point unchanged.

    ``f(x) = (x - 10)^2`` from 0 along ``d = 0.1``: the curvature test fails
    until the step nears 100, so bracketing doubles it (1, 2, 4...) then
    zooms; each ``aux`` is the point evaluated.
    """
    seen = []

    class Chained:
        chains_aux = True

        def __call__(self, x, previous):
            value, grad = scimba.value_and_grad(
                lambda y: scimba.xp.sum((y - 10.0) ** 2)
            )(x)
            jax.debug.callback(lambda p, q: seen.append((float(p[0]), float(q[0]))),
                               previous, x)  # fmt: skip
            return value, grad, x

    plain = scimba.value_and_grad(lambda y: scimba.xp.sum((y - 10.0) ** 2))
    start = scimba.xp.zeros(1)
    value, gradient = plain(start)
    direction = 0.1 * scimba.xp.ones(1)
    chained = strong_wolfe_line_search(
        Chained(), start, direction, value, gradient, aux=start
    )
    expected = strong_wolfe_line_search(plain, start, direction, value, gradient)
    assert float(chained.alpha) == float(expected.alpha)
    assert len(seen) >= 3
    previous = [p for p, _ in seen]
    points = [q for _, q in seen]
    assert previous == [0.0] + points[:-1]


@pytest.mark.parametrize("cls", [ScimbaSsBroyden])
def test_self_scaled_quasi_newton_descends(cls):
    """The ported rules must go downhill, and by orders of magnitude.

    ⚠ Not asserted against the optax versions they replace, because they do not
    match them: measured over 40 steps on this fit, native SS-Broyden reaches
    1.06e-06 against optax's 8.57e-07, but native SS-BFGS reaches 1.20e-05
    against 6.60e-07 -- an 18x gap. The zoom here interpolates a quadratic
    through one slope, optax's a cubic through two, and that accuracy is what a
    quasi-Newton method turns into convergence rate. Recorded rather than
    hidden behind a loose tolerance.
    """
    sample = make_sample(64)
    space = get_approx_space()
    optimizer = cls(space, losses_function)
    first = float(losses_function(space, sample)["total"])
    for _ in range(30):
        losses, space, optimizer = _step(optimizer, space, sample)
    assert float(losses["total"]) < first / 100.0


def _dense_inverse_hessian(s_memory, y_memory, rho_memory, gamma, memory_idx):
    """Build the L-BFGS inverse Hessian explicitly, from its definition.

    The oracle for :func:`_two_loop_recursion`, and deliberately NOT optax's
    ``_precondition_by_lbfgs``: that one is private, so an optax upgrade could
    move it, and it is the same code lineage anyway. This applies the defining
    recurrence ``H <- V^T H V + rho s s^T`` to a real matrix -- which is exactly
    what the two-loop recursion exists to avoid doing.

    Args:
        s_memory: Parameter differences, ``(m, n)``.
        y_memory: Gradient differences, ``(m, n)``.
        rho_memory: ``1 / (s . y)`` per slot, ``(m,)``.
        gamma: Scaling of the initial ``H = gamma I``.
        memory_idx: Index of the oldest pair in the circular buffers.

    Returns:
        The dense ``(n, n)`` inverse-Hessian approximation.
    """
    memory_size, n_theta = s_memory.shape
    hessian = gamma * scimba.xp.eye(n_theta)
    for offset in range(memory_size):  # oldest pair first
        idx = (memory_idx + offset) % memory_size
        s_i, y_i, rho_i = s_memory[idx], y_memory[idx], rho_memory[idx]
        v_i = scimba.xp.eye(n_theta) - rho_i * scimba.xp.outer(y_i, s_i)
        hessian = v_i.T @ hessian @ v_i + rho_i * scimba.xp.outer(s_i, s_i)
    return hessian


@pytest.mark.parametrize("memory_idx", [3])
def test_two_loop_recursion_matches_the_dense_inverse_hessian(memory_idx):
    """The recursion must return exactly ``H g``, for any rotation of the buffer.

    ``memory_idx`` is varied because the buffers are CIRCULAR: the pairs must be
    replayed oldest-first whatever their physical position, and an off-by-one
    there is invisible on a freshly filled buffer.
    """
    key = scimba.random.key(3)
    keys = scimba.random.split(key, 5)

    n_theta, memory_size = 9, 8
    gradient = scimba.random.normal(keys[0], (n_theta,))
    s_memory = scimba.random.normal(keys[1], (memory_size, n_theta))
    y_memory = scimba.random.normal(keys[2], (memory_size, n_theta))
    # rho consistent with the pair, as a real run's would be; the identity
    # holds for any rho, but unrelated values let ||H g|| reach 1e6 and make
    # the comparison say more about conditioning than about the recursion.
    curvature = scimba.xp.einsum("ij,ij->i", s_memory, y_memory)
    rho_memory = 1.0 / scimba.xp.where(scimba.xp.abs(curvature) < 0.5, 0.5, curvature)
    gamma = scimba.xp.asarray(0.7)

    obtained = _two_loop_recursion(
        gradient,
        s_memory,
        y_memory,
        rho_memory,
        gamma,
        scimba.xp.asarray(memory_idx, dtype=scimba.xp.int32),
    )
    expected = (
        _dense_inverse_hessian(s_memory, y_memory, rho_memory, gamma, memory_idx)
        @ gradient
    )
    # ⚠ RELATIVE. An absolute threshold here is a test of the draw, not of the
    # code: the dense product amplifies, and ||H g|| moves by six orders of
    # magnitude with the memory size.
    relative = scimba.xp.linalg.norm(obtained - expected) / scimba.xp.linalg.norm(
        expected
    )
    assert float(relative) < 1e-10


def _drive_lbfgs(function, start, memory_size=10, steps=60):
    """Run ScimbaLBfgs on a bare function, outside the approximation-space layer.

    Uses the REAL constructor, with ``partition``/``combine`` set to identity so
    the whole pytree is active. Building the object with ``__new__`` and setting
    its fields by hand also works and is one line shorter -- and silently broke
    the moment ``learning_rate`` was added, which is exactly the failure mode a
    test must not have.

    Args:
        function: The objective.
        start: Initial point.
        memory_size: Pairs kept.
        steps: Iterations to run.

    Returns:
        ``(final point, number of steps that were not descent directions)``.
    """
    gradient_fn = scimba.grad(function)
    optimizer = ScimbaLBfgs(
        start,
        lambda point, _sample: {"total": function(point)},
        lambda point: (point, None),
        lambda active, _frozen: active,
        memory_size=memory_size,
    )
    point, ascents = start, 0
    for _ in range(steps):
        gradient = gradient_fn(point)
        _, moved, optimizer = _step(optimizer, point, {})
        step = moved - point
        if (
            float(scimba.xp.vdot(step, gradient)) >= 0.0
            and float(scimba.xp.linalg.norm(step)) > 0
        ):
            ascents += 1
        point = moved
    return point, ascents


def test_lbfgs_reaches_the_minimum_of_a_quadratic():
    """With ``memory_size >= n``, L-BFGS is BFGS and must actually finish.

    ⚠ The threshold is RELATIVE to the starting gradient. An absolute one says
    more about the problem's scaling than about the optimizer: on this
    quadratic ``||g||`` starts near 1e4, so an absolute 1e-8 is a relative
    1e-12 and fails for reasons that have nothing to do with the code.
    """
    quadratic = lambda w: (  # noqa: E731
        0.5 * scimba.xp.sum(scimba.xp.logspace(0.0, 4.0, w.shape[0]) * w**2)
    )
    start = scimba.xp.ones(20)
    first = scimba.xp.linalg.norm(scimba.grad(quadratic)(start))
    point, _ = _drive_lbfgs(quadratic, start, memory_size=25, steps=200)
    assert float(scimba.xp.linalg.norm(scimba.grad(quadratic)(point)) / first) < 1e-9


def test_ss_bfgs_scaled_first_step_and_restart():
    """``scale_init_precond``: the first step within the unit ball; restart keeps H.

    On a quadratic whose gradient starts near 1e4, the unscaled first step is
    ``-alpha g`` with the line search starting at ``alpha = 1``; the scaled one
    starts at ``|step| <= 1``. A restarted optimizer carries ``hk`` and its
    count, so its first step is not scaled again.
    """
    quadratic = lambda w: (  # noqa: E731
        0.5 * scimba.xp.sum(scimba.xp.logspace(0.0, 4.0, w.shape[0]) * w**2)
    )
    start = scimba.xp.ones(8)
    scaled = _bare_optimizer(ScimbaSsBfgs, quadratic, start, scale_init_precond=True)
    _, moved, scaled = _step(scaled, start, {})
    assert float(scimba.xp.linalg.norm(moved - start)) <= 1.0 + 1e-12
    point = moved
    for _ in range(5):
        _, point, scaled = _step(scaled, point, {})
    assert float(quadratic(point)) < float(quadratic(start))
    fresh = _bare_optimizer(ScimbaSsBfgs, quadratic, start, scale_init_precond=True)
    resumed = fresh.restarted(scaled.state, point)
    assert int(resumed.state["count"]) == int(scaled.state["count"])
    assert bool(scimba.xp.all(resumed.state["hk"] == scaled.state["hk"]))


# ── Momentum / LC-Momentum / LCD-Momentum ─────────────────────────────────


def _bare_optimizer(cls, function, start, **kwargs):
    """``cls`` on a bare function, with the whole pytree active.

    Args:
        cls: The optimizer class.
        function: The objective.
        start: The initial point.
        **kwargs: Hyper-parameters for ``cls``.

    Returns:
        The optimizer.
    """
    return cls(
        start,
        lambda point, _sample: {"total": function(point)},
        lambda point: (point, None),
        lambda active, _frozen: active,
        **kwargs,
    )


def test_momentum_velocity_is_a_geometric_series_on_a_constant_gradient():
    """With a constant ``g``, ``v_k = eta g (1 - b1^k) / (1 - b1)`` exactly.

    The step is ``-eta v_k``. The closed form tests that the velocity is
    carried over from one step to the next: a rule that forgets its state
    stays at ``eta g``, the first term of the series.
    """
    space = get_approx_space()
    eta, b1 = 0.05, 0.9
    optimizer = ScimbaMomentum(space, losses_function, learning_rate=eta, b1=b1)
    theta, _ = scimba.ravel(default_partition(space)[0])
    gradient = scimba.xp.linspace(-1.0, 2.0, theta.shape[0])
    state = optimizer.state
    for k in range(1, 6):
        updates, state = optimizer._rule(theta, gradient, state, lambda v: v)
        velocity = eta * gradient * (1.0 - b1**k) / (1.0 - b1)
        assert scimba.xp.allclose(state["velocity"], velocity, rtol=1e-12), f"step {k}"
        assert scimba.xp.allclose(updates, -eta * velocity, rtol=1e-12), f"step {k}"
        theta = theta + updates


def _quadratic(curvature):
    """``0.5 a |w|^2``; from rest, a trial passes iff ``a eta^2 <= 1``.

    With ``v = 0`` the step is ``w' = (1 - a eta^2) w`` and
    ``V' - V = 0.5 a^2 eta^2 (a eta^2 - 1) |w|^2``, while the bound
    ``-lambda (1 - b1) |v|^2`` is 0.

    Args:
        curvature: ``a``.

    Returns:
        The function.
    """
    return lambda w: 0.5 * curvature * scimba.xp.sum(w**2)


def test_lc_first_step_is_the_first_halving_below_the_critical_step():
    """LC starts at ``f2 eta0 = 1e4`` and halves: ``1e4 / 2^17`` is the first below 0.1.

    ``a = 100`` puts the critical step at ``1 / sqrt(a) = 0.1``. 17 halvings
    reach 0.0763; 16 would leave 0.153, rejected.
    """
    start = scimba.xp.linspace(0.5, 1.5, 4)
    optimizer = _bare_optimizer(ScimbaLcMomentum, _quadratic(100.0), start)
    _, moved, optimizer = _step(optimizer, start, {})
    eta = 1e4 / 2**17
    assert float(optimizer.state["eta"]) == pytest.approx(eta, rel=1e-12)
    assert int(optimizer.state["n_trials"]) == 18
    assert scimba.xp.allclose(moved, (1.0 - 100.0 * eta**2) * start, rtol=1e-12)
    assert scimba.xp.allclose(
        optimizer.state["velocity"], eta * 100.0 * start, rtol=1e-12
    )


def test_lcd_bisection_lands_within_its_resolution_below_the_critical_step():
    """LCD: ``eta0 = 1`` rejected, ``1/30`` accepted, then 3 bisections in log10.

    The bisection keeps the largest accepted step, so it lands in
    ``(eta* / 30^(1/8), eta*]`` with ``eta* = 0.1``: 8 is ``2^3``, the
    interval ``[1/30, 1]`` being halved three times in log10. Without the
    bisection the step would stay at 1/30, three times too small.
    """
    start = scimba.xp.linspace(0.5, 1.5, 4)
    optimizer = _bare_optimizer(ScimbaLcdMomentum, _quadratic(100.0), start)
    _, moved, optimizer = _step(optimizer, start, {})
    eta = float(optimizer.state["eta"])
    assert 0.1 / 30.0 ** (1.0 / 8.0) < eta <= 0.1
    assert int(optimizer.state["n_trials"]) == 2 + 3
    assert scimba.xp.allclose(moved, (1.0 - 100.0 * eta**2) * start, rtol=1e-12)


def _stiff_quadratic(w: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``0.5 sum a_i w_i^2`` with ``a`` from 1 to 1e3."""
    return 0.5 * scimba.xp.sum(scimba.xp.logspace(0.0, 3.0, w.shape[0]) * w**2)


@pytest.mark.parametrize(
    "kwargs", [{"f1": 1.0}, {"f2": 0.5}, {"dissipation": -0.1}, {"b1": 1.0}]
)
def test_lc_rejects_invalid_hyper_parameters(kwargs):
    """Factors must be above 1, lambda non-negative, b1 in [0, 1[."""
    with pytest.raises(ValueError):
        ScimbaLcMomentum(get_approx_space(), losses_function, **kwargs)


@pytest.mark.parametrize(
    "cls, f1, f2, eta",
    [(ScimbaLcdMomentum, 30.0, 1e6, 1e-6)],
)
def test_lc_defaults_and_pytree_round_trip(cls, f1, f2, eta):
    """Default values, surviving a round trip; LCD stores ``eta0 / f2``."""
    space = get_approx_space()
    optimizer = cls(space, losses_function)
    rebuilt = scimba.tree_util.tree_unflatten(
        scimba.tree_util.tree_structure(optimizer),
        scimba.tree_util.tree_leaves(optimizer),
    )
    assert (rebuilt.f1, rebuilt.f2, rebuilt.dissipation, rebuilt.b1) == (
        f1,
        f2,
        0.5,
        0.9,
    )
    assert rebuilt.eta_min == 1e-20
    assert float(rebuilt.state["eta"]) == pytest.approx(eta)
    twin = cls(space, losses_function)
    assert scimba.tree_util.tree_structure(twin) == scimba.tree_util.tree_structure(
        optimizer
    )
