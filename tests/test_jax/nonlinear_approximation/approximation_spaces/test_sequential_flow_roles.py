"""Sequential training of composed flows: a ROLE, not a storage location.

Density transport trains its flows one after the other -- flow ``i`` is being
learned, the ones before and after are fixed. That role changes over time, and
the previous implementation expressed it by MOVING the fixed models into
``aux_data`` (``"frozen_models": models[:idx] + models[idx+1:]``, a partition
written inside ``tree_flatten``). Two consequences, both measurable and both
tested here:

* every frozen network became a compile-time constant, written into the HLO,
  so the traced graph grew with the number of flows;
* the dispatch callables stored next to them were BOUND METHODS, which compare
  by identity, so a space that had been through one pytree round-trip never
  matched the jit cache of the original.

The roles are declared instead (``trainable(model, i == idx_current_flow)``),
every model stays in ``children``, and the invariant to hold is the same count
as everywhere else: the active reals are exactly one flow.
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_approximation_spaces import (  # noqa: E501
    DensityFlowApproximationSpace,
    DensityFlowInvertibleApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.affine_ode_layers import (  # noqa: E501
    ConstantFlowLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.coupling_layers import (  # noqa: E501
    CouplingLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleNet,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)

jax.config.update("jax_enable_x64", True)

DIM = 2
N_FLOWS = 4


def _size(tree):
    return sum(scimba.xp.size(leaf) for leaf in scimba.tree_util.tree_leaves(tree))


def _invertible_net(key):
    keys = scimba.random.split(key, 2)
    return InvertibleNet(
        size=DIM,
        conditional_size=1,
        layers_list=[
            CouplingLayer(
                size=DIM,
                conditional_size=1,
                num_splits=2,
                ode_layer_type=ConstantFlowLayer,
                hidden_sizes=[3],
                activation="relu",
                key=k,
            )
            for k in keys
        ],
    )


@pytest.fixture
def space():
    """A four-flow density space whose flows are plain MLPs."""
    keys = scimba.random.split(scimba.random.key(0), N_FLOWS)

    return DensityFlowApproximationSpace(
        dim=DIM,
        params_dim=0,
        models=[
            MLP(in_size=DIM + 1, out_size=DIM, layer_sizes=[8, 8], key=keys[i])
            for i in range(N_FLOWS)
        ],
        time_intervals=[(i * 0.1, (i + 1) * 0.1) for i in range(N_FLOWS)],
        model_type="t_x",
    )


@pytest.mark.parametrize("idx", range(N_FLOWS))
def test_the_active_size_is_exactly_one_flow(space, idx):
    """Whatever the stage, the optimiser sees one flow and nothing else."""
    space.idx_current_flow = idx
    active, _ = auto_partition(space)
    assert scimba.xp.size(scimba.ravel(active)[0]) == _size(space.models[idx])


def test_the_frozen_flows_stay_in_children(space):
    """The other flows are ARRAYS passed in, not constants baked into the HLO.

    This is the whole point of declaring the role instead of moving the object:
    what the graph carries no longer grows with the number of flows.
    """
    space.idx_current_flow = 1
    per_flow = _size(space.models[0])
    leaves = scimba.tree_util.tree_leaves(space)
    assert sum(scimba.xp.size(leaf) for leaf in leaves) >= N_FLOWS * per_flow

    _, frozen = auto_partition(space)
    assert scimba.xp.size(scimba.ravel(frozen)[0]) >= (N_FLOWS - 1) * per_flow


def test_time_intervals_is_a_leaf(space):
    """``time_intervals`` is read by JAX ops only, so it belongs in children."""
    leaves = scimba.tree_util.tree_leaves(space)
    assert any(
        isinstance(leaf, scimba.xp.ndarray) and leaf.shape == (N_FLOWS, 2)
        for leaf in leaves
    )


def test_the_round_trip_keeps_the_structure(space):
    """No bound method in ``aux_data``: a rebuilt space hits the same jit cache.

    ⚠ The failure this guards against is silent. A bound method compares by
    identity, so the treedef of a round-tripped space differed from the
    original's, and every rebuild paid a recompile without anything being
    wrong-looking.
    """
    space.idx_current_flow = 2
    before = scimba.tree_util.tree_structure(space)
    after = scimba.tree_util.tree_structure(
        scimba.tree_util.tree_map(lambda x: x, space)
    )
    assert before == after


@pytest.mark.parametrize("idx", range(N_FLOWS))
def test_combine_puts_every_flow_back(space, idx):
    """``auto_combine`` rebuilds the whole space, not just the active flow."""
    space.idx_current_flow = idx
    rebuilt = auto_combine(*auto_partition(space))
    assert rebuilt.idx_current_flow == idx
    assert len(rebuilt.models) == N_FLOWS
    for before, after in zip(space.models, rebuilt.models):
        assert _size(before) == _size(after)


def test_gradients_reach_the_current_flow_only(space):
    """The count invariant, checked the other way round: on the gradient."""
    space.idx_current_flow = 2
    x = scimba.xp.linspace(-1.0, 1.0, 5 * (DIM + 1)).reshape(5, DIM + 1)

    def loss(active, frozen):
        rebuilt = auto_combine(active, frozen)
        return sum(
            scimba.xp.sum(scimba.vmap(model)(x) ** 2) for model in rebuilt.models
        )

    active, frozen = auto_partition(space)
    grads = scimba.grad(loss)(active, frozen)
    flat = scimba.ravel(grads)[0]
    assert scimba.xp.size(flat) == _size(space.models[2])
    assert scimba.xp.any(flat != 0.0)


def test_the_invertible_space_declares_the_same_way():
    """The invertible flows follow the same rule -- one flow active per stage."""
    keys = scimba.random.split(scimba.random.key(1), 3)

    space = DensityFlowInvertibleApproximationSpace(
        dim=DIM,
        params_dim=0,
        models=[_invertible_net(k) for k in keys],
        time_intervals=[(i * 0.1, (i + 1) * 0.1) for i in range(3)],
        model_type="x_t",
    )
    for idx in range(3):
        space.idx_current_flow = idx
        active, _ = auto_partition(space)
        assert scimba.xp.size(scimba.ravel(active)[0]) == _size(space.models[idx])
