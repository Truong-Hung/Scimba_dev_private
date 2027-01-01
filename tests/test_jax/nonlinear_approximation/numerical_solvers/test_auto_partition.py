"""The declarative partition: what the optimiser may move, and nothing else.

The invariant under test is a COUNT, not a gradient. A frozen array that slips
into the active set usually has a zero gradient -- and is still a disaster: it is
paid in the natural gradient's Gram at ``O(P^3)`` and, being invisible to the
residual, it is an exact null direction, so the Cholesky returns ``nan``.
Measured on the disk inverse problem before the rule existed: **1578 active reals
for a network of 337**, the extra 1241 being mesh nodes, face quadrature and
geometry. The optimiser then deformed the MESH to pass through the observations,
reaching a loss of 1e-07 with the coefficient still at its starting value.

So the test is ``n_theta == sum of the declared objects' sizes``, exactly.
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
    is_trainable,
    trainable,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)


def _size(tree):
    return sum(scimba.xp.size(leaf) for leaf in scimba.tree_util.tree_leaves(tree))


class Geometry(ScimbaPytree):
    """A stand-in for a mesh: big arrays, and nothing to learn in them."""

    def __init__(self, n_nodes=64):
        self.nodes = scimba.xp.linspace(0.0, 1.0, 2 * n_nodes).reshape(n_nodes, 2)
        self.weights = scimba.xp.ones(n_nodes)
        self.order = 2  # a genuine compile-time constant


class Scheme(ScimbaPytree):
    """Geometry, a network, and a solution vector -- one of each kind."""

    def __init__(self, key, n_nodes=64):
        self.geometry = Geometry(n_nodes)
        # ⚠ Declared, because nothing is trained by accident: there is no rule
        # by type. A module can hold frozen weights (LoRA, a fixed
        # random-feature block), so a type cannot decide for it.
        self.network = trainable(
            MLP(in_size=2, out_size=1, hidden_sizes=[8, 8], key=key)
        )
        self.dofsl = scimba.xp.zeros((16, 9, 1))


@pytest.fixture
def scheme():
    return Scheme(scimba.random.key(0))


def test_only_what_is_declared_is_trainable(scheme):
    """One criterion, declared. No rule by type."""
    assert is_trainable(scheme.network)
    assert not is_trainable(scheme.geometry)
    assert not is_trainable(scheme)
    bare = MLP(in_size=1, out_size=1, hidden_sizes=[2], key=scimba.random.key(1))

    assert not is_trainable(bare)


def test_the_active_size_is_exactly_the_network(scheme):
    """⚠ The invariant: a COUNT, not a zero gradient."""
    active, _ = auto_partition(scheme)
    assert _size(active) == _size(scheme.network)
    # And the frozen part really is the bulk here: geometry plus DOFs.
    assert _size(active) < _size(scheme) / 2


def test_no_frozen_array_reaches_the_active_set(scheme):
    """Identity, not equality: no geometry array may appear among the actives."""
    active, _ = auto_partition(scheme)
    frozen_arrays = {
        id(leaf)
        for leaf in scimba.tree_util.tree_leaves((scheme.geometry, scheme.dofsl))
    }
    assert not any(
        id(leaf) in frozen_arrays for leaf in scimba.tree_util.tree_leaves(active)
    )


def test_the_round_trip_restores_the_scheme(scheme):
    active, frozen = auto_partition(scheme)
    rebuilt = auto_combine(active, frozen)
    assert scimba.xp.allclose(rebuilt.geometry.nodes, scheme.geometry.nodes)
    assert rebuilt.geometry.order == scheme.geometry.order
    assert scimba.xp.allclose(rebuilt.dofsl, scheme.dofsl)
    assert _size(rebuilt) == _size(scheme)


def test_sharing_an_ACTIVE_leaf_is_REFUSED(scheme):
    """⚠ The multi-patch trap, and why collapsing it was the wrong answer.

    An earlier version deduplicated active leaves by identity, so five patches
    handed the SAME object reached the optimiser as ONE parameter used five
    times. That property does not survive a ``jit``: the boundary replaces the
    shared object by five distinct tracers, so the deduplication applied
    outside the traced code and not inside. Measured on four patches sharing a
    129-real network -- 129 outside, 516 inside -- and what it produced was
    ``add got incompatible shapes (1044,), (261,)`` deep in the Gram assembly,
    naming nothing.

    So it is refused, where the information still exists and the message can
    say what to do. Genuine sharing is expressed structurally: the container
    owns ONE copy (``shared_pde``), the object appears once in ``children``,
    and there is nothing left to collapse.
    """
    patches = [scheme, scheme, scheme, scheme, scheme]
    with pytest.raises(ValueError, match="ACTIVE parameter in two places"):
        auto_partition(patches)


def test_independent_copies_are_counted_once_each(scheme):
    """The counterpart: real copies are real parameters, one count each.

    ⚠ ``scimba.xp.array``, not ``scimba.xp.asarray``: on an array that is already a JAX
    array ``scimba.xp.asarray(a) is a``, so a "copy" made that way shares its leaves
    and is refused above. That exact mistake sat in
    ``dg_fem_pinn_decomposition_disk_2d.py``, described in its docstring as
    "New arrays, same aux_data", for as long as no partition looked.
    """
    patches = [scimba.tree_util.tree_map(scimba.xp.array, scheme) for _ in range(5)]
    active, frozen = auto_partition(patches)
    assert _size(active) == 5 * _size(scheme.network)
    assert _size(auto_combine(active, frozen)) == 5 * _size(scheme)


def test_the_gradient_accumulates_over_a_shared_FROZEN_leaf(scheme):
    """Sharing a FROZEN leaf stays free -- it is never a parameter.

    Which is the common case, and a legitimate one: a spatial period handed to
    a network and to each of its layers (``PeriodicGSymplecticNet``), a grid
    reused by several patches. Only the active side is refused.
    """
    trainable(scheme.network, False)
    patches = [scheme, scheme, scheme]
    active, frozen = auto_partition(patches)  # ne leve pas
    assert _size(active) == 0
    assert _size(auto_combine(active, frozen)) == 3 * _size(scheme)


def test_a_negative_marker_is_a_barrier(scheme):
    """``trainable(x, False)`` carves a network out, layers included."""
    trainable(scheme.network, False)
    active, _ = auto_partition(scheme)
    assert _size(active) == 0  # et ses couches ne se re-selectionnent pas


def test_a_positive_marker_selects_NOTHING(scheme):
    """The asymmetry, stated: marking an object active does not activate it.

    ``trainable`` is a DOOR, not a paint. A leaf is active only because the
    FIELD that holds it says so, so marking ``geometry`` selects nothing --
    ``Geometry.nodes`` and ``Geometry.weights`` declare nothing. The mark keeps
    a meaning in the other direction only, as a barrier.

    ⚠ This is exactly the accident the rule exists to make impossible: under
    the previous "inherit from the enclosing object" rule, this same call put
    128 geometry reals in ENG's Gram -- and that is how
    ``PeriodicGSymplecticNet.period``, a spatial period, became a parameter.
    """
    trainable(scheme.geometry, True)
    active, _ = auto_partition(scheme)
    assert _size(active) == _size(scheme.network)  # inchange: rien de plus


def test_gradients_flow_to_the_active_part_only(scheme):
    """The count is the contract; this checks it means what it should."""
    active, frozen = auto_partition(scheme)

    def loss(params):
        rebuilt = auto_combine(params, frozen)
        return scimba.xp.sum(rebuilt.network(scimba.xp.ones(2)) ** 2) + scimba.xp.sum(
            rebuilt.geometry.nodes
        )

    gradient = scimba.grad(loss)(active)
    assert _size(gradient) == _size(scheme.network)
    assert any(
        bool(scimba.xp.any(leaf != 0.0))
        for leaf in scimba.tree_util.tree_leaves(gradient)
    )


class Kernel(ScimbaPytree):
    """The case the whole refactor exists for: a learned width, frozen centres.

    ⚠ Declared FIELD BY FIELD, which a mark on the object cannot do: ``sigma``
    is a plain Python float and ``centers`` an array, and neither a float nor a
    container accepts ``setattr``.
    """

    sigma = trainable(True)
    centers = trainable(False)

    def __init__(self, n_centers=8, sigma=0.3):
        self.sigma = sigma
        self.centers = scimba.xp.linspace(0.0, 1.0, 2 * n_centers).reshape(n_centers, 2)
        self.order = 2  # a genuine compile-time constant, declared nowhere


def _n_theta(tree):
    """What the optimisers actually count -- see ``optimizers.py:163``."""
    return scimba.xp.size(scimba.ravel(tree)[0])


def test_a_declared_field_reaches_the_optimiser_even_as_a_plain_float():
    """``sigma`` is a Python float: without the declaration it would be static."""
    kernel = Kernel()
    active, frozen = auto_partition(kernel)
    assert _n_theta(active) == 1  # sigma, and nothing else
    assert scimba.xp.size(kernel.centers) == 16  # the bulk, and it stays out

    gradient = scimba.grad(lambda p: auto_combine(p, frozen).sigma ** 2)(active)
    assert scimba.xp.allclose(scimba.tree_util.tree_leaves(gradient)[0], 2 * 0.3)

    theta, unravel = scimba.ravel(active)
    stepped = auto_combine(unravel(theta + 1.0), frozen)
    assert scimba.xp.allclose(stepped.sigma, 1.3)
    assert scimba.xp.allclose(stepped.centers, kernel.centers)
    assert stepped.order == 2  # still static: nobody declared it


def test_a_frozen_field_stays_BATCHABLE():
    """⚠ The box the old rule had no name for, and the reason for all this.

    Before, the only way to keep an array out of the gradient was ``aux_data``,
    where it becomes a compile-time constant -- so a frozen array could not be
    batched, and every set of centres was one more treedef, hence one more
    compilation. Declared frozen, it stays in ``children``: not derived, still
    batchable.
    """
    stacked = scimba.tree_util.tree_map(
        lambda *leaves: scimba.xp.stack(leaves), Kernel(sigma=0.2), Kernel(sigma=0.5)
    )
    out = scimba.vmap(lambda k: k.sigma * k.centers.sum())(stacked)
    assert out.shape == (2,)
    assert scimba.xp.allclose(out, scimba.xp.array([0.2, 0.5]) * Kernel().centers.sum())


class _HandFlattened(ScimbaPytree):
    """A class that writes its own flatten: its children have no field names."""

    def __init__(self):
        self.dofsl = scimba.xp.ones(3)
        self.weights = scimba.xp.ones(2)

    def tree_flatten(self):
        return (self.dofsl, self.weights), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)
        obj.dofsl, obj.weights = children
        return obj


def test_a_field_role_on_a_hand_flattened_object_is_REFUSED():
    """``trainable(obj, True, field=...)`` cannot be honoured without names.

    It used to be ignored: the field stayed frozen and nothing said so.
    """
    obj = trainable(_HandFlattened(), True, field="dofsl")
    with pytest.raises(TypeError, match="per-field role"):
        auto_partition(obj)
