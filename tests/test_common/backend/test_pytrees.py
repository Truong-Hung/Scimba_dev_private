"""Pytrees on both backends: tree functions (None is an empty subtree), registered
classes through grad / vmap / jit, ravel, and the Jacobian idiom of the evaluators."""

import numpy as np
import pytest
import torch
import torch._dynamo
from torch._dynamo.utils import counters

import scimba


@scimba.register_pytree_node_class
class Layer:
    """Stand-in for a ScimbaPytree: array leaves, a None field, static data."""

    def __init__(self, w, b, extra, activation):
        self.w, self.b, self.extra, self.activation = w, b, extra, activation

    def tree_flatten(self):
        return (self.w, self.b, self.extra), (self.activation,)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)

    def __call__(self, x):
        h = self.w @ x + self.b
        return scimba.xp.tanh(h) if self.activation == "tanh" else scimba.xp.sin(h)


rng = np.random.default_rng(4)
W, BIAS = rng.standard_normal((3, 2)), rng.standard_normal(3)
PTS = rng.standard_normal((5, 2))


def layer(activation="tanh"):
    return Layer(scimba.xp.asarray(W), scimba.xp.asarray(BIAS), None, activation)


def loss(model, pts):
    return scimba.xp.mean(scimba.vmap(model)(pts) ** 2)


def fields(model):
    return [model.w, model.b, model.extra]


def test_tree_functions_treat_none_as_an_empty_subtree(both):
    tree = {"a": None, "b": [np.ones(2), None, (np.arange(3.0),)]}

    def case(t):
        leaves, treedef = scimba.tree_flatten(t)
        rebuilt = scimba.tree_unflatten(treedef, [2 * leaf for leaf in leaves])
        assert rebuilt["a"] is None and rebuilt["b"][1] is None
        assert scimba.tree_structure(t) == treedef
        mapped = scimba.tree_map(lambda u, v: u + v, t, t)
        return leaves, rebuilt["b"][0], mapped["b"][2][0], len(scimba.tree_leaves(t))

    both(case, tree)


def test_grad_of_a_registered_class_returns_the_class(both):
    def case(pts):
        g = scimba.grad(loss)(layer(), pts)
        assert isinstance(g, Layer) and g.extra is None and g.activation == "tanh"
        return fields(g)

    both(case, PTS)


def test_vmap_over_stacked_models(both):
    def case(pts):
        models = [
            layer(),
            Layer(2 * scimba.xp.asarray(W), scimba.xp.asarray(BIAS), None, "tanh"),
        ]
        stacked = scimba.tree_map(lambda *xs: scimba.xp.stack(xs), *models)
        return scimba.vmap(loss, in_axes=(0, None))(stacked, pts)

    both(case, PTS)


def test_jit_with_a_model_argument(both):
    both(lambda pts: scimba.jit(loss)(layer(), pts), PTS)


def test_identical_models_share_one_compilation_on_torch(monkeypatch):
    monkeypatch.setenv("SCIMBA_TORCH_COMPILE", "all")
    scimba.set_backend("torch")
    torch._dynamo.reset()
    counters.clear()
    try:
        f = scimba.jit(loss)
        pts = torch.as_tensor(PTS)
        f(layer(), pts)
        f(layer(), pts)  # another object, same structure and static data
        assert len(f._cache) == 1 and counters["stats"]["unique_graphs"] == 1
        f(layer("sin"), pts)  # other static data: another compilation
        assert len(f._cache) == 2
    finally:
        scimba.set_backend("jax")


def test_ravel(both):
    tree = {
        "a": rng.standard_normal((2, 3)),
        "b": rng.standard_normal(4).astype(np.float32),
    }

    def case(t):
        flat, unravel = scimba.ravel(t)
        back = unravel(2 * flat)
        assert str(back["b"].dtype).endswith("float32")
        return flat, back

    both(case, tree)
    both(lambda pts: scimba.ravel(layer())[0], PTS)


def test_parameter_jacobian_by_the_evaluator_idiom(both):
    """jacrev per point, leaves side by side, vmapped: what evaluators.py does."""

    def flatten_jacobian(jacobian, size):
        return scimba.xp.concatenate(
            [leaf.reshape(size, -1) for leaf in scimba.tree_leaves(jacobian)], axis=1
        )

    def case(pts):
        model = layer()
        per_point = scimba.jacrev(lambda m, x: m(x))
        return scimba.vmap(lambda x: flatten_jacobian(per_point(model, x), 3))(pts)

    out = both(case, PTS)
    assert out.shape == (5, 3, 6 + 3)


def test_is_array():
    for name in ("jax", "torch"):
        scimba.set_backend(name)
        assert scimba.is_array(scimba.xp.ones(2)) and not scimba.is_array(np.ones(2))
    scimba.set_backend("jax")


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_registration_reaches_backends_selected_later(name):
    @scimba.register_pytree_node_class
    class Late:
        def __init__(self, v):
            self.v = v

        def tree_flatten(self):
            return (self.v,), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(*children)

    scimba.set_backend(name)
    try:
        assert len(scimba.tree_leaves(Late(scimba.xp.ones(2)))) == 1
    finally:
        scimba.set_backend("jax")


def test_dict_keys_are_sorted_as_in_jax(both):
    """Two dicts built in different orders have one structure (JAX sorts keys)."""

    def case(a, b):
        first = {"total": a, "interior": b}
        second = {"interior": b, "total": a}
        assert scimba.tree_structure(first) == scimba.tree_structure(second)
        assert list(scimba.tree_unflatten(scimba.tree_structure(first), [0, 1])) == [
            "interior",
            "total",
        ]
        return scimba.tree_leaves(first)

    both(case, np.ones(2), np.zeros(3))


def test_unravel_of_a_single_dtype_does_not_cast_back(both):
    """JAX casts back only mixed dtypes: scaled integer leaves come back as floats."""

    def case(i):
        flat, unravel = scimba.ravel({"i": i})
        return unravel(flat * 0.9)

    both(case, np.array([1, 2]))
