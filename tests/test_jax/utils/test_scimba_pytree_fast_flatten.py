"""The eager flatten read back while the object is unchanged, never when it moved.

``ScimbaPytree.tree_flatten`` keeps its last result with an identity
signature of the fields (``_fast_flatten_record``); these tests change an
object in every way the signature must see and compare with a fresh
flatten.
"""

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree

xp = scimba.xp


class Leaf(ScimbaPytree):
    def __init__(self, value, tag="a"):
        self.value = value
        self.tag = tag


class Holder(ScimbaPytree):
    def __init__(self):
        self.weights = xp.ones(3)
        self.table = np.arange(4)
        self.items = [Leaf(xp.zeros(2)), Leaf(xp.ones(2))]
        self.options = {"k": 1}
        self.static = Leaf(2.0, "s")


def _flatten(obj):
    leaves, treedef = scimba.tree_util.tree_flatten(obj)
    return [np.asarray(x) for x in leaves], treedef


def _fresh(obj):
    """The flatten with every cache dropped."""
    for o in (obj, *obj.items, obj.static):
        for key in [k for k in o.__dict__ if k.startswith("_scimba_")]:
            o.__dict__.pop(key)
    return _flatten(obj)


def _same(a, b):
    assert a[1] == b[1]
    assert len(a[0]) == len(b[0])
    assert all(np.array_equal(x, y) for x, y in zip(a[0], b[0]))


def test_an_in_place_change_inside_a_static_nested_pytree_shows():
    # the nested object's equality key survives an in-place change of its
    # list: the outer read back checks the nested object's own signature
    h = Holder()
    h.static = Leaf([2.0], "s")
    _flatten(h)
    h.static.value.append(xp.ones(1))
    got = _flatten(h)
    _same(got, _fresh(h))
    assert any(x.shape == (1,) for x in got[0])
