"""`stack_pytrees` / `take_slot`: one jit each, the pytree structure preserved.

Also `strip_weak_types`, the other leaf-wise helper on pytrees of arrays.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.utils.scimba_pytree import (
    ScimbaPytree,
    stack_pytrees,
    strip_weak_types,
    take_slot,
)


class Pair(ScimbaPytree):
    def __init__(self, a, b, tag):
        self.a = a
        self.b = b
        self.tag = tag  # a string: aux_data, must be shared by the members


@pytest.mark.skipif(
    scimba.get_backend() != "jax",
    reason="JAX only: reads the lowered JAX program (jit(...).lower)",
)
def test_take_slot_is_the_inverse_with_a_traced_index():
    members = [Pair(scimba.xp.full(3, k), scimba.xp.eye(2) * k, "x") for k in range(3)]
    stacked = stack_pytrees(*members)
    taken = scimba.jit(take_slot)(stacked, scimba.xp.asarray(1, dtype=scimba.xp.int32))
    assert isinstance(taken, Pair)
    assert np.array_equal(taken.a, members[1].a) and np.array_equal(
        taken.b, members[1].b
    )
    # one executable serves every slot: the index is a tracer, not a static
    lowered = (
        scimba.jit(take_slot)
        .lower(stacked, scimba.xp.asarray(0, dtype=scimba.xp.int32))
        .as_text()
    )
    assert "dynamic" in lowered or "gather" in lowered


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX only: JAX weak types")
def test_strip_weak_types_makes_weak_leaves_strong_and_keeps_the_others():
    weak = scimba.xp.array(0.5)  # built from a Python float: weakly typed
    strong = scimba.xp.ones(2)
    pair = Pair(weak, strong, "x")
    assert weak.weak_type and not strong.weak_type

    out = strip_weak_types(pair)
    assert isinstance(out, Pair) and out.tag == "x"
    assert not out.a.weak_type
    assert out.a.dtype == weak.dtype and out.a == 0.5
    assert out.b is strong  # already strong: returned as it is
