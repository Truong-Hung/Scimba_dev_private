"""Guards: a PRNG key must live as a plain dynamic (non-trainable) field.

A typed key (``scimba.random.key``, dtype ``key<fry>``) in a ``static()`` field
crashes the flatten (``np.asarray`` refuses the key dtype) and is never
persisted by orbax (the aux_data comes from the load target). The same key in
a ``trainable`` field enters the ravelled active parameters, where every
optimizer silently corrupts it. ``ScimbaPytree`` therefore refuses both, at
class-definition time for the class-level defaults and at assignment time
(including ``tree_unflatten``) for the instance values.
"""

import pytest

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, static, trainable


def test_a_static_field_refuses_a_typed_key_hidden_in_a_container():
    class WithStaticContainer(ScimbaPytree):
        cfg = static()

    obj = WithStaticContainer()
    with pytest.raises(TypeError, match="static"):
        obj.cfg = {"seed_key": scimba.random.key(0), "n": 3}


def test_a_trainable_field_refuses_a_typed_key_at_assignment():
    class WithTrainableKey(ScimbaPytree):
        k = trainable(True)

    obj = WithTrainableKey()
    with pytest.raises(TypeError, match="trainable"):
        obj.k = scimba.random.key(0)


def test_class_level_defaults_are_refused_at_class_definition():
    with pytest.raises(TypeError, match="static"):

        class BadStatic(ScimbaPytree):  # noqa: B903
            k = static(scimba.random.key(0))

    with pytest.raises(TypeError, match="trainable"):

        class BadTrainable(ScimbaPytree):  # noqa: B903
            k = trainable(True, default=scimba.random.key(0))
