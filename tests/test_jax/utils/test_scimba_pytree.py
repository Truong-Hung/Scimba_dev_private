import os
import shutil

import numpy as np
import pytest
from orbax.checkpoint import v1 as ocp

import scimba
from scimba_jax.utils.scimba_pytree import (
    TRAINABLE_ATTRIBUTE,
    TRAINABLE_FIELDS_ATTRIBUTE,
    ScimbaPytree,
    StaticRef,
    ValueEquality,
    _freeze_for_key,
    _HashableArray,
    dynamic,
    static,
    trainable,
)

NDARRAY_TYPE = scimba.xp.ndarray


def test_static_is_the_escape_hatch_for_a_jnp_field():
    """`static()`: the only case the WRITING cannot express.

    The automatic rule places everything: `scimba.xp` -> children, the rest (scalars,
    strings, callables, `numpy` arrays) -> aux_data. The marker therefore serves
    one purpose: a field that holds `scimba.xp` and must still be a compile-time
    constant. It has no user in the library (measured on the whole suite); it
    is tested here so that it stays correct the day someone needs it -- and on
    that day, they should write WHY.
    """

    class Forced(ScimbaPytree):
        const = static()

        def __init__(self):
            self.const = scimba.xp.ones(3)
            self.auto = scimba.xp.zeros(2)

    obj = Forced()
    children, aux = obj.tree_flatten()

    # the marked field is NOT a leaf, the unmarked one is
    assert len(children) == 1
    assert scimba.xp.array_equal(children[0], scimba.xp.zeros(2))
    assert "const" in aux["static"]

    back = Forced.tree_unflatten(aux, children)
    assert scimba.xp.array_equal(back.const, scimba.xp.ones(3))


class DummySP(ScimbaPytree):
    """⚠ NO storage marker here: the WRITING places each field.

    `static()` is not used. A value carrying a `scimba.xp` leaf is a child; everything
    else (Python scalars, strings, callables, and `numpy` arrays -- the ones
    Python code reads) goes to aux_data. Hence `static_field01` as an
    `np.array`: that is how to write "constant, not a leaf", while
    `static_field2` receives a `scimba.xp.array` and therefore becomes dynamic.
    """

    # constants: never leaves
    static_field0 = 0
    static_field01 = np.array(0.0)
    # set in __init__
    static_field1: int
    static_field2: NDARRAY_TYPE
    static_field3: int
    learnable_field1 = dynamic()
    learnable_field2: NDARRAY_TYPE
    learnable_field3 = dynamic(scimba.xp.array(0.0))

    def __init__(
        self,
        static_field1: int = 0,
        static_field2: NDARRAY_TYPE = scimba.xp.array(0.0),
        static_field3: int = 1,
        learnable_field1: NDARRAY_TYPE = scimba.xp.array(0.0),
        learnable_field2: NDARRAY_TYPE = scimba.xp.array(0.0),
    ):
        self.static_field1 = static_field1
        self.static_field2 = static_field2
        self.static_field3 = static_field3
        self.learnable_field1 = learnable_field1
        self.learnable_field2 = learnable_field2


unmarked_static = ["static_field1", "static_field3"]


# assert jitted_m_forward._cache_size() == (cache_size + 1)


def test_ScimbaPytree__save(tmp_path):
    dsp = DummySP(
        1,
        scimba.xp.array(1.0),
        1,
        scimba.xp.array(1.0),  # dynamic
        scimba.xp.array(1.0),  # dynamic
    )

    location = str(tmp_path / "ckpt")
    expected_location = os.path.abspath(location)
    if os.path.exists(expected_location):
        shutil.rmtree(expected_location)

    dsp._save(location)
    assert os.path.exists(expected_location)

    with pytest.warns(UserWarning):
        dsp._save(location)

    assert os.path.exists(expected_location)

    shutil.rmtree(expected_location)

    dsp._save(location, metadata={"n_epochs": 10})

    ckpt_meta = ocp.metadata(expected_location)
    # print(ckpt_meta.custom_metadata)
    assert isinstance(ckpt_meta.custom_metadata, dict)
    assert "n_epochs" in ckpt_meta.custom_metadata.keys()
    assert ckpt_meta.custom_metadata["n_epochs"] == 10

    shutil.rmtree(expected_location)


def test_ScimbaPytree__load_not_exist(tmp_path):
    dsp = DummySP(
        1,
        scimba.xp.array(1.0),
        1,
        scimba.xp.array(1.0),  # dynamic
        scimba.xp.array(1.0),  # dynamic
    )

    location = str(tmp_path / "ckpt")
    expected_location = os.path.abspath(location)
    if os.path.exists(expected_location):
        shutil.rmtree(expected_location)

    with pytest.warns(UserWarning):
        success, dsp_loaded = dsp._load(location)

    assert not success
    assert isinstance(dsp_loaded, DummySP)
    assert dsp_loaded is not dsp

    assert dsp_loaded.static_field1 == dsp.static_field1
    assert scimba.xp.all(dsp_loaded.static_field2 == dsp.static_field2)
    assert dsp_loaded.static_field3 == dsp.static_field3
    assert scimba.xp.all(dsp_loaded.learnable_field1 == dsp.learnable_field1)
    assert scimba.xp.all(dsp_loaded.learnable_field2 == dsp.learnable_field2)


def test_ScimbaPytree__save__load_error(tmp_path):
    dsp = DummySP(
        1,
        scimba.xp.array(1.0),
        1,
        scimba.xp.array(1.0),  # dynamic
        scimba.xp.array(1.0),  # dynamic
    )

    dsp2 = DummySP(
        2,
        scimba.xp.array(2.0),
        2,
        scimba.xp.array([2.0, 2.0]),  # dynamic
        scimba.xp.array(2.0),  # dynamic
    )

    location = str(tmp_path / "ckpt")
    expected_location = os.path.abspath(location)
    if os.path.exists(expected_location):
        shutil.rmtree(expected_location)

    dsp._save(location)

    # with pytest.raises(ValueError):
    #     dsp2._load(location)

    with pytest.warns(UserWarning):
        success, dsp_loaded = dsp2._load(location)

    assert not success
    assert isinstance(dsp_loaded, DummySP)
    assert dsp_loaded is not dsp

    assert dsp_loaded.static_field1 == dsp2.static_field1
    assert scimba.xp.all(dsp_loaded.static_field2 == dsp2.static_field2)
    assert dsp_loaded.static_field3 == dsp2.static_field3
    assert scimba.xp.all(dsp_loaded.learnable_field1 == dsp2.learnable_field1)
    assert scimba.xp.all(dsp_loaded.learnable_field2 == dsp2.learnable_field2)

    shutil.rmtree(expected_location)


def test_equality_sees_what_the_children_hold():
    """Two objects differing only in a function held by a CHILD are not equal.

    The key compared the aux_data alone: once such an object sat whole in a
    parent's aux_data, a program compiled for one ran for the other.
    """

    class _Form(ScimbaPytree):
        def __init__(self, f):
            self.f = f

    class _Model(ScimbaPytree):
        forms = dynamic()

        def __init__(self, f):
            self.forms = {"main": _Form(f)}

    def constant(x):
        return x * 0.0

    def varying(x):
        return x

    assert _Model(constant) == _Model(constant)
    assert _Model(constant) != _Model(varying)


class _Fields(ScimbaPytree):
    def __init__(self):
        self.a = scimba.xp.ones(2)
        self.maybe = None
        self.table = np.arange(4)
        self.parts = {}


def test_a_nested_pytree_filled_in_place_is_promoted():
    """A mesh gains its float tables through `request_storage`, with no
    assignment on its parent: once the parent's classification is cached, it
    must still move from the aux_data (a compile-time constant) to the
    children."""

    class _Inner(ScimbaPytree):
        def __init__(self):
            self.table = None

    class _Outer(ScimbaPytree):
        def __init__(self):
            self.inner = _Inner()

    outer = _Outer()
    assert scimba.tree_util.tree_leaves(outer) == []
    outer.inner.table = scimba.xp.ones(3)  # in place, on the NESTED object
    assert len(scimba.tree_util.tree_leaves(outer)) == 1
    assert "inner" not in outer.tree_flatten()[1]["unmarked_static"]


def test_hashable_array_compares_and_hashes_by_bytes():
    a = _HashableArray(np.arange(3))
    assert a == _HashableArray(np.arange(3))
    assert a != _HashableArray(np.arange(4))  # shape
    assert a != _HashableArray(np.arange(3.0))  # dtype
    assert a.__eq__(np.arange(3)) is NotImplemented

    assert a._hash is None
    h = hash(a)
    assert a._hash == h  # cached by the first call ...
    assert hash(a) == h  # ... and returned by the next ones
    assert h == hash(_HashableArray(np.arange(3)))


@pytest.mark.parametrize(
    "x, y",
    [
        ([0.0, 1.0], [-0.0, 1.0]),  # equal values, different bytes
        ([np.nan, 1.0], [np.nan, 1.0]),
        ([np.nan], [-np.nan]),  # another NaN payload
        ([1 + 0j], [complex(1.0, -0.0)]),
        (np.float32([0.0, np.nan]), np.float32([-0.0, np.nan])),
    ],
)
def test_hashable_array_equal_values_hash_alike(x, y):
    """Equal wrappers have one hash, and a NaN array equals itself."""
    a, b = _HashableArray(np.asarray(x)), _HashableArray(np.asarray(y))
    assert a == a and a == b
    assert hash(a) == hash(b)


def test_freeze_for_key_ignores_dict_order_and_container_kind():
    key_1 = _freeze_for_key({"b": [np.arange(2)], "a": 1})
    key_2 = _freeze_for_key({"a": 1, "b": (np.arange(2),)})
    assert key_1 == key_2 and hash(key_1) == hash(key_2)
    assert isinstance(key_1[1][1][0], _HashableArray)
    assert key_1 != _freeze_for_key({"a": 1, "b": [np.arange(3)]})


class _Roles(ScimbaPytree):
    w = trainable(True)
    c = trainable(False, default=scimba.xp.zeros(2))
    k = static(scimba.xp.ones(2))

    def __init__(self):
        # a Python float: declared through `trainable`, so a child anyway
        self.w = 0.5


def test_trainable_instance_and_field_forms_mark_the_object():
    obj = _Roles()
    assert trainable(obj, False) is obj
    assert getattr(obj, TRAINABLE_ATTRIBUTE) is False

    assert trainable(obj, True, field="w") is obj
    trainable(obj, 0, field="c")  # the value is cast to bool
    assert getattr(obj, TRAINABLE_FIELDS_ATTRIBUTE) == {"w": True, "c": False}


def test_value_equality_needs_the_same_type_and_hashes_on_it():
    class _Act(ValueEquality, ScimbaPytree):
        def __init__(self, slope=2.0):
            self.slope = slope

    class _Other(ValueEquality, ScimbaPytree):
        def __init__(self):
            self.slope = 2.0

    assert _Act() == _Act() and _Act() != _Act(3.0)
    assert _Act().__eq__(_Other()) is NotImplemented
    assert _Act() != _Other()
    assert hash(_Act()) == hash(_Act(3.0)) == hash(_Act)


def test_static_ref_equality_hash_and_repr():
    shared = [1]
    assert StaticRef(shared) == StaticRef(shared)  # identity first
    assert StaticRef([1]) == StaticRef([1])  # then ==
    assert StaticRef([1]) != StaticRef([2])
    # `==` on arrays is elementwise, not a bool: never equal
    assert StaticRef(np.ones(2)) != StaticRef(np.ones(2))
    # arrays nested in a container: `==` raises, caught as "not equal"
    assert StaticRef({"a": np.ones(2)}) != StaticRef({"a": np.ones(2)})
    assert StaticRef(1).__eq__(1) is NotImplemented

    assert hash(StaticRef((1, 2))) == hash((1, 2))
    assert hash(StaticRef([1])) == hash(list)  # unhashable value: its type

    assert repr(StaticRef("a")) == "StaticRef('a')"


def test_scimba_pytree_equality_key_is_cached_and_hashed():
    obj = _Fields()
    key = obj._scimba_aux_key()
    assert obj._scimba_aux_key() is key  # served from the cache

    # assigning the cache itself must not drop it
    obj._scimba_aux_key_cache = key
    assert obj.__dict__["_scimba_aux_key_cache"] is key
    # any other assignment does
    obj.maybe = 1
    assert "_scimba_aux_key_cache" not in obj.__dict__

    assert hash(_Fields()) == hash(_Fields())
    assert _Fields().__eq__(DummySP()) is NotImplemented
    assert _Fields() != DummySP()


def test_ScimbaPytree_save_load_by_name_verbose(tmp_path, capsys):
    dsp = DummySP(
        1, scimba.xp.array(1.0), 1, scimba.xp.array(1.0), scimba.xp.array(1.0)
    )
    names = dict(
        scriptname="my_script.py", postfix="v", path=str(tmp_path), folder_name="out"
    )

    dsp.save(**names, metadata={"n_epochs": 3}, verbose=True)
    assert (tmp_path / "out" / "my_script_v").exists()
    out = capsys.readouterr().out
    assert "Saving DummySP" in out and "DummySP saved successfully" in out

    success, metadata = dsp.load_metadata(**names, verbose=True)
    assert success and metadata["n_epochs"] == 3
    out = capsys.readouterr().out
    assert "Loading DummySP metadata" in out
    assert "DummySP metadata loaded successfully" in out

    target = DummySP(
        2, scimba.xp.array(2.0), 2, scimba.xp.array(2.0), scimba.xp.array(2.0)
    )
    success, loaded = target.load(**names, verbose=True)
    assert success and isinstance(loaded, DummySP)
    assert scimba.xp.all(loaded.learnable_field1 == dsp.learnable_field1)
    out = capsys.readouterr().out
    assert "Loading DummySP from" in out and "DummySP loaded successfully" in out


def test_ScimbaPytree__load_metadata_failures_verbose(tmp_path, capsys):
    dsp = DummySP()

    missing = str(tmp_path / "missing")
    assert dsp._load_metadata(missing, verbose=True) == (False, {})
    assert "does not exist" in capsys.readouterr().out

    # an existing directory that is no checkpoint: orbax raises a ValueError
    empty = tmp_path / "empty"
    empty.mkdir()
    assert dsp._load_metadata(str(empty), verbose=True) == (False, {})
    assert "Incompatible structures" in capsys.readouterr().out
    assert dsp._load_metadata(str(empty), verbose=False) == (False, {})
    assert capsys.readouterr().out == ""


class _WithContext(ScimbaPytree):
    """A field, a transient context and a cache derived from static data."""

    _context = None
    _scimba_transient_fields = ("_context",)
    _scimba_static_caches = ("_scimba_table",)

    def __init__(self):
        self.w = scimba.xp.ones(3)
        self.n = 3

    def table(self):
        if "_scimba_table" not in self.__dict__:
            self.__dict__["_scimba_table"] = np.arange(self.n)
        return self.__dict__["_scimba_table"]


def test_a_transient_field_is_no_value_and_keeps_the_flatten_cache():
    obj = _WithContext()
    _, aux = scimba.tree_util.tree_flatten(obj)
    obj._context = lambda tree: tree  # set and reset around an evaluation
    assert "_scimba_flatten_cache" in obj.__dict__
    other = _WithContext()
    assert scimba.tree_util.tree_structure(obj) == scimba.tree_util.tree_structure(
        other
    )
    rebuilt = scimba.tree_util.tree_map(lambda x: x, obj)
    assert rebuilt._context is None  # the class default


@pytest.mark.skipif(scimba.get_backend() != "torch", reason="torch only")
def test_static_caches_are_handed_to_the_rebuilt_object():
    obj = _WithContext()
    table = obj.table()
    rebuilt = scimba.tree_util.tree_map(lambda x: x, obj)
    assert rebuilt.__dict__["_scimba_table"] is table
    # a cache is not a value: an object without it has the same structure
    assert scimba.tree_util.tree_structure(obj) == scimba.tree_util.tree_structure(
        _WithContext()
    )


class _Coefficient(ScimbaPytree):
    """A model whose coefficient is declared dynamic but holds a Python float."""

    value = dynamic()

    def __init__(self, value):
        self.value = value


class _Holder(ScimbaPytree):
    """A scheme-like object holding the model in an unmarked field."""

    def __init__(self, model):
        self.model = model


def test_a_nested_dynamic_float_is_a_leaf_not_a_constant():
    """An unmarked field holding a pytree with a dynamic Python float goes to
    the children: the float is traced, not compiled in.

    ⚠ It went to the aux_data (no `jnp` leaf found) and was compared there by
    the nested `__eq__`, which ignores dynamic fields: two models differing
    only by their coefficient had equal treedefs, and the executable of the
    first ran on the second. Found as a Navier-Stokes continuation solving
    Re = 100 again at Re = 400 (0 Newton iterations, 0.17 from Ghia).
    """

    @scimba.jit
    def read(holder):
        return 2.0 * holder.model.value

    assert float(read(_Holder(_Coefficient(1.0)))) == 2.0
    assert float(read(_Holder(_Coefficient(3.0)))) == 6.0
    leaves = scimba.tree_util.tree_leaves(_Holder(_Coefficient(3.0)))
    assert leaves == [3.0]


def _round_trip(obj):
    return scimba.tree_util.tree_unflatten(
        *reversed(scimba.tree_util.tree_flatten(obj))
    )


def test_flatten_caches_change_no_treedef_and_no_equality():
    """Regressions. (1) An object built directly, once compared or hashed,
    carried ``_scimba_aux_key_cache`` in its aux_data and no longer shared its
    treedef with an identical object. (2) A flattened ``ValueEquality`` object
    carried ``_scimba_*`` caches that made it unequal to a fresh one."""
    compared = _Fields()
    assert compared == _Fields()
    assert scimba.tree_util.tree_structure(compared) == scimba.tree_util.tree_structure(
        _Fields()
    )

    class _Activation(ValueEquality, ScimbaPytree):
        def __init__(self):
            self.slope = 2.0

    flattened = _Activation()
    scimba.tree_util.tree_flatten(flattened)
    assert flattened == _Activation()


def test_a_field_is_classified_again_after_an_assignment_or_an_in_place_fill():
    """Regression: the classification is cached at the first flatten; an
    assignment (both ways) or a container filled in place (a boundary condition
    added after the fact) must still move the field."""
    obj = _Fields()
    assert len(scimba.tree_util.tree_leaves(obj)) == 1
    obj.maybe = scimba.xp.zeros(3)  # None -> array: promoted to the children
    assert len(scimba.tree_util.tree_leaves(obj)) == 2
    obj.a = None  # array -> None: back to the aux_data, like a fresh object
    fresh = _Fields()
    fresh.a, fresh.maybe = None, scimba.xp.zeros(3)
    assert scimba.tree_util.tree_structure(obj) == scimba.tree_util.tree_structure(
        fresh
    )
    obj.parts["b"] = scimba.xp.ones(1)  # in place, no assignment
    assert len(scimba.tree_util.tree_leaves(obj)) == 2


def test_a_wrapper_stored_on_purpose_survives_the_round_trip():
    """Regression: the unflatten unwrapped EVERY `_HashableArray`, including one
    a class stored itself (a `StaticTable`, read through `.device` under a
    trace)."""
    from scimba_jax.linear_approximation.basis.dof_map import StaticTable

    class _Tables(ScimbaPytree):
        def __init__(self):
            self.table = StaticTable(np.arange(6).reshape(3, 2))
            self.plain = np.arange(3)

    rebuilt = _round_trip(_Tables())
    assert isinstance(rebuilt.table, StaticTable)
    assert isinstance(rebuilt.plain, np.ndarray)
