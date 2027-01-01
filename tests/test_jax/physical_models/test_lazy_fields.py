"""`LazyFields`: what a flux receives as ``fields``, evaluated on first read only."""

import pytest

import scimba
from scimba_jax.physical_models.abstract_field_model import LazyFields


def _fields(calls):
    def make(name):
        def f(x):
            calls.append(name)
            return x * {"A": 2.0, "f": 3.0}[name]

        return f

    return {"A": make("A"), "f": make("f")}


def test_a_field_is_evaluated_on_its_first_read_and_once():
    calls = []
    fields = LazyFields(_fields(calls), lambda f: f(scimba.xp.array(1.5)))
    assert calls == []
    assert float(fields["A"]) == 3.0
    assert float(fields["A"]) == 3.0
    assert calls == ["A"]  # `f` never asked for, `A` computed once


def test_the_mapping_interface_of_the_dict_it_replaces():
    calls = []
    fields = LazyFields(_fields(calls), lambda f: f(scimba.xp.array(1.0)))
    assert "A" in fields and "f" in fields and "h_face" not in fields
    assert calls == []  # membership does not evaluate
    fields["h_face"] = 0.25
    assert fields["h_face"] == 0.25 and "h_face" in fields
    assert fields.get("missing") is None
    assert set(fields) == {"A", "f", "h_face"} and len(fields) == 3
    assert calls == []  # neither does iteration
    with pytest.raises(KeyError):
        fields["missing"]


def test_a_stored_value_wins_over_the_declared_field():
    calls = []
    fields = LazyFields(_fields(calls), lambda f: f(scimba.xp.array(1.0)))
    fields["A"] = "overridden"
    assert fields["A"] == "overridden" and calls == []
    del fields["A"]
    assert "A" not in fields
