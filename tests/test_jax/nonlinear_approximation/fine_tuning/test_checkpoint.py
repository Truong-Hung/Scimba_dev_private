"""Save / load round trip of adapted models (orbax, through ``ScimbaPytree``).

Exact equality is asserted: the leaves are written and read back unchanged.
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning import ADAPTERS, fine_tune
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.scanned_mlp import ScannedMLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)

from .test_adapter_families import CFG, _move

jax.config.update("jax_enable_x64", True)

X = scimba.xp.array([[0.3, 0.4], [-0.2, 0.9]])


CASES = [(k, False) for k in ADAPTERS] + [(k, True) for k in ("lora", "oft", "svf")]


@pytest.mark.parametrize(("kind", "scanned"), CASES)
def test_adapted_model_round_trip(kind, scanned, tmp_path):
    """A saved adapted model is restored in a template of the same structure."""

    def build(seed):
        net = (
            ScannedMLP(2, 1, [6, 6, 6], key=scimba.random.key(seed))
            if scanned
            else MLP(2, 1, [6, 6], key=scimba.random.key(seed))
        )
        return fine_tune(net, kind, **CFG.get(kind, {}), key=scimba.random.key(seed))

    saved = _move(build(0), seed=5)
    saved._save(str(tmp_path / "ck"))
    template = build(1)  # other base weights and adapters, same structure
    assert scimba.xp.abs(scimba.vmap(template)(X) - scimba.vmap(saved)(X)).max() > 1e-6
    ok, loaded = template._load(str(tmp_path / "ck"))
    assert ok
    assert scimba.xp.array_equal(scimba.vmap(loaded)(X), scimba.vmap(saved)(X))
    assert scimba.tree_util.tree_structure(loaded) == scimba.tree_util.tree_structure(
        saved
    )
    assert n_trainable(loaded) == n_trainable(saved)
