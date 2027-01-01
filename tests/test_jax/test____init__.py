import os
import time

import jax
import pytest

import scimba
import scimba_jax


def test_set_verbosity():
    scimba_jax.set_verbosity(True)
    assert scimba_jax.get_verbosity()
    scimba_jax.set_verbosity(False)
    assert not scimba_jax.get_verbosity()


def test_set_default_dtype():
    assert jax.config.read("jax_enable_x64")

    scimba_jax.set_default_dtype(scimba.xp.float32)
    assert not jax.config.read("jax_enable_x64")
    assert scimba_jax.get_default_dtype() is scimba.xp.float32
    assert scimba_jax.SCIMBA_JAX_DEFAULT_DTYPE is scimba.xp.float32

    scimba_jax.set_default_dtype(scimba.xp.float64)
    assert jax.config.read("jax_enable_x64")
    assert scimba_jax.get_default_dtype() is scimba.xp.float64
    assert scimba_jax.SCIMBA_JAX_DEFAULT_DTYPE is scimba.xp.float64

    with pytest.raises(ValueError):
        scimba_jax.set_default_dtype(scimba.xp.int64)

    assert scimba_jax.get_default_dtype() is scimba.xp.float64


def test_enable_compilation_cache(tmp_path):
    keys = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_compilation_cache_max_size",
    )
    saved = {key: getattr(jax.config, key) for key in keys}
    try:
        directory = tmp_path / "cache"
        directory.mkdir()
        for k, age in enumerate((300, 200, 100)):
            entry = directory / f"k{k}-cache"
            entry.write_bytes(b"x" * 4)
            os.utime(entry, (time.time() - age, time.time() - age))
        directory = scimba_jax.enable_compilation_cache(directory, max_size=9)
        assert directory.is_dir()
        # the oldest entry pruned to the budget, once, when enabled
        assert sorted(p.name for p in directory.iterdir()) == ["k1-cache", "k2-cache"]
        assert getattr(jax.config, "jax_compilation_cache_dir") == str(directory)
        assert getattr(jax.config, "jax_persistent_cache_min_compile_time_secs") == 0.0
        # JAX evicts nothing itself (it rescans the directory at every write)
        assert getattr(jax.config, "jax_compilation_cache_max_size") == -1
    finally:
        for key, value in saved.items():
            jax.config.update(key, value)
