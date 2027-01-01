"""Helpers: run one function written with scimba on both backends."""

import jax
import numpy as np
import pytest
import torch

import scimba

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def restore_backend():
    """Each test leaves the backend and the torch compile mode it found.

    Tests here switch backends and end on ``set_backend("jax")``; in a run of
    the whole suite under torch, the next tests of the worker then mixed torch
    arrays with JAX (hundreds of failures, none when run apart).
    """
    from scimba._backends import _torch

    previous, mode = scimba.get_backend(), _torch._torch_compile_mode
    yield
    scimba.set_backend(previous)
    _torch._torch_compile_mode = mode  # set_torch_compile overrides the env


def to_backend(tree):
    """numpy leaves -> arrays of the active backend."""
    if isinstance(tree, dict):
        return {k: to_backend(v) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(to_backend(v) for v in tree)
    if isinstance(tree, np.ndarray):
        return scimba.xp.asarray(tree)
    return tree


def to_numpy(tree):
    if isinstance(tree, dict):
        return {k: to_numpy(v) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return [to_numpy(v) for v in tree]
    if isinstance(tree, torch.Tensor):
        return tree.cpu().detach().numpy()
    if isinstance(tree, jax.Array):
        return np.asarray(tree)
    return tree


def assert_tree_close(a, b, rtol=1e-10, atol=1e-12):
    if a is None or b is None:
        assert a is None and b is None
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        for k in a:
            assert_tree_close(a[k], b[k], rtol, atol)
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        for u, v in zip(a, b, strict=True):
            assert_tree_close(u, v, rtol, atol)
    else:
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, (a.shape, b.shape)
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def run_both(case, *inputs):
    """Run ``case(*inputs)`` on each backend, compare, and return the JAX result."""
    out = {}
    try:
        for name in ("jax", "torch"):
            scimba.set_backend(name)
            out[name] = to_numpy(case(*to_backend(inputs)))
    finally:
        scimba.set_backend("jax")
    assert_tree_close(out["torch"], out["jax"])
    return out["jax"]


@pytest.fixture
def both():
    return run_both
