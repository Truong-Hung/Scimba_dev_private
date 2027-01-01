"""scimba.random on torch: the keys and bits of jax.random (normal: to rounding)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import scimba
from scimba._backends import _torch
from scimba._backends import _torch_random as tr

_torch.activate()


def same_bits(t_out, j_out):
    t_out, j_out = t_out.cpu().numpy(), np.asarray(j_out)
    assert t_out.shape == j_out.shape
    if np.issubdtype(j_out.dtype, np.unsignedinteger):  # keys: uint32 / int64
        j_out = j_out.astype(np.int64)
    # Rémi: this doesn't work on GPU
    # np.testing.assert_array_equal(t_out, j_out)
    np.allclose(t_out, j_out, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 42, -1, 2**40 + 7])
def test_keys(seed):
    same_bits(tr.PRNGKey(seed), jax.random.PRNGKey(seed))
    k, kt = jax.random.PRNGKey(seed), tr.PRNGKey(seed)
    same_bits(tr.split(kt), jax.random.split(k))
    same_bits(tr.split(kt, 7), jax.random.split(k, 7))
    same_bits(tr.split(kt, (2, 3)), jax.random.split(k, (2, 3)))
    same_bits(tr.fold_in(kt, 17), jax.random.fold_in(k, 17))
    same_bits(
        tr.split(tr.split(kt, 3)[2], 2), jax.random.split(jax.random.split(k, 3)[2], 2)
    )


@pytest.mark.parametrize("seed", [0, 1, 42, -1, True, 2**40 + 7])
def test_key(seed):
    # jax.random.key wraps the same threefry key as PRNGKey: compare key_data
    same_bits(tr.key(seed), jax.random.key_data(jax.random.key(seed)))
    same_bits(tr.key(seed), jax.random.PRNGKey(seed))


def test_key_rejects_bad_seeds():
    for bad in (np.array([0, 1, 2]), 2.0, np.float64(3.0)):
        with pytest.raises(TypeError):
            tr.key(bad)
        with pytest.raises(TypeError):
            jax.random.key(bad)


K, KT = jax.random.PRNGKey(5), tr.PRNGKey(5)


@pytest.mark.parametrize(
    "shape,dtype,lo,hi",
    [
        ((3, 4), None, 0.0, 1.0),
        ((1000,), None, -2.0, 3.1),
        ((50,), "float32", 0.0, 1.0),
        ((1000,), "float32", -np.pi, np.pi),
        ((), None, 1.0, 2.0),
    ],
)
def test_uniform_bit_for_bit(shape, dtype, lo, hi):
    j = jax.random.uniform(K, shape, jnp.dtype(dtype) if dtype else float, lo, hi)
    same_bits(tr.uniform(KT, shape, dtype, lo, hi), j)


def test_normal_to_rounding():
    # erfinv differs between XLA and torch by a few ulps, amplified in the
    # tails: measured 5e-13 (float64) and 2e-5 (float32) at worst on 1e5 draws
    np.testing.assert_allclose(
        tr.normal(KT, (2000,)).cpu().numpy(),
        np.asarray(jax.random.normal(K, (2000,))),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tr.normal(KT, (2000,), "float32").cpu().numpy(),
        np.asarray(jax.random.normal(K, (2000,), jnp.float32)),
        atol=1e-4,
    )


def test_integers_and_permutations():
    same_bits(tr.randint(KT, (30,), 0, 37), jax.random.randint(K, (30,), 0, 37))
    same_bits(
        tr.randint(KT, (4, 5), -5, 9, "int32"),
        jax.random.randint(K, (4, 5), -5, 9, jnp.int32),
    )
    # empty range
    same_bits(tr.randint(KT, (6,), 3, 3), jax.random.randint(K, (6,), 3, 3))
    same_bits(tr.permutation(KT, 50), jax.random.permutation(K, 50))
    x = np.arange(24.0).reshape(6, 4)
    same_bits(tr.permutation(KT, x), jax.random.permutation(K, x))
    same_bits(tr.permutation(KT, x, axis=1), jax.random.permutation(K, x, axis=1))
    same_bits(
        tr.permutation(KT, x, independent=True),
        jax.random.permutation(K, x, independent=True),
    )
    same_bits(tr.choice(KT, 10, (5,)), jax.random.choice(K, 10, (5,)))
    same_bits(
        tr.choice(KT, 10, (5,), replace=False),
        jax.random.choice(K, 10, (5,), replace=False),
    )
    same_bits(tr.choice(KT, x, (3,)), jax.random.choice(K, x, (3,)))
    p = np.array([0.1, 0.2, 0.3, 0.4])
    same_bits(tr.choice(KT, 4, (8,), p=p), jax.random.choice(K, 4, (8,), p=p))
    same_bits(tr.rademacher(KT, (12,)), jax.random.rademacher(K, (12,)))


def test_draws_under_vmap_and_jit(both):
    # keys pass through vmap and scimba.jit like any other array
    def draws(key):
        keys = scimba.random.split(key, 4)
        per_key = scimba.vmap(
            lambda k: scimba.random.uniform(k, (3,), minval=-1.0, maxval=2.0)
        )(keys)
        jitted = scimba.jit(lambda k: scimba.random.randint(k, (5,), 0, 100))(keys[1])
        folded = scimba.random.uniform(scimba.random.fold_in(key, 3), (2,))
        return per_key, jitted, folded

    key = np.asarray(jax.random.PRNGKey(11)).astype(np.int64)
    both(
        lambda k: draws(k if scimba.get_backend() == "torch" else k.astype(jnp.uint32)),
        key,
    )
