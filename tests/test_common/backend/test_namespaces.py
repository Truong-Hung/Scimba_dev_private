"""scimba mirrors the JAX namespace (scimba.lax, scimba.nn, scimba.scipy...)."""

import pathlib
import re

import numpy as np
import pytest

import scimba
from scimba._backends import _jax

rng = np.random.default_rng(6)
X = rng.standard_normal((4, 5))
SPD = X @ X.T + 4 * np.eye(4)
RHS = rng.standard_normal(4)
RHS2 = rng.standard_normal((4, 2))


def test_nn(both):
    for name in ("sigmoid", "relu", "tanh", "softplus", "silu", "gelu"):
        both(lambda x, n=name: getattr(scimba.nn, n)(x), X)
    both(lambda x: scimba.nn.gelu(x, approximate=False), X)
    both(lambda x: scimba.nn.softmax(x, axis=0), X)
    both(lambda i: scimba.nn.one_hot(i, 4), np.array([0, 3, 1]))


def test_dot_product_attention(both):
    q, k, v = (
        rng.standard_normal(shape) for shape in ((5, 2, 3), (7, 2, 3), (7, 2, 3))
    )
    bias = rng.standard_normal((1, 1, 7))
    mask = np.array([True] * 5 + [False] * 2)[None, None, :]
    both(lambda q, k, v: scimba.nn.dot_product_attention(q, k, v), q, k, v)
    both(
        lambda q, k, v, b, m: scimba.nn.dot_product_attention(
            q, k, v, bias=b, mask=m, scale=0.3
        ),
        q,
        k,
        v,
        bias,
        mask,
    )


def test_dot_product_attention_under_vmap_and_grad(both):
    q, k, v = (rng.standard_normal((4, 6, 2, 3)) for _ in range(3))
    bias = rng.standard_normal((4, 1, 1, 6))

    def loss(q, k, v, b):
        out = scimba.vmap(
            lambda *a: scimba.nn.dot_product_attention(*a[:3], bias=a[3])
        )(q, k, v, b)
        return scimba.xp.sum(out**2)

    both(lambda *a: scimba.grad(loss)(*a), q, k, v, bias)


def test_scipy_linalg(both):
    both(
        lambda a, b: scimba.scipy.linalg.lu_solve(scimba.scipy.linalg.lu_factor(a), b),
        SPD,
        RHS,
    )
    both(
        lambda a, b: scimba.scipy.linalg.lu_solve(scimba.scipy.linalg.lu_factor(a), b),
        SPD,
        RHS2,
    )
    both(
        lambda a, b: scimba.scipy.linalg.lu_solve(
            scimba.scipy.linalg.lu_factor(a), b, trans=1
        ),
        X[:, :4],
        RHS,
    )
    low = np.tril(SPD)
    both(lambda a, b: scimba.scipy.linalg.solve_triangular(a, b, lower=True), low, RHS)
    both(
        lambda a, b: scimba.scipy.linalg.solve_triangular(a, b, lower=True, trans=1),
        low,
        RHS2,
    )
    both(lambda a, b: scimba.scipy.linalg.solve_triangular(a.T, b), low, RHS)
    both(
        lambda a, b: scimba.scipy.linalg.cho_solve(
            scimba.scipy.linalg.cho_factor(a), b
        ),
        SPD,
        RHS,
    )
    both(
        lambda a, b: scimba.scipy.linalg.cho_solve(
            scimba.scipy.linalg.cho_factor(a, lower=True), b
        ),
        SPD,
        RHS2,
    )
    both(lambda a, b: scimba.scipy.linalg.block_diag(a, b), SPD[:2, :2], X[:1])


def test_segment_ops(both):
    data = rng.standard_normal((6, 2))
    ids = np.array([0, 2, 2, 1, 0, 7])  # 7 is out of range for 4 segments: dropped
    both(lambda d, i: scimba.ops.segment_sum(d, i, num_segments=4), data, ids)
    both(
        lambda d, i: scimba.ops.segment_max(d, i, num_segments=4),
        data,
        np.array([0, 2, 2, 1, 0, 3]),
    )


def test_lax_extras(both):
    both(lambda x: scimba.lax.max(x, 0.0), X)
    both(lambda x: scimba.lax.add(x, 2.0), X)
    both(lambda x: scimba.lax.rem(x, 0.7), X)
    both(lambda x: scimba.lax.cummax(x, axis=1), X)
    both(lambda x: scimba.lax.cummax(x, axis=0, reverse=True), X)
    both(lambda x: scimba.lax.top_k(x, 2), X)
    both(lambda x: scimba.lax.dynamic_index_in_dim(x, 2, axis=1), X)
    both(lambda x: scimba.lax.dynamic_index_in_dim(x, 1, keepdims=False), X)
    both(lambda x: scimba.lax.scan(lambda c, r: (c + r, c), scimba.xp.zeros(5), x), X)


def test_tree_namespaces(both):
    tree = {"a": X, "b": (RHS, None)}
    both(lambda t: scimba.tree_util.tree_map(lambda u: 2 * u, t), tree)
    both(lambda t: scimba.tree.map(lambda u: u + 1, t), tree)
    both(lambda t: scimba.tree.leaves(t), tree)


def test_shape_dtype_struct_and_devices():
    for name in ("jax", "torch"):
        scimba.set_backend(name)
        t = scimba.linear_transpose(
            lambda v: 2 * v, scimba.ShapeDtypeStruct((3,), "float64")
        )
        np.testing.assert_allclose(scimba.to_numpy(t(scimba.xp.ones(3))[0]), 2.0)
        assert scimba.default_backend() in ("cpu", "gpu") and len(scimba.devices()) >= 1
        assert scimba.has("jaxpr") == (name == "jax")
    scimba.set_backend("jax")


def test_torch_names_not_written_yet_raise_with_their_name():
    scimba.set_backend("torch")
    try:
        with pytest.raises(NotImplementedError, match="scimba.lax.conv_transpose"):
            _ = scimba.lax.conv_transpose
        with pytest.raises(
            NotImplementedError, match="scimba.scipy.sparse.linalg.bicgstab"
        ):
            _ = scimba.scipy.sparse.linalg.bicgstab
        with pytest.raises(NotImplementedError, match="make_jaxpr"):
            scimba.make_jaxpr(lambda x: x)
    finally:
        scimba.set_backend("jax")


# JAX names that pass A rewrites by hand rather than by prefix substitution
NOT_MIRRORED = {
    "jax.numpy",  # scimba.xp, see test_xp
    "jax.core.Tracer",  # isinstance(x, Tracer) becomes scimba.is_tracing(x)
    "jax.config.update",  # backend configuration, stays in scimba_jax/__init__.py
    "jax._src",  # JAX internals (jaxpr introspection), JAX-only by design
    "jax._src.interpreters",
    "jax.flatten_util",  # from jax.flatten_util import ravel_pytree: scimba.ravel
    "jax.scipy",  # bare module references
    "jax.nn",
    # host solve of a factored matrix inside a trace (SparseDirect); the torch
    # path raises: JAX-only by design
    "jax.pure_callback",
    # the native sparse direct (scimba-native): an XLA custom call; torch applies
    # the factor eagerly on the host (SparseDirect's callback backend)
    "jax.ffi",
    # the batching rule of the Schwarz patch products (schwarz/local.py): only
    # taken on JAX, torch keeps the plain einsum
    "jax.custom_batching",
}


def _b_path(name):
    parts = name.split(".")[1:]
    return ["lax", *parts[1:]] if parts[0] == "lax" else parts


def test_every_jax_name_used_by_scimba_jax_exists_in_b_on_jax():
    src = pathlib.Path(__file__).parents[3] / "src" / "scimba_jax"
    used = set()
    for path in src.rglob("*.py"):
        text = path.read_text()
        used |= set(re.findall(r"\b(jax(?:\.[A-Za-z_][A-Za-z_0-9]*)+)", text))
        used |= {"jax." + m for m in re.findall(r"(?<![.\w])(lax\.[a-z_]+)", text)}
        used |= {
            "jax.scipy." + m[4:] for m in re.findall(r"(?<![.\w])(jsp\.[a-z_.]+)", text)
        }
    missing = []
    for name in sorted(used):
        if any(name == n or name.startswith(n + ".") for n in NOT_MIRRORED):
            continue
        obj = _jax
        for part in _b_path(name):
            obj = getattr(obj, part, None)
            if obj is None:
                missing.append(name)
                break
    assert not missing, (
        f"JAX names used in scimba_jax missing from scimba (JAX side): {missing}"
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("padding", ["SAME", "VALID"])
@pytest.mark.parametrize("stride", [1, 2])
def test_conv_general_dilated_channels_last(both, dim, padding, stride):
    rng = np.random.default_rng(dim)
    spatial = "HWD"[:dim]
    x = rng.standard_normal((1, *(7,) * dim, 3))
    k = rng.standard_normal((*(3,) * dim, 3, 4))
    numbers = (f"N{spatial}C", f"{spatial}IO", f"N{spatial}C")
    both(
        lambda x, k: scimba.lax.conv_general_dilated(
            x, k, (stride,) * dim, padding, dimension_numbers=numbers
        ),
        x,
        k,
    )


@pytest.mark.parametrize("padding", ["SAME", "VALID"])
def test_reduce_window_pooling(both, padding):
    x = np.random.default_rng(0).standard_normal((7, 6, 2))
    both(
        lambda x: scimba.lax.reduce_window(
            x, -scimba.xp.inf, scimba.lax.max, (2, 2, 1), (2, 2, 1), padding
        ),
        x,
    )
    both(
        lambda x: scimba.lax.reduce_window(
            x, 0.0, scimba.lax.add, (2, 3, 1), (2, 2, 1), padding
        ),
        x,
    )


def test_orthonormal_dct(both):
    x = np.random.default_rng(1).standard_normal((5, 6))
    both(lambda x: scimba.scipy.fft.dctn(x, axes=(0, 1), norm="ortho"), x)
    both(lambda x: scimba.scipy.fft.idctn(x, axes=(0, 1), norm="ortho"), x)
    both(lambda x: scimba.scipy.fft.dct(x, type=2, norm="ortho"), x)
    both(lambda x: scimba.scipy.fft.idct(x, type=2, norm="ortho"), x)


def test_bitcast_float32_to_uint32(both):
    x = np.array([1.5, -2.0, 0.0], dtype=np.float32)
    both(
        lambda x: scimba.xp.sum(
            scimba.lax.bitcast_convert_type(x, scimba.xp.uint32), dtype=scimba.xp.uint32
        ),
        x,
    )


def test_gmres_on_a_nonsymmetric_system(both):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((12, 12)) + 6 * np.eye(12)
    b = rng.standard_normal(12)
    out = both(
        lambda a, b: scimba.scipy.sparse.linalg.gmres(
            lambda v: a @ v, b, tol=1e-12, restart=5
        )[0],
        a,
        b,
    )
    np.testing.assert_allclose(a @ out, b, atol=1e-9)


def test_one_hot_under_vmap(both):
    both(
        lambda g: scimba.vmap(lambda i: scimba.nn.one_hot(i % 3, 3))(g),
        np.array([0, 4, 2, 7]),
    )
