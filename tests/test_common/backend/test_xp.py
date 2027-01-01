"""Parity of ``scimba.xp`` (torch) with ``jax.numpy``: same values, same dtypes."""

import logging
import pathlib
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

import scimba
from scimba._backends import _jax, _torch
from scimba._backends import _torch_numpy as tnp

jax.config.update("jax_enable_x64", True)
_torch.activate()

rng = np.random.default_rng(0)
A = rng.standard_normal((3, 4))
S = rng.standard_normal((3, 3))
SPD = S @ S.T + 3 * np.eye(3)
V = rng.standard_normal(4)
W = rng.standard_normal(3)
# Batches of small matrices: torch writes 2x2 / 3x3 det and inv out by cofactors.
B2 = rng.standard_normal((5, 4, 2, 2)) + 2 * np.eye(2)
B3 = rng.standard_normal((5, 4, 3, 3)) + 3 * np.eye(3)
I3 = np.array([2, 0, 1])
C = np.array([[1, -2], [3, 0]])
T3 = rng.standard_normal((2, 3, 4))
NAN_ROWS = np.array(
    [[1.0, np.nan, -2.0], [np.nan, np.nan, np.nan], [np.inf, np.nan, 3.0]]
)
_Q = np.linalg.qr(S)[0]
LOW_RANK = _Q @ np.diag([3.0, 1.0, 1e-3]) @ _Q.T  # singular values 3, 1, 1e-3


def _to_numpy(out):
    if isinstance(out, (tuple, list)) and not isinstance(out, torch.Size):
        return [_to_numpy(o) for o in out]
    if isinstance(out, torch.Tensor):
        return out.cpu().detach().numpy()
    if isinstance(out, jax.Array):
        return np.asarray(out)
    return out


def _compare(t_out, j_out, rtol=1e-10, atol=1e-12):
    t_out, j_out = _to_numpy(t_out), _to_numpy(j_out)
    if isinstance(j_out, list):
        assert isinstance(t_out, list) and len(t_out) == len(j_out)
        for t, j in zip(t_out, j_out, strict=True):
            _compare(t, j, rtol, atol)
        return
    if isinstance(j_out, np.ndarray):
        assert isinstance(t_out, np.ndarray), type(t_out)
        assert t_out.shape == j_out.shape
        assert t_out.dtype == j_out.dtype, (t_out.dtype, j_out.dtype)
        np.testing.assert_allclose(t_out, j_out, rtol=rtol, atol=atol)
    else:
        assert t_out == j_out


# (name, args, kwargs): each is called as jnp.<name>(*args, **kwargs) and
# tnp.<name>(*args, **kwargs) with the same numpy / Python inputs.
CASES = [
    ("repeat", (np.float64(2.0), 3), {"axis": -1}),
    ("triu", (S,), {"k": 1}),
    ("tril", (S,), {}),
    ("trapezoid", (A[0],), {}),
    ("trapezoid", (A, A + 1.0), {"axis": 1}),
    ("argmax", (np.array([False, True, True]),), {}),
    ("argmin", (np.array([True, False, True]),), {}),
    ("where", (np.array([0, 2, 0]), A[0, :3], -A[0, :3]), {}),
    ("moveaxis", (T3, (0, 1), (2, 0)), {}),
    ("moveaxis", (T3, -1, 0), {}),
    ("intersect1d", (np.array([3, 1, 5, 1]), np.array([5, 1, 7])), {}),
    ("isclose", (A, A + 1e-9), {}),
    ("array_equal", (A, A), {}),
    ("array_equal", (A, A + 1.0), {}),
    ("logspace", (0.0, 2.0, 5), {}),
    ("isinf", (np.array([1.0, np.inf, -np.inf]),), {}),
    ("log2", (np.abs(A) + 1.0,), {}),
    ("cosh", (A,), {}),
    ("degrees", (A,), {}),
    ("percentile", (A, 99), {}),
    ("percentile", (A, 30.0), {"axis": 1}),
    ("percentile", (A, 75), {"axis": 0, "keepdims": True}),
    ("percentile", (A, 40), {"keepdims": True}),
    ("iscomplexobj", (A,), {}),
    ("unique", (np.array([3, 1, 3, 2]),), {}),
    (
        "unique",
        (np.array([3, 1, 3, 2]),),
        {"return_inverse": True, "return_counts": True},
    ),
    ("asarray", ([1.0, 2.0],), {}),
    ("asarray", (A,), {"dtype": "float32"}),
    ("array", ([[1, 2], [3, 4]],), {}),
    ("zeros", ((2, 3),), {}),
    ("zeros", (3,), {"dtype": jnp.int32}),
    ("ones", ((2,),), {}),
    ("empty", ((2, 2),), {}),
    ("full", ((2, 2), 3.5), {}),
    ("full", ((3,), 2), {}),
    ("zeros_like", (A,), {}),
    ("ones_like", (I3,), {}),
    ("full_like", (A, 7.0), {}),
    ("eye", (3,), {}),
    ("eye", (3, 4), {"k": 1}),
    ("arange", (5,), {}),
    ("arange", (1.0, 2.0, 0.25), {}),
    ("linspace", (0.0, 1.0, 7), {}),
    ("linspace", (0.0, 1.0, 4), {"endpoint": False}),
    ("linspace", (0, 59, 30), {"dtype": int}),  # rounded down, integer dtype
    ("linspace", (-3.5, 3.5, 8), {"dtype": int}),
    ("linspace", (0, 10, 4), {"dtype": int, "endpoint": False}),
    ("geomspace", (1.0, 1000.0, 4), {}),
    ("meshgrid", (W, V), {}),
    ("meshgrid", (W, V), {"indexing": "ij"}),
    ("diag", (W,), {}),
    ("diag", (S,), {"k": 1}),
    ("diagonal", (T3,), {"axis1": 1, "axis2": 2}),
    ("trace", (S,), {}),
    ("tile", (W, 2), {}),
    ("repeat", (I3, 2), {}),
    ("repeat", (C, 2), {"axis": 0}),
    ("broadcast_to", (W, (2, 3)), {}),
    ("atleast_1d", (3.0,), {}),
    ("atleast_2d", (W,), {}),
    ("atleast_3d", (S,), {}),
    ("reshape", (A, (4, 3)), {}),
    ("ravel", (A,), {}),
    ("squeeze", (A[None, :, None],), {}),
    ("squeeze", (A[None],), {"axis": 0}),
    ("expand_dims", (A, (0, 3)), {}),
    ("swapaxes", (T3, 0, 2), {}),
    ("transpose", (T3,), {}),
    ("transpose", (T3, (1, 0, 2)), {}),
    ("moveaxis", (T3, 0, -1), {}),
    ("flip", (A,), {}),
    ("flip", (A,), {"axis": 1}),
    ("roll", (A, 1), {}),
    ("roll", (A, 1), {"axis": 0}),
    ("size", (A,), {}),
    ("size", (A, 1), {}),
    ("shape", (A,), {}),
    ("ndim", (T3,), {}),
    ("concatenate", ([A, A],), {"axis": 1}),
    ("concatenate", ([W, I3],), {}),
    ("concatenate", ([A, W],), {"axis": None}),
    ("stack", ([W, W],), {"axis": 1}),
    ("vstack", ([W, W],), {}),
    ("block", ([[S, S[:, :1]], [S[:1], S[:1, :1]]],), {}),
    ("split", (A, 2), {"axis": 1}),
    ("split", (A, [1, 3]), {"axis": 1}),
    ("array_split", (np.arange(7.0), 3), {}),
    ("array_split", (A, 3), {"axis": 1}),
    ("array_split", (A, [1, 3]), {"axis": 1}),
    ("delete", (np.arange(5), 2), {}),
    ("pad", (A, 1), {}),
    ("pad", (A, ((1, 2), (0, 1))), {"mode": "edge"}),
    ("pad", (A, 2), {"mode": "wrap"}),
    ("pad", (A, 2), {"mode": "reflect"}),
    ("pad", (A, 2), {"mode": "symmetric"}),
    ("pad", (A, 2), {"mode": "reflect", "reflect_type": "odd"}),
    ("sqrt", (SPD,), {}),
    ("abs", (A,), {}),
    ("cos", (A,), {}),
    ("sin", (A,), {}),
    ("exp", (A,), {}),
    ("expm1", (A,), {}),
    ("log", (SPD + 10,), {}),
    ("log10", (SPD + 10,), {}),
    ("tanh", (A,), {}),
    ("floor", (A,), {}),
    ("sign", (A,), {}),
    ("square", (A,), {}),
    ("isfinite", (np.array([1.0, np.inf, np.nan]),), {}),
    ("isnan", (np.array([1.0, np.inf, np.nan]),), {}),
    ("conj", (A + 1j * A,), {}),
    ("real", (A + 2j * A,), {}),
    ("imag", (A + 2j * A,), {}),
    ("logical_not", (A > 0,), {}),
    ("arctan2", (A, A.T.reshape(3, 4)), {}),
    ("mod", (A, 0.7), {}),
    ("remainder", (C, 2), {}),
    ("power", (np.abs(A), 3), {}),
    ("pow", (2.0, A), {}),
    ("logical_and", (A > 0, A < 1), {}),
    ("logical_or", (A > 1, A < -1), {}),
    ("minimum", (A, 0.0), {}),
    ("maximum", (0.0, A), {}),
    ("clip", (A, -0.5, 0.5), {}),
    ("clip", (A,), {"min": 0.0}),
    ("round", (A * 10,), {}),
    ("round", (A,), {"decimals": 2}),
    ("nan_to_num", (np.array([1.0, np.nan, np.inf]),), {}),
    ("where", (A > 0, A, 0.0), {}),
    ("where", (A > 0,), {}),
    ("select", ([A > 0.5, A < -0.5], [A, -A], 0.0), {}),
    ("sum", (A,), {}),
    ("sum", (A, 1), {}),
    ("sum", (T3,), {"axis": (0, 2), "keepdims": True}),
    ("sum", (C,), {}),
    ("mean", (A,), {"axis": 0}),
    ("mean", (C,), {}),
    ("prod", (A,), {"axis": (0, 1)}),
    ("prod", (A,), {"axis": 1, "keepdims": True}),
    ("max", (A,), {}),
    ("max", (A,), {"axis": 1}),
    ("min", (T3,), {"axis": (0, 1)}),
    ("all", (A > -10,), {}),
    ("any", (A > 1,), {"axis": 0}),
    ("std", (A,), {}),
    ("std", (A,), {"axis": 1, "ddof": 1}),
    ("argmax", (A,), {}),
    ("argmin", (A,), {"axis": 1}),
    ("nanargmin", (np.array([3.0, np.nan, 1.0]),), {}),
    # a slice of nan only: nan for nanmin, -1 for nanargmin and nanargmax, as jnp
    ("nanmin", (NAN_ROWS,), {}),
    ("nanmin", (NAN_ROWS,), {"axis": 1}),
    ("nanmin", (NAN_ROWS,), {"axis": 0, "keepdims": True}),
    ("nanargmin", (NAN_ROWS,), {}),
    ("nanargmin", (NAN_ROWS,), {"axis": 1}),
    ("nanargmax", (NAN_ROWS,), {}),
    ("nanargmax", (NAN_ROWS,), {"axis": 1}),
    ("nanargmax", (NAN_ROWS,), {"axis": 0, "keepdims": True}),
    ("cumsum", (A,), {}),
    ("cumsum", (A,), {"axis": 1}),
    ("diff", (A,), {}),
    ("bincount", (np.array([0, 1, 1, 3]),), {}),
    (
        "bincount",
        (np.array([0, 1, 1]),),
        {"weights": np.array([0.5, 1.0, 2.0]), "length": 4},
    ),
    ("allclose", (A, A + 1e-12), {}),
    ("searchsorted", (np.array([0.0, 1.0, 2.0]), np.array([0.5, 2.0])), {}),
    ("searchsorted", (np.array([0.0, 1.0, 2.0]), np.array([1.0])), {"side": "right"}),
    ("sort", (A,), {}),
    ("argsort", (np.array([2.0, 1.0, 2.0, 0.0]),), {}),
    ("nonzero", (C,), {}),
    ("nonzero", (np.array([0, 3, 0, 5]),), {"size": 3, "fill_value": -1}),
    ("unravel_index", (np.array([1, 5, 11]), (3, 4)), {}),
    # out of range: negative from the end, then clipped (jnp), not wrapped
    ("unravel_index", (np.array([12, -1, -12, -13, 40, 5]), (3, 4)), {}),
    ("unravel_index", (np.array([3, -4, 7]), (3,)), {}),
    ("ravel_multi_index", ((np.array([0, 2]), np.array([1, 3])), (3, 4)), {}),
    ("take", (A, I3), {}),
    ("take", (A, np.array([[0, 1], [3, 2]])), {"axis": 1}),
    ("einsum", ("ij,j->i", A, V), {}),
    ("einsum", ("bij,bkj->bik", T3, T3), {"optimize": "optimal"}),
    ("dot", (V, V), {}),
    ("dot", (A, V), {}),
    ("dot", (S, A), {}),
    ("dot", (T3, V), {}),
    ("dot", (2.0, W), {}),
    ("vdot", (A, A), {}),
    ("matmul", (S, A), {}),
    ("tensordot", (T3, A, 2), {}),
    ("tensordot", (S, A, ([1], [0])), {}),
    ("outer", (W, V), {}),
    ("kron", (W, V), {}),
    (
        "take_along_axis",
        (rng.standard_normal((4, 5)), rng.integers(0, 5, (4, 3))),
        {"axis": 1},
    ),
    ("cross", (rng.standard_normal((5, 3)), rng.standard_normal((5, 3))), {}),
    ("cross", (rng.standard_normal((5, 2)), rng.standard_normal((5, 2))), {}),
    ("issubdtype", (jnp.float64, jnp.floating), {}),
    ("issubdtype", (jnp.int32, jnp.inexact), {}),
    ("result_type", (A, 1), {}),
]

# jnp.cross rejects 2-dimensional inputs since JAX 0.12 (deprecated in 0.11):
# keep the 2-vector parity case only where jnp still accepts it.
if tuple(int(p) for p in re.findall(r"\d+", jax.__version__)[:2]) >= (0, 12):
    CASES = [c for c in CASES if not (c[0] == "cross" and c[1][0].shape[-1] == 2)]


@pytest.mark.parametrize(
    "name,args,kwargs", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)]
)
def test_parity_with_jnp(name, args, kwargs):
    t_kwargs = {
        k: (_jax_to_torch_dtype(v) if k == "dtype" else v) for k, v in kwargs.items()
    }
    j_out = getattr(jnp, name)(*args, **kwargs)
    t_args = tuple(_jax_to_torch_dtype(a) for a in args)
    t_out = getattr(tnp, name)(*t_args, **t_kwargs)
    if name in ("issubdtype",):
        assert t_out == j_out
    elif name == "result_type":
        assert str(t_out).replace("torch.", "") == str(j_out)
    elif name == "empty":
        # uninitialized memory: jnp.empty's contents are undefined (fresh zero
        # pages on CPU, stale device buffers on GPU), tnp.empty returns zeros;
        # only shape and dtype are comparable
        t_arr, j_arr = _to_numpy(t_out), _to_numpy(j_out)
        assert t_arr.shape == j_arr.shape and t_arr.dtype == j_arr.dtype
    else:
        _compare(t_out, j_out)


def _jax_to_torch_dtype(v):
    """jnp dtype objects (jnp.float64, jnp.floating...) mapped to tnp ones."""
    for name in (
        "int8",
        "int32",
        "uint32",
        "float32",
        "float64",
        "floating",
        "inexact",
    ):
        if v is getattr(jnp, name):
            return getattr(tnp, name)
    return v


LINALG_CASES = [
    ("norm", (A,), {}),
    ("norm", (A,), {"axis": 1}),
    ("norm", (S,), {"ord": 2}),
    ("vector_norm", (A,), {"axis": 0}),
    ("solve", (SPD, W), {}),
    ("solve", (np.stack([SPD, 2 * SPD]), W), {}),  # a batch of a, one vector b
    ("solve", (SPD, A), {}),
    ("inv", (SPD,), {}),
    ("det", (S,), {}),
    ("det", (B2,), {}),
    ("det", (B3,), {}),
    ("inv", (B2,), {}),
    ("inv", (B3,), {}),
    # written-out 2x2 / 3x3: batches, matrix right-hand sides, and the dtype
    # of integer inputs (float64 as on jnp)
    ("solve", (B2, B2), {}),
    ("solve", (B3, W), {}),
    ("solve", (B3[0, 0], B3[0, 0, :, :2]), {}),
    ("inv", (C,), {}),
    ("solve", (C, np.array([1, 2])), {}),
    # a zero first pivot: rows exchanged
    ("inv", (np.array([[0.0, 2.0], [3.0, 1.0]]),), {}),
    ("inv", (np.array([[0.0, 1.0, 2.0], [0.0, 3.0, 1.0], [4.0, 0.0, 1.0]]),), {}),
    ("slogdet", (S,), {}),
    ("cholesky", (SPD,), {}),
    ("eigvalsh", (SPD,), {}),
    ("pinv", (A,), {}),
    ("pinv", (LOW_RANK,), {"rcond": 1e-2}),  # drops the singular value 1e-3
    ("pinv", (LOW_RANK,), {"rtol": 1e-4}),  # keeps it
    # singular value 3e-15: under jnp's default cutoff, above torch's own
    ("pinv", (_Q @ np.diag([1.0, 1.0, 3e-15]) @ _Q.T,), {}),
    ("pinv", (SPD,), {"hermitian": True}),
    ("cond", (SPD,), {}),
]


@pytest.mark.parametrize(
    "name,args,kwargs", LINALG_CASES, ids=[c[0] for c in LINALG_CASES]
)
def test_linalg_parity(name, args, kwargs):
    _compare(
        getattr(tnp.linalg, name)(*args, **kwargs),
        getattr(jnp.linalg, name)(*args, **kwargs),
        rtol=1e-9,
    )


def test_linalg_factorizations():
    # factors are defined up to signs: compare what they reconstruct
    x, *_ = tnp.linalg.lstsq(A.T, V)
    _compare(x, jnp.linalg.lstsq(A.T, V)[0], rtol=1e-9)
    u, s, vh = tnp.linalg.svd(A, full_matrices=False)
    np.testing.assert_allclose((u * s) @ vh, A, atol=1e-12)
    _compare(tnp.linalg.svd(A, compute_uv=False), jnp.linalg.svd(A, compute_uv=False))
    q, r = tnp.linalg.qr(A)
    np.testing.assert_allclose(q @ r, A, atol=1e-12)
    w, v = tnp.linalg.eigh(SPD)
    _compare(w, jnp.linalg.eigh(SPD)[0])
    np.testing.assert_allclose(v @ torch.diag(w) @ v.T, SPD, atol=1e-12)
    ev = np.sort_complex(tnp.linalg.eigvals(SPD).cpu().detach().numpy())
    np.testing.assert_allclose(
        ev, np.sort_complex(np.asarray(jnp.linalg.eigvals(SPD))), atol=1e-12
    )


@pytest.mark.parametrize("n", [2, 3])
def test_small_solve_is_backward_stable_on_an_ill_conditioned_matrix(n):
    """The Gram matrix of ``{1, p, ...}`` with ``p`` nearly constant (a DG
    cell enriched by a prior), the target ``p`` itself: coefficients
    ``e_1``. The adjugate over the determinant lost 0.25 for n = 3
    (condition 1e10); for n = 2 its cancellation happens to be exact on this
    right-hand side (the 2x2 loss, 5e-9, is caught by
    ``test_projection_on_a_nearly_constant_additive_prior_reproduces_it``).
    Pivoted elimination is within 1e-11, as ``jnp.linalg.solve``. The
    explicit inverse is not backward stable on either backend (2e-7 on jnp
    for n = 3), hence the looser bound.
    """
    xq, wq = np.polynomial.legendre.leggauss(4)
    phi = np.stack(
        [np.ones(4), 1.0 - 1e-4 * (1 + xq) ** 2, 1.0 - 3e-4 * (1 + xq) ** 3][:n],
        axis=-1,
    )
    gram = np.einsum("q,qi,qj->ij", wq, phi, phi)
    rhs = np.einsum("q,q,qi->i", wq, phi[:, 1], phi)
    exact = np.eye(n)[1]

    def error(c):
        d = _to_numpy(c) - exact
        return np.sqrt(d @ gram @ d)

    assert error(jnp.linalg.solve(gram, rhs)) < 1e-11
    assert error(tnp.linalg.solve(gram, rhs)) < 1e-11
    assert error(tnp.linalg.solve(gram, rhs[:, None])[:, 0]) < 1e-11
    assert (
        error(
            tnp.linalg.inv(gram)
            @ torch.from_numpy(rhs).to(device=torch.get_default_device())
        )
        < 1e-6
    )
    for dtype in (torch.float32, torch.float64):
        a = torch.from_numpy(gram).to(dtype)
        assert tnp.linalg.inv(a).dtype == dtype
        assert tnp.linalg.solve(a, a).dtype == dtype


def test_cholesky_of_an_indefinite_matrix_is_nan_as_on_jax():
    """No error: NaN in the factor's triangle, matrix by matrix in a batch."""
    bad = np.array([[1.0, 2.0], [2.0, 1.0]])
    batch = np.stack([bad, np.eye(2)])
    _compare(tnp.linalg.cholesky(batch), jnp.linalg.cholesky(batch))
    for lower in (True, False):
        c_t = _torch.scipy.linalg.cho_factor(bad, lower=lower)[0]
        c_j = jax.scipy.linalg.cho_factor(bad, lower=lower)[0]
        tri = np.tril if lower else np.triu
        np.testing.assert_array_equal(
            np.isnan(tri(c_t.cpu().detach().numpy())), np.isnan(tri(c_j))
        )
    np.testing.assert_allclose(
        _torch.scipy.linalg.cho_factor(SPD, lower=True)[0]
        .tril()
        .cpu()
        .detach()
        .numpy(),
        np.tril(np.asarray(jax.scipy.linalg.cho_factor(SPD, lower=True)[0])),
        atol=1e-12,
    )


FFT_CASES = [
    ("fft", (V,), {}),
    ("rfft", (A,), {"axis": 0}),
    ("irfft", (np.fft.rfft(A, axis=0),), {"n": A.shape[0], "axis": 0}),
    ("irfft", (np.fft.rfft(V),), {}),
    ("rfftn", (A,), {}),
    ("irfftn", (np.fft.rfftn(A),), {"s": A.shape}),
    ("fftfreq", (8, 0.5), {}),
]


@pytest.mark.parametrize("name,args,kwargs", FFT_CASES, ids=[c[0] for c in FFT_CASES])
def test_fft_parity(name, args, kwargs):
    _compare(
        getattr(tnp.fft, name)(*args, **kwargs), getattr(jnp.fft, name)(*args, **kwargs)
    )


@pytest.mark.filterwarnings("ignore:size requires ndarray")
def test_size_parity():
    """``size`` of an array, along a tuple of axes, and of a non-array object
    with a ``size`` attribute (a ``ParamVecFunction`` has one)."""

    class _Sized:
        size = 7

    assert tnp.size(T3) == jnp.size(T3)
    assert tnp.size(T3, 1) == jnp.size(T3, 1)
    assert tnp.size(T3, (0, 2)) == jnp.size(T3, (0, 2))
    assert tnp.size(_Sized()) == jnp.size(_Sized()) == 7


@pytest.mark.parametrize(
    "signature,fun,args",
    [
        (None, lambda x, y: x * y + 1.0, (T3, V)),
        ("(n)->()", lambda x: (x**2).sum() - x[0], (T3,)),
        ("(n),(n)->()", lambda x, y: (x * y).sum(), (T3, V)),
        ("(n)->(),(n)", lambda x: (x.sum(), 2.0 * x), (A,)),
        ("(n,m)->(m)", lambda x: x[0] - x[-1], (T3,)),
        ("()->()", lambda x: x + 1.0, (2.5,)),
    ],
    ids=["elementwise", "reduce", "two_inputs", "two_outputs", "matrix_core", "scalar"],
)
def test_vectorize_parity(signature, fun, args):
    """``vectorize`` maps over the loop dimensions, broadcast between arguments."""
    _compare(
        tnp.vectorize(fun, signature=signature)(*args),
        jnp.vectorize(fun, signature=signature)(*args),
    )


def test_vectorize_excluded_argument():
    def fun(x, power):
        return x.sum() ** power

    _compare(
        tnp.vectorize(fun, excluded={1}, signature="(n)->()")(A, 2),
        jnp.vectorize(fun, excluded={1}, signature="(n)->()")(A, 2),
    )


MAP_COORDINATES_GRID = rng.standard_normal((5, 6))
# fractional indices inside, on and outside the grid, in both directions
MAP_COORDINATES_POINTS = [
    np.array([[-1.7, 0.0, 0.5], [2.25, 4.0, 6.3]]),
    np.array([[0.4, 5.0, -2.6], [7.9, 2.5, 3.0]]),
]


@pytest.mark.parametrize("mode", ["constant", "nearest", "wrap", "mirror", "reflect"])
@pytest.mark.parametrize("order", [0, 1])
def test_map_coordinates_parity(order, mode):
    kwargs = {"order": order, "mode": mode, "cval": -3.0}
    _compare(
        _torch.scipy.ndimage.map_coordinates(
            MAP_COORDINATES_GRID, MAP_COORDINATES_POINTS, **kwargs
        ),
        jax.scipy.ndimage.map_coordinates(
            MAP_COORDINATES_GRID, MAP_COORDINATES_POINTS, **kwargs
        ),
    )


def test_constants_and_dtypes():
    assert (
        tnp.pi == jnp.pi
        and tnp.newaxis is None
        and np.isinf(tnp.inf)
        and np.isnan(tnp.nan)
    )
    assert tnp.finfo(tnp.float64).eps == jnp.finfo(jnp.float64).eps
    assert tnp.dtype("float32") is torch.float32
    assert tnp.minimum.accumulate(torch.tensor([3.0, 1.0, 2.0])).tolist() == [
        3.0,
        1.0,
        1.0,
    ]


AT_CASES = [
    ("set", (slice(None), [0, 2]), 9.0),
    ("set", (1, 2), np.array(5.0)),
    ("add", (slice(None), [0, 0, 3]), 1.0),
    ("add", ([0, 2, 0],), np.arange(12.0).reshape(3, 4)),
    ("add", (A > 0,), 2.0),
    ("multiply", ([0, 0], 1), 3.0),
    ("min", (Ellipsis, 1), -1.0),
    ("max", (0,), 10.0),
    # integer indices only (the index_put route): assembly-like scatter with
    # repeated pairs, a negative index, an int mixed with an array
    (
        "add",
        (
            np.array([[0, 2], [2, 1]])[:, :, None],
            np.array([[1, 3], [3, 0]])[:, None, :],
        ),
        np.arange(8.0).reshape(2, 2, 2),
    ),
    ("add", (np.array([2, -1, 2]),), np.arange(12.0).reshape(3, 4)),
    ("add", (1, np.array([0, 0, 3])), np.array([1.0, 2.0, 3.0])),
    ("set", (np.array([0, 2]), np.array([1, 3])), np.array([7.0, 8.0])),
]


@pytest.mark.parametrize(
    "op,index,values", AT_CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(AT_CASES)]
)
def test_at_parity(op, index, values):
    x = rng.standard_normal((3, 4))
    j_index = tuple(np.asarray(i) if isinstance(i, list) else i for i in index)
    j_out = getattr(jnp.asarray(x).at[j_index], op)(values)
    t_out = getattr(_torch.at(torch.as_tensor(x))[j_index], op)(values)
    _compare(t_out, j_out)
    _compare(
        _torch.at(torch.as_tensor(x))[j_index].get(), jnp.asarray(x).at[j_index].get()
    )


_MISSING = object()


def test_xp_covers_every_jnp_name_used_by_scimba_jax():
    src = pathlib.Path(__file__).parents[3] / "src" / "scimba_jax"
    used = set()
    for path in src.rglob("*.py"):
        used |= set(
            re.findall(
                r"\bjnp\.([a-zA-Z_][a-zA-Z_0-9]*(?:\.[a-z_]+)?)", path.read_text()
            )
        )
    missing = []
    for name in sorted(used):
        obj = tnp
        for part in name.split("."):
            obj = getattr(obj, part, _MISSING)
            if obj is _MISSING:
                missing.append(name)
                break
    assert not missing, (
        f"jnp names used in scimba_jax without a torch version: {missing}"
    )


def test_proxy_switches_backend():
    scimba.set_backend("jax")
    assert scimba.get_backend() == "jax" and scimba.xp.sin is jnp.sin
    assert scimba.at is _jax.at
    scimba.set_backend("torch")
    assert scimba.get_backend() == "torch" and scimba.xp is tnp
    with pytest.raises(AttributeError, match="no attribute"):
        _ = scimba.not_a_backend_function
    with pytest.raises(ValueError, match="unknown backend"):
        scimba.set_backend("numpy")
    scimba.set_backend("jax")


def test_jax_asarray_uploads_numpy_without_compiling():
    """Outside traces a numpy array goes up by ``device_put``: same array as
    ``jnp.asarray``, a copy, and no ``jit(stage)`` compiled per shape."""
    a = rng.standard_normal((3, 7))
    for fn in (_jax.xp.asarray, _jax.xp.array):
        out = fn(a)
        assert isinstance(out, jax.Array) and out.dtype == jnp.asarray(a).dtype
        np.testing.assert_array_equal(np.asarray(out), a)
    # a copy: device_put alone shares aligned buffers (20 of 30 measured)
    for n in (3, 16, 64, 1000):
        for fn in (_jax.xp.asarray, _jax.xp.array):
            a = rng.standard_normal((n, 7))
            out = fn(a)
            a[0, 0] = 1e3
            assert float(out[0, 0]) != 1e3
    assert _jax.xp.asarray(a, dtype=jnp.float32).dtype == jnp.float32
    traced = jax.jit(lambda x: _jax.xp.asarray(np.ones(2)) + x)(1.0)
    np.testing.assert_array_equal(np.asarray(traced), [2.0, 2.0])
    stages = []

    class _Count(logging.Handler):
        def emit(self, record):
            if "jit(stage)" in record.getMessage():
                stages.append(record)

    handler = _Count()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    try:
        with jax.log_compiles():
            for n in range(31, 34):
                _jax.xp.asarray(np.zeros((n, 3)))
                _jax.xp.array(np.zeros((n, 2), dtype=np.int64))
    finally:
        logger.removeHandler(handler)
    assert not stages


def test_unknown_xp_name_raises():
    with pytest.raises(AttributeError):
        _ = tnp.histogram


def test_numpy_operands_mix_with_arrays(both):
    """A numpy constant combined with an array gives an array (as in JAX)."""
    table = np.array([2.0, 3.0, 4.0])

    def case(x):
        out = [x * table, table * x, table + x, x - table, table / x, x @ table]
        assert all(isinstance(o, scimba.ndarray) for o in out)
        grad = scimba.grad(lambda y: scimba.xp.sum(y * table))(x)
        return out, grad, x > table

    both(case, np.array([1.0, 3.0, 5.0]))


@pytest.mark.parametrize("name", ["dot", "matmul", "tensordot", "outer", "vdot"])
def test_products_promote_mixed_dtypes(name):
    """A complex field against a real normal: jnp promotes, torch's products refuse."""
    e = np.array([1.0 + 2.0j, -0.5j])
    n = np.array([0.6, 0.8])
    args = (e, n) if name != "tensordot" else (e, n, 1)
    j_out = getattr(jnp, name)(*args)
    t_out = getattr(tnp, name)(torch.as_tensor(e), torch.as_tensor(n), *args[2:])
    assert str(t_out.dtype).replace("torch.", "") == str(j_out.dtype)
    _compare(t_out, j_out)


@pytest.mark.parametrize(
    "index",
    [
        (slice(None, None, -1),),
        (slice(None), slice(None, None, -1)),
        (Ellipsis, slice(None, None, -1)),
        (slice(None, None, -2), 1),
        (1, slice(None, None, -1), slice(2, 0, -1)),
        (None, slice(None, None, -1)),
        (slice(-1, -4, -1), slice(None, None, 2)),
    ],
)
def test_negative_step_slices(both, index):
    """numpy and JAX take ``x[::-1]``; torch needs it rewritten."""
    out = both(lambda x: x[index], T3.copy())
    np.testing.assert_array_equal(out, T3[index])


def test_dtype_from_its_own_name():
    """``str(dtype)`` reads back (torch: ``"torch.float32"``), as MG stores it."""
    for name in ("jax", "torch"):
        scimba.set_backend(name)
        try:
            d = scimba.xp.dtype("float32")
            assert scimba.xp.dtype(str(d)) == d
        finally:
            scimba.set_backend("jax")


def test_tensor_operator_with_a_reversed_numpy_operand(both):
    """A numpy view with a negative stride (``a[::-1]``) as the right operand."""
    both(lambda x: x - np.arange(4.0)[::-1], np.ones(4))


def test_ascontiguousarray_is_row_major_and_keeps_the_values(both):
    """numpy's name, absent from jnp: torch copies a permuted view once (a
    Krylov loop copied it at every product), JAX returns the array."""
    out = both(lambda a: scimba.xp.ascontiguousarray(scimba.xp.swapaxes(a, 0, 1)), A)
    np.testing.assert_array_equal(out, A.T)
    view = torch.as_tensor(A).T
    assert tnp.ascontiguousarray(view).is_contiguous()
    contiguous = torch.as_tensor(A)
    assert tnp.ascontiguousarray(contiguous) is contiguous
