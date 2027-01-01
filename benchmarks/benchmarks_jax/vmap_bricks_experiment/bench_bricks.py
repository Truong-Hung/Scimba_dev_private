"""Brick by brick, case A (octet): jitted loop (lax.map) / classic vmap / block form.

argv: B list, brick list (all by default).
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import scimba
from octet_setup import EllipticFEscheme, build, cell_problem
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    cell_products,
)
from scimba_jax.utils.indexing import rows_add_in_bounds, rows_in_bounds

B_LIST = [int(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else [4, 16]
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
REP = 5

scheme, mg, basis6, tol = build()
d0 = scheme._initial_dofs()
_, op = EllipticFEscheme._linearize_scheme(scheme, d0)
block = op.blocks if hasattr(op.blocks, "shape") else op.blocks[0][0]
conn = scheme.variables_list[0].connectivity  # (c, 8)
n_nodes, comp = d0.shape
n = n_nodes * comp
c, k = block.shape[0], block.shape[1] * block.shape[2]
flat_blocks = block.reshape(c, k, k)
H = mg.hierarchy
print(f"n={n}, cells={c}, block {k}x{k}, blocks {flat_blocks.nbytes / 1e6:.0f} MB")


def timeit(fn, *args):
    out = fn(*args)
    scimba.block_until_ready(out)
    ts = []
    for _ in range(REP):
        t = time.perf_counter()
        scimba.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t)
    return min(ts), out


def compare(name, single, block_fn, make_x, ops):
    """single(ops, x) one member; block_fn(ops, X) with X (B, ...) -> (B, ...)."""
    if ONLY and name not in ONLY:
        return
    for B in B_LIST:
        X = make_x(B)
        loop = jax.jit(lambda o, X: jax.lax.map(lambda x: single(o, x), X))
        vm = jax.jit(lambda o, X: jax.vmap(lambda x: single(o, x))(X))
        t_l, ref = timeit(loop, ops, X)
        t_v, out_v = timeit(vm, ops, X)
        line = (
            f"{name:>14} B={B:>3}: loop {t_l * 1e3:8.2f} ms  vmap {t_v * 1e3:8.2f} ms "
            f"(x{t_l / t_v:4.1f})"
        )
        assert np.allclose(np.asarray(out_v), np.asarray(ref), rtol=1e-10, atol=1e-12)
        if block_fn is not None:
            bl = jax.jit(block_fn)
            t_b, out_b = timeit(bl, ops, X)
            err = np.abs(np.asarray(out_b) - np.asarray(ref)).max() / (
                np.abs(np.asarray(ref)).max() + 1e-300
            )
            line += f"  block {t_b * 1e3:8.2f} ms (x{t_l / t_b:4.1f} vs loop, x{t_v / t_b:4.1f} vs vmap) err {err:.0e}"
        print(line, flush=True)


rng = np.random.default_rng(0)


def fine_vec(B):
    return jnp.asarray(rng.standard_normal((B, n)))


def local_vec(B):
    return jnp.asarray(rng.standard_normal((B, c, k)))


# ── extraction (gather) ─────────────────────────────────────────────────────
def gather1(o, x):
    return rows_in_bounds(x.reshape(n_nodes, comp), o["conn"])


def gather_block(o, X):  # (B, n) -> (n_nodes, comp, B) gather -> back to (B, c, 8, 3)
    Xt = X.reshape(X.shape[0], n_nodes, comp).transpose(1, 2, 0)
    g = rows_in_bounds(Xt, o["conn"])  # (c, 8, comp, B)
    return g.transpose(3, 0, 1, 2)


ops = {"conn": conn, "blocks": flat_blocks, "block": block}
compare("gather", gather1, gather_block, fine_vec, ops)


# ── reconstruction (scatter-add) ────────────────────────────────────────────
def scatter1(o, loc):
    out = jnp.zeros((n_nodes, comp), loc.dtype)
    return rows_add_in_bounds(out, o["conn"].reshape(-1), loc.reshape(-1, comp))


def scatter_block(o, L):
    Bn = L.shape[0]
    Lt = L.reshape(Bn, c * 8, comp).transpose(1, 2, 0)
    out = jnp.zeros((n_nodes, comp, Bn), L.dtype)
    out = rows_add_in_bounds(out, o["conn"].reshape(-1), Lt)
    return out.transpose(2, 0, 1)


compare("scatter", scatter1, scatter_block, local_vec, ops)


# ── cell products ───────────────────────────────────────────────────────────
def cp1(o, xl):
    return cell_products(o["blocks"], xl)


def cp_block_einsum(o, XL):  # (B, c, k)
    return jnp.einsum("eij,bej->bei", o["blocks"], XL)


def cp_block_trailing(o, XL):  # B innermost: one pass over the blocks
    Xt = XL.transpose(1, 2, 0)  # (c, k, B)
    out = jax.lax.optimization_barrier(
        (o["blocks"][:, :, :, None] * Xt[:, None, :, :]).sum(2)
    )
    return out.transpose(2, 0, 1)


def cp_block_dot(o, XL):  # batched GEMM over cells: (c,k,k) @ (c,k,B)
    Xt = XL.transpose(1, 2, 0)
    out = jax.lax.dot_general(o["blocks"], Xt, (((2,), (1,)), ((0,), (0,))))
    return out.transpose(2, 0, 1)


compare("cellprod-ein", cp1, cp_block_einsum, local_vec, ops)
compare("cellprod-trl", cp1, cp_block_trailing, local_vec, ops)
compare("cellprod-dot", cp1, cp_block_dot, local_vec, ops)


# ── the whole fine matvec (library BlockMatvec) ─────────────────────────────
def mv1(o, x):
    return o["op"](x)


def mv_block(o, X):
    """gather -> per-cell GEMM -> scatter, B trailing, transposes at the ends."""
    Bn = X.shape[0]
    Xt = X.reshape(Bn, n_nodes, comp).transpose(1, 2, 0)
    g = rows_in_bounds(Xt, o["conn"]).reshape(c, k, Bn)
    loc = jax.lax.dot_general(o["blocks"], g, (((2,), (1,)), ((0,), (0,))))
    out = jnp.zeros((n_nodes, comp, Bn), X.dtype)
    out = rows_add_in_bounds(out, o["conn"].reshape(-1), loc.reshape(c * 8, comp, Bn))
    return out.transpose(2, 0, 1).reshape(Bn, n)


def mv_block_trl(o, X):
    Bn = X.shape[0]
    Xt = X.reshape(Bn, n_nodes, comp).transpose(1, 2, 0)
    g = rows_in_bounds(Xt, o["conn"]).reshape(c, k, Bn)
    loc = jax.lax.optimization_barrier((o["blocks"][:, :, :, None] * g[:, None]).sum(2))
    out = jnp.zeros((n_nodes, comp, Bn), X.dtype)
    out = rows_add_in_bounds(out, o["conn"].reshape(-1), loc.reshape(c * 8, comp, Bn))
    return out.transpose(2, 0, 1).reshape(Bn, n)


def mv_block_cb(o, X):
    """Layout (c, B, k): GEMM rows = members."""
    Bn = X.shape[0]
    Xt = X.reshape(Bn, n_nodes, comp).transpose(1, 0, 2)  # (nodes, B, 3)
    g = rows_in_bounds(Xt, o["conn"])  # (c, 8, B, 3)
    g = g.transpose(0, 2, 1, 3).reshape(c, Bn, k)
    loc = jax.lax.dot_general(g, o["blocks"], (((2,), (2,)), ((0,), (0,))))  # (c,B,k)
    loc = loc.reshape(c, Bn, 8, comp).transpose(0, 2, 1, 3).reshape(c * 8, Bn, comp)
    out = jnp.zeros((n_nodes, Bn, comp), X.dtype)
    out = rows_add_in_bounds(out, o["conn"].reshape(-1), loc)
    return out.transpose(1, 0, 2).reshape(Bn, n)


ops_mv = dict(ops, op=op)
compare("matvec-cb", mv1, mv_block_cb, fine_vec, ops_mv)
compare("matvec-dot", mv1, mv_block, fine_vec, ops_mv)
compare("matvec-trl", mv1, mv_block_trl, fine_vec, ops_mv)


# ── transfers ───────────────────────────────────────────────────────────────
nc = H.levels[0].n_dofs


def prolong1(o, xc):
    return o["H"].prolong_flat(0, xc)


def restrict1(o, xf):
    return o["H"].restrict_dual_flat(0, xf)


T = H.transfers[0]
ncn = T.coarse_shape[0]


def prolong_block(o, XC):  # (B, nc) -> trailing segment_sum -> (B, n)
    Bn = XC.shape[0]
    xt = XC.reshape(Bn, ncn, comp).transpose(1, 2, 0)
    out = jax.ops.segment_sum(
        T.values[:, None, None] * xt[T.cols], T.rows, num_segments=T.fine_shape[0]
    )
    return out.transpose(2, 0, 1).reshape(Bn, -1)


def restrict_block(o, XF):
    Bn = XF.shape[0]
    xt = XF.reshape(Bn, n_nodes, comp).transpose(1, 2, 0)
    out = jax.ops.segment_sum(
        T.values[:, None, None] * xt[T.rows], T.cols, num_segments=ncn
    )
    return out.transpose(2, 0, 1).reshape(Bn, -1)


compare("restrict-blk", restrict1, restrict_block, fine_vec, {"H": H})
compare("prolong-blk", prolong1, prolong_block, lambda B: jnp.asarray(rng.standard_normal((B, nc))), {"H": H})
compare("prolong", prolong1, None, lambda B: jnp.asarray(rng.standard_normal((B, nc))), {"H": H})
compare("restrict", restrict1, None, fine_vec, {"H": H})


# ── coarse LU ───────────────────────────────────────────────────────────────
def coarse1(o, b):
    return o["mg"]._coarse_solve(b)


compare("coarse-LU", coarse1, None, lambda B: jnp.asarray(rng.standard_normal((B, nc))), {"mg": mg})


# ── smoother (Chebyshev, nu=3, with residual) ───────────────────────────────
def smooth1(o, b):
    st = o["mg"]._states[1]
    u, r = o["mg"].smoother.smooth_and_residual(st, jnp.zeros_like(b), b, 3, o["op"])
    return u


compare("smoother", smooth1, None, fine_vec, {"mg": mg, "op": op})


# ── whole MG cycle as a preconditioner ──────────────────────────────────────
def cycle1(o, r):
    return o["mg"].build(operator=o["op"])(r)


compare("MG-cycle", cycle1, None, fine_vec, {"mg": mg, "op": op})


# ── dot products (CG) ───────────────────────────────────────────────────────
def dots1(o, x):
    return jnp.dot(x, x)


compare("dot", dots1, None, fine_vec, {})


# ── assembled operator, ELLPACK (library EllMatvec), and node-block ELL ─────
if ONLY is None or any(s.startswith("ell") or s.startswith("bsr") for s in ONLY):
    import scipy.sparse as sp
    from scimba_jax.linear_approximation.transfer.sparse import _ell

    csr = H.levels[1].csr()
    from scimba_jax.linear_approximation.transfer.sparse import EllMatvec
    from scimba_jax.utils.host_graph import csr_to_ell

    ec, ev = csr_to_ell(csr)
    ell = EllMatvec(jnp.asarray(ev), jnp.asarray(ec.astype(np.int32)))
    print("ELL width", ell.cols.shape, "nnz", csr.nnz)

    def ell1(o, x):
        return o["ell"](x)

    def ell_block(o, X):
        Xt = X.T  # (n, B)
        out = (o["ell"].values[:, :, None] * Xt[o["ell"].cols]).sum(1)
        return out.T

    compare("ell", ell1, ell_block, fine_vec, {"ell": ell})

    # node blocks: (n_nodes, w, 3, 3)
    bsr = sp.bsr_matrix(csr, blocksize=(comp, comp))
    bsr.sort_indices()
    lengths = np.diff(bsr.indptr)
    w = int(lengths.max())
    bcols = np.zeros((n_nodes, w), np.int32)
    bvals = np.zeros((n_nodes, w, comp, comp))
    for i in range(n_nodes):
        a, b = bsr.indptr[i], bsr.indptr[i + 1]
        bcols[i, : b - a] = bsr.indices[a:b]
        bvals[i, : b - a] = bsr.data[a:b]
    bops = {"bc": jnp.asarray(bcols), "bv": jnp.asarray(bvals)}
    print("BSR width", w)

    def bsr1b(o, x):
        xn = x.reshape(n_nodes, comp)
        return (o["bv"] * xn[o["bc"]][:, :, None, :]).sum((1, 3)).reshape(-1)

    def bsr_block(o, X):
        Bn = X.shape[0]
        Xt = X.reshape(Bn, n_nodes, comp).transpose(1, 2, 0)  # (nodes, 3, B)
        g = Xt[o["bc"]]  # (nodes, w, 3, B)
        out = (o["bv"][..., None] * g[:, :, None, :, :]).sum((1, 3))
        return out.transpose(2, 0, 1).reshape(Bn, n)

    compare("bsr", bsr1b, bsr_block, fine_vec, bops)
