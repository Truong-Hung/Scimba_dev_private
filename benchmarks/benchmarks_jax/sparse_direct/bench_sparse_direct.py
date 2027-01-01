"""Sparse direct: callback against FFI backend, one factor alive at a time.

For a saved CSR matrix (``.npz`` of ``scipy.sparse.save_npz`` or the
``data/indices/indptr/shape`` arrays), per backend: factor time, fill, one
application inside a jitted program, ``k`` right-hand sides under ``vmap``, and
the solution's gap to the callback's. Run (the user compares):

    python bench_sparse_direct.py S_sep.npz [--ordering auto|mmd|colamd] [--nrhs 8]
"""

import argparse
import gc
import time

import numpy as np
import scipy.sparse

import scimba

scimba.set_backend("jax")
import jax  # noqa: E402

from scimba_jax.linear_approximation.solvers.mode_solvers import (  # noqa: E402
    SparseDirect,
)


def load(path):
    data = np.load(path, allow_pickle=False)
    if "indptr" in data.files:
        shape = tuple(int(s) for s in data["shape"])
        return scipy.sparse.csr_matrix(
            (data["data"], data["indices"], data["indptr"]), shape=shape
        )
    return scipy.sparse.load_npz(path).tocsr()


def best(f, *args, repeat):
    jax.block_until_ready(f(*args))
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - t0)
    return min(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix")
    parser.add_argument("--ordering", default="auto")
    parser.add_argument("--nrhs", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--backends", default="callback,ffi")
    args = parser.parse_args()
    a = load(args.matrix)
    n = a.shape[0]
    print(f"{args.matrix}: n = {n}, nnz = {a.nnz} ({a.nnz / n:.0f} per row)")
    rng = np.random.default_rng(0)
    b = scimba.xp.asarray(rng.standard_normal(n))
    bs = scimba.xp.asarray(rng.standard_normal((args.nrhs, n)))
    apply = jax.jit(lambda p, r: p(r))
    batched = jax.jit(jax.vmap(lambda p, r: p(r), in_axes=(None, 0)))
    reference = None
    for backend in args.backends.split(","):
        t0 = time.perf_counter()
        direct = SparseDirect(a, ordering=args.ordering, backend=backend)
        factor = time.perf_counter() - t0
        x = np.asarray(apply(direct, b))
        if reference is None:
            reference = x
        gap = np.abs(x - reference).max() / np.abs(reference).max()
        residual = np.linalg.norm(a @ x - np.asarray(b)) / np.linalg.norm(np.asarray(b))
        one = best(apply, direct, b, repeat=args.repeat)
        many = best(batched, direct, bs, repeat=max(2, args.repeat // 2))
        print(
            f"{backend:8s} factor {factor:6.1f} s  fill {int(direct.nnz):>12,}  "
            f"solve {one * 1e3:7.1f} ms  {args.nrhs} rhs {many * 1e3:7.0f} ms  "
            f"residual {residual:.1e}  gap {gap:.1e}",
            flush=True,
        )
        direct.release()
        del direct
        gc.collect()


if __name__ == "__main__":
    main()
