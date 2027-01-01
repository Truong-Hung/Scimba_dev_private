"""Sparse direct, phase 2: a factorisation inside a jit against the host one, batches.

For a saved CSR matrix (and its leading ``--block`` unknowns, a principal block
cut by ``CsrBlock``): host factor, factor in a jit (``factor_traced``), a batch
of ``--batch`` matrices of the pattern factored in one call (threads) against
one by one, and the solve with the values operand (fresh handle, stale handle).

    python bench_refactor.py S_sep.npz [--block 20000] [--batch 4]
"""

import argparse
import resource
import time

import numpy as np
import scipy.sparse

import scimba

scimba.set_backend("jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from scimba_jax.linear_approximation.solvers import sparse_direct as sd  # noqa: E402


def cpu():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def timed(f, *args):
    jax.block_until_ready(args)
    t0, c0 = time.perf_counter(), cpu()
    out = jax.block_until_ready(f(*args))
    timed.cpu = cpu() - c0
    return out, time.perf_counter() - t0


def bench(matrix, batch, label):
    pattern = sd.SparsePattern(matrix)
    device, slot = pattern.device(), sd.FactorSlot()
    values = jnp.asarray(pattern.values)
    b = jnp.asarray(np.random.default_rng(0).standard_normal(pattern.n))
    _, host = timed(lambda: pattern.factor().handles)
    make = jax.jit(lambda v: sd.factor_traced(device, slot, v).handles)
    make(values)  # compile
    _, traced = timed(make, 1.01 * values)
    scales = jnp.linspace(1.0, 2.0, batch)[:, None]
    many = scales * values[None, :]
    make(many)  # compile the batch shape
    _, together = timed(make, 1.01 * many)
    together_cpu = timed.cpu
    _, apart = timed(lambda: [pattern.factor(np.asarray(v)).handles for v in many])
    solve = jax.jit(lambda f, r: f(r))
    fresh = sd.factor_traced(device, slot, values)
    solve(fresh, b)
    _, t_solve = timed(solve, fresh, b)
    # `fresh` is now stale (finished before the clock starts)
    jax.block_until_ready(sd.factor_traced(device, slot, 2.0 * values).handles)
    sd.native().set_fallback_capacity(0)
    sd.native().set_fallback_capacity(4)
    _, t_stale = timed(solve, fresh, b)
    print(
        f"{label}: n {pattern.n}, nnz {pattern.nnz} | factor host {host:.2f} s, in a jit "
        f"{traced:.2f} s | {batch} matrices: one call {together:.2f} s (cpu "
        f"{together_cpu:.2f} s), one by one "
        f"{apart:.2f} s | solve {t_solve * 1e3:.1f} ms, stale handle {t_stale:.2f} s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix")
    parser.add_argument("--block", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    data = np.load(args.matrix)
    shape = tuple(int(s) for s in data["shape"])
    a = scipy.sparse.csr_matrix(
        (data["data"], data["indices"], data["indptr"]), shape=shape
    )
    keep = np.arange(args.block)
    bench(a[keep][:, keep].tocsr(), args.batch, f"leading {args.block}")
    if args.full:
        bench(a, 2, "full")


if __name__ == "__main__":
    main()
