"""Schwarz subdomains on S of the JET k = 1 linear MHD: dense against sparse local solves.

python bench_subdomains.py --case jet_separatrix --parts 16 [--solvers inverse,sparse]
Per local solver: set-up of the preconditioner, one application (jit), FGMRES
iterations and time to rtol 1e-8, footprint after the set-up.
"""

import argparse
import ctypes
import gc
import os
import sys
import time

# needs scimba-plasma-dev (its examples/linear_mhd/common.py on the path)
import common  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402

import scimba  # noqa: E402
from scimba_jax.linear_approximation.solvers.mode_solvers import (
    schwarz_inverse,
    solve_mode,
)  # noqa: E402
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains  # noqa: E402
from scimba_plasma_jax.linear_mhd.preconditioners import ReducedProblem  # noqa: E402

_libc = ctypes.CDLL("/usr/lib/libproc.dylib")
_buf = ctypes.create_string_buffer(1024)


def footprint():
    if _libc.proc_pid_rusage(os.getpid(), 2, _buf) != 0:
        return 0.0
    return int.from_bytes(_buf.raw[72:80], "little") / 2**30


p = argparse.ArgumentParser()
p.add_argument("--case", default="jet_separatrix_coarse")
p.add_argument("--refinement", type=int, default=1)
p.add_argument("--parts", type=int, default=4)
p.add_argument("--combine", default="restricted")
p.add_argument("--solvers", default="inverse,sparse")
p.add_argument("--mode", type=int, default=1)
a = p.parse_args()
args = argparse.Namespace(
    case=a.case,
    refinement=a.refinement,
    levels=1,
    rho="constant",
    diagram=1,
    order=1,
    magnetic_degree=2,
    modes="0,1",
    n_phi=0,
    cfl=1.0,
    no_current=False,
    no_pressure=False,
    wall="fixed" if a.case == "jet_wall" else "slip",
    stabilise=0.0,
)
case, spaces, mhd, dt = common.set_up(args)
problem = ReducedProblem(mhd, dt, case.axis)
matrix = problem.matrix(a.mode)
carrier = problem.carrier
rng = np.random.default_rng(0)
b = scimba.xp.asarray(rng.standard_normal(matrix.shape[0]))
print(
    f"S: n {matrix.shape[0]}, nnz {matrix.nnz}; footprint {footprint():.2f} GB",
    flush=True,
)
for solver in a.solvers.split(","):
    gc.collect()
    before = footprint()
    t0 = time.perf_counter()
    schwarz = Schwarz(
        Subdomains(parts=a.parts, overlap=1), combine=a.combine, local_solver=solver
    )
    inverse = schwarz_inverse(schwarz, carrier, matrix, problem.wide_stencil)
    jax.block_until_ready(jax.tree_util.tree_leaves(inverse))
    setup = time.perf_counter() - t0
    after = footprint()
    state = inverse.preconditioner.state
    apply = jax.jit(lambda inv, r: inv(r))
    jax.block_until_ready(apply(inverse, b))
    t0 = time.perf_counter()
    for _ in range(5):
        jax.block_until_ready(apply(inverse, b))
    one = (time.perf_counter() - t0) / 5
    solve_mode(problem.operator, a.mode, b, inverse, "fgmres:50", 1e-8, 400)  # compile
    t0 = time.perf_counter()
    x, report = solve_mode(problem.operator, a.mode, b, inverse, "fgmres:50", 1e-8, 400)
    jax.block_until_ready(x)
    solve = time.perf_counter() - t0
    width = state.data[0].shape[1] if hasattr(state.data[0], "shape") else "?"
    factor = state.data[-1]
    if state.sizes[1] == "sparse":
        from scimba_jax.linear_approximation.solvers import sparse_direct

        fill = sum(
            sparse_direct.native().fill(int(h))
            for h in np.unique(np.asarray(factor.handles))
        )
        stored = f"L+U {fill / 1e6:.1f}M entries, 12 B each: {12 * fill / 2**30:.2f} GB"
    else:
        leaves = jax.tree_util.tree_leaves(factor)
        stored = f"{sum(x.nbytes for x in leaves) / 2**30:.2f} GB stored"
    print(
        f"{solver:8s} (stored as {state.sizes[1]}), width {width}, {stored}: set-up {setup:.1f} s, "
        f"footprint +{after - before:.2f} GB, one application {one * 1e3:.1f} ms, "
        f"FGMRES {int(report.iterations)} its, {solve:.1f} s, residual {float(report.residual):.1e}",
        flush=True,
    )
    del inverse, state
