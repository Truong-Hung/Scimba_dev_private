"""A/B timing of the mono/multi FE merge on the heavier paths.

Unstructured mesh and multi-patch containers (the geometry benchmark's rows),
the reduced MHD current hole (100 steps), the camembert FWI (forward
predictions, then one truncated inversion stage).

Usage (from the repository root): python fe_merge_bench2.py LABEL PART
PART: geometries | mhd | fwi
"""

import importlib.util
import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
LABEL, PART = sys.argv[1], sys.argv[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if PART == "geometries":
    sys.path.insert(0, "benchmarks/benchmarks_jax/geometries_2d")
    from benchmark_utils import geometries as G

    for name, build in (
        ("5 patches Nitsche", G.case_patches_uniform),
        ("5 patches C0", G.case_patches_conforming),
    ):
        n = G.size_for(build, "fem", 2, 20000, granularity=4)
        for which in ("none", "mg-jacobi"):
            r = G.measure(build, n, "fem", 2, which)
            print(
                f"{LABEL} {name:18s} {which:9s} {r['n_dofs']:6d} dofs | setup "
                f"{r['setup']:5.2f} s | 1st {r['first']:5.2f} s | 2nd "
                f"{r['second'] * 1e3:7.1f} ms | it {r['n_iter']} | res {r['residual']:.1e}",
                flush=True,
            )

if PART == "mhd":
    mhd = load(
        "mhd",
        "examples/examples_jax/fem/solve/time_dependent/advanced_examples/"
        "2d_current_hole_reduced_mhd.py",
    )
    start = time.perf_counter()
    scheme, dofsl, times, magnetic, kinetic, _ = mhd.run(t_final=100.0, snapshots=())
    print(
        f"{LABEL} MHD 100 steps: {time.perf_counter() - start:.1f} s | E_mag "
        f"{magnetic[-1]:.9f} E_kin {kinetic[-1]:.6e} | max|dofs| "
        f"{float(np.max(np.abs(np.asarray(dofsl)))):.6f}",
        flush=True,
    )

if PART == "fwi":
    fwi = load("fwi", "examples/examples_jax/inverse/fwi_camembert.py")
    inversion = fwi.INVERSION
    for k in range(2):
        start = time.perf_counter()
        pred = inversion.predictions(fwi.TrueDisc(), fwi.FREQS)
        print(
            f"{LABEL} FWI forward {k}: {time.perf_counter() - start:.2f} s | "
            f"|pred| {np.linalg.norm(pred):.10e}",
            flush=True,
        )
    inversion.max_iters = 20
    inversion.check_every = 10
    start = time.perf_counter()
    medium = inversion.run_stage(
        fwi.initial_medium(), fwi.SCHEDULE[0], jax.random.PRNGKey(0)
    )[0].medium
    print(
        f"{LABEL} FWI stage (20 L-BFGS iterations): "
        f"{time.perf_counter() - start:.1f} s | velocity error "
        f"{fwi.velocity_error(medium):.6%}",
        flush=True,
    )
