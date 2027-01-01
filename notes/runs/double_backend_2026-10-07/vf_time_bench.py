"""Solve time of the rotating-Gaussian FV transport, two levels, both meshes.

Usage: vf_time_bench.py LEVEL...   (backend from SCIMBA_BACKEND; runs
examples/examples_jax/vf/hyperbolic/transport_rotating_gaussian_2d.py, a
__scimba copy when measured, without its plots)
"""

import importlib.util
import pathlib
import sys

path = pathlib.Path(__file__).parents[3] / (
    "examples/examples_jax/vf/hyperbolic/transport_rotating_gaussian_2d.py"
)
spec = importlib.util.spec_from_file_location("vf_example", path)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)

for level in (int(a) for a in sys.argv[1:]):
    for name, run in (("unstructured", example.unstructured_run), ("blocks", example.block_run)):
        out = run(level)
        print(
            f"{name:12s} {level:3d} cells {out['n_cells']:6d} steps {out['nt']:4d} "
            f"setup {out['setup_seconds']:6.2f} s  solve {out['solve_seconds']:6.2f} s  "
            f"L1 {out['error']:.10e}",
            flush=True,
        )
