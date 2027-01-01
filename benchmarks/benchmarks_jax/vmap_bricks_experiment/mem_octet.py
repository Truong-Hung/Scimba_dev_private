"""Compiled temp memory of the batched solve (XLA memory analysis)."""

import sys

import jax

from octet_setup import EllipticFEscheme, batched_bricks, build, cell_problem, solver, strains_batch

scheme, mg, basis6, tol = build()
for B in [int(b) for b in sys.argv[1].split(",")]:
    S = strains_batch(basis6, B)

    def batch(scheme, mg, strains):
        return EllipticFEscheme.solve_pure_batch(
            cell_problem, scheme, strains, solver=solver(mg, tol)
        )

    m = jax.jit(batch).lower(scheme, mg, S).compile().memory_analysis()
    print(
        f"bricks {batched_bricks.ENABLED} B={B}: temp {m.temp_size_in_bytes / 2**20:.0f} MiB, "
        f"args {m.argument_size_in_bytes / 2**20:.0f} MiB, out {m.output_size_in_bytes / 2**20:.0f} MiB",
        flush=True,
    )
