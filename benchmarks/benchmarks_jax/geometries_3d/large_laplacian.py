"""A large 3D Laplacian: multigrid-preconditioned CG at millions of DOFs.

The structured box of ``geometries_3d`` (row 1), Lagrange Q1, a manufactured
solution, CG with a V(2,2) multigrid of damped Jacobi on Galerkin coarse levels,
the coarsest level solved by a dense LU or a sparse LU (``MG(coarse=...)``).
With ``n`` cells per direction and degree ``k`` the DOFs (boundary nodes
included) are ``(k n + 1)^3``: Q1 at ``n = 128`` gives 2 146 689, Q3 at ``n = 44``
gives 2 352 637. Q1 on three levels leaves ``33^3 = 35 937`` coarse DOFs (a dense
LU would need 10 GB), on four ``17^3 = 4 913``.

Run from this folder (the scimba-native package on the path for the FFI
backend of the sparse LU)::

    python large_laplacian.py --n 128 --levels 3 4 --coarse sparse
    python large_laplacian.py --space lagrange-Q3 --n 44 --levels 3 --coarse sparse

Prints, per run: DOFs, levels, coarse size, set-up (mesh, hierarchy, smoother,
coarse factorisation, compilations), the first solve (compilation included),
the second solve (the cost of a solve), CG iterations, final residual and the
relative L2 error.
"""

import argparse
import gc
import time

import scimba
from benchmark_utils import geometries3d


def main() -> None:
    """Parse the options and run every (levels, coarse) combination once."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=128, help="cells per direction")
    parser.add_argument("--levels", type=int, nargs="+", default=[3, 4])
    parser.add_argument(
        "--coarse", nargs="+", default=["sparse"], choices=["lu", "sparse", "smoother"]
    )
    parser.add_argument("--space", default="lagrange-Q1")
    args = parser.parse_args()

    from scimba_jax.linear_approximation.solvers import sparse_direct

    print(f"sparse direct backend: {sparse_direct.backend_of()}")
    header = (
        f"{'levels':>6} {'coarse':>7} {'dofs':>9} {'n_coarse':>8} {'setup':>7} "
        f"{'1st':>7} {'2nd':>7} {'its':>4} {'residual':>9} {'l2':>9}"
    )
    print(header)
    for n_levels in args.levels:
        if args.n % 2 ** (n_levels - 1):
            raise SystemExit(f"--n {args.n} does not coarsen {n_levels - 1} times")
        order = geometries3d.SPACES[args.space][1]
        n_coarse = (order * (args.n // 2 ** (n_levels - 1)) + 1) ** 3
        for coarse in args.coarse:
            start = time.perf_counter()
            result, scheme = geometries3d.measure(
                "box", args.n, args.space, "mg-jacobi", n_levels, coarse=coarse
            )
            l2 = geometries3d.relative_l2(scheme, args.space)
            del scheme
            gc.collect()
            print(
                f"{n_levels:>6} {coarse:>7} {result['n_dofs']:>9} {n_coarse:>8} "
                f"{result['setup']:>7.1f} {result['first']:>7.1f} "
                f"{result['second']:>7.2f} {result['n_iter']:>4} "
                f"{result['residual']:>9.1e} {l2:>9.2e}",
                flush=True,
            )
            del result
            scimba.clear_caches()
            gc.collect()
            print(f"  (row wall time {time.perf_counter() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
