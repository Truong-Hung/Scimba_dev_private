"""Where a DG assembly spends its time: volume, interior faces, whole (2D SIPG).

Usage: python dg_profile.py ORDER N   (from the repository root)
"""

import sys
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import test_dg_block_linearization as T  # noqa: E402
from scimba_jax.linear_approximation.galerkin.dg import elliptic_dg_scheme as M  # noqa: E402

ORDER, N = int(sys.argv[1]), int(sys.argv[2])
cls = M.EllipticDGscheme


def bench(fn, *a, rep=5):
    fn = jax.jit(fn)
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(fn(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


def volume(sp, d):
    def one(cell):
        def rows(theta):
            b, lin = cls._assembly_local_volume_cell_pure(
                sp, M._CellDofs((cell,), (theta,)), cell
            )
            return b - lin

        return jax.jacrev(rows)(d[cell]), rows(d[cell])

    return jax.vmap(one)(jnp.arange(sp.variables.mesh.n_cells_total))


def faces(sp, d):
    mesh = sp.variables.mesh
    nb_l, nb_r = (jnp.asarray(a) for a in mesh.face_neighbors_numpy(mesh.internal_faces_idx))
    measures = M._cell_measures(mesh)

    def one(face):
        cl, cr = nb_l[face], nb_r[face]

        def rows(tl, tr):
            return cls._assembly_local_interior_flux_face_pure(
                sp, M._CellDofs((cl, cr), (tl, tr)), face, measures
            )

        return jax.jacrev(rows, argnums=(0, 1))(d[cl], d[cr]), rows(d[cl], d[cr])

    return jax.vmap(one)(jnp.arange(mesh.internal_faces_idx.shape[0]))


for taylor in (False, True):
    sp = T._scheme(2, ORDER, N, T._laplacian(2), taylor=taylor)
    d = 0.1 + 0.0 * sp.variables.dofsl
    out = []
    for name, fn in (
        ("volume", volume),
        ("faces", faces),
        ("blocks+res", cls.element_matrices_and_residual),
        ("residual", cls._assembly_scheme_pure),
    ):
        first, t = bench(fn, sp, d)
        out.append(f"{name} {t:6.1f} ms (1st {first:4.2f} s)")
    print(f"{'Taylor' if taylor else 'Lagrange'} Q{ORDER} {N}^2 | " + " | ".join(out), flush=True)
