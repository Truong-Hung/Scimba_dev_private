"""FE classical projector: former dense mass solve vs matrix-free Jacobi-PCG.

Usage: python bench_fe_projector.py   (from the repository root)

For 2D Q1/Q2 on N x N cells, prints the CG iteration count, the relative gap
between the two routes, the time of the first call (trace + compile + run) and
of a warm call, and the temporary memory XLA reserves for the compiled program
(``memory_analysis().temp_size_in_bytes``). The dense route is a copy of the
code that was removed; it is only compiled (not run) when its matrix would not
fit in memory.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.basis.analytic_bases import (  # noqa: E402
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import (  # noqa: E402
    AnalyticBasis,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (  # noqa: E402
    cartesian_mesh,
)
from scimba_jax.linear_approximation.solvers.krylov import cg_lax  # noqa: E402
from scimba_jax.linear_approximation.variables.mass import (  # noqa: E402
    assembled_diagonal,
    mass_matvec,
)
from scimba_jax.linear_approximation.variables.variables_fe import (  # noqa: E402
    VariablesFE,
)

#: Above this many bytes for the dense matrix alone, the dense route is
#: compiled for its memory report but not run.
DENSE_RUN_LIMIT = 4e9


def target(x):
    return (jnp.sin(3.0 * x[:, 0]) * jnp.cos(2.0 * x[:, 1]))[:, None]


def variables(order, n):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=order + 2)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local_lagrange_basis(
            y, i, m, order=order, out_dim=1
        ),
        basis_type="scalar",
    )
    return VariablesFE(basis=basis, nb_variables=1)


def dense_projector(vp):
    """The removed route: assembled global mass and ``jnp.linalg.solve``."""
    mesh = vp.mesh
    n_nodes = vp.n_nodes_total
    nb_basis = vp.trial_basis.nb_basis
    connectivity = vp.connectivity
    mass_locals, rhs_locals = VariablesFE._local_mass_and_rhs(vp, target)
    rhs = (
        jnp.zeros((n_nodes, 1)).at[connectivity.ravel()].add(rhs_locals.reshape(-1, 1))
    )
    shape = (mesh.n_cells_total, nb_basis, nb_basis)
    rows = jnp.broadcast_to(connectivity[:, :, None], shape).ravel()
    cols = jnp.broadcast_to(connectivity[:, None, :], shape).ravel()
    m_global = jnp.zeros((n_nodes, n_nodes)).at[rows, cols].add(mass_locals.ravel())
    return jnp.linalg.solve(m_global, rhs)


def cg_projector(vp):
    return VariablesFE._classical_projector_pure(vp, target)


def iterations(vp):
    mass_locals, rhs_locals = VariablesFE._local_mass_and_rhs(vp, target)
    n = vp.n_nodes_total
    rhs = jnp.zeros(n).at[vp.connectivity.ravel()].add(rhs_locals[..., 0].ravel())
    inverse = 1.0 / assembled_diagonal(mass_locals, vp.connectivity, n)
    _, n_iter, _ = cg_lax(
        mass_matvec(mass_locals, vp.connectivity, n),
        rhs,
        tol=1e-13 * jnp.linalg.norm(rhs),
        precond=lambda r: inverse * r,
    )
    return int(n_iter)


def measure(fn, vp, run=True, rep=3):
    jitted = jax.jit(fn)
    t0 = time.perf_counter()
    compiled = jitted.lower(vp).compile()
    temp = compiled.memory_analysis().temp_size_in_bytes
    if not run:
        return None, time.perf_counter() - t0, float("nan"), temp
    out = jax.block_until_ready(compiled(vp))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(compiled(vp))
    return out, first, (time.perf_counter() - t0) / rep * 1e3, temp


print(
    f"{'case':10s} {'dofs':>7s} {'it':>4s} {'gap':>9s} | "
    f"{'dense 1st':>9s} {'warm ms':>9s} {'temp MB':>9s} | "
    f"{'cg 1st':>7s} {'warm ms':>8s} {'temp MB':>8s}"
)
for order in (1, 2):
    for n in (32, 128):
        vp = variables(order, n)
        n_dofs = vp.n_nodes_total
        run_dense = n_dofs**2 * 8 < DENSE_RUN_LIMIT
        cg_out, cg_first, cg_warm, cg_temp = measure(cg_projector, vp)
        try:
            d_out, d_first, d_warm, d_temp = measure(dense_projector, vp, run_dense)
            d_temp_txt = f"{d_temp / 1e6:9.1f}"
        except Exception as error:  # noqa: BLE001
            d_out, d_first, d_warm = None, float("nan"), float("nan")
            d_temp_txt = f"{type(error).__name__:>9s}"
        gap = (
            float(np.abs(np.asarray(cg_out) - np.asarray(d_out)).max())
            / float(np.abs(np.asarray(d_out)).max())
            if d_out is not None
            else float("nan")
        )
        print(
            f"Q{order} {n:3d}^2   {n_dofs:7d} {iterations(vp):4d} {gap:9.1e} | "
            f"{d_first:9.2f} {d_warm:9.1f} {d_temp_txt} | "
            f"{cg_first:7.2f} {cg_warm:8.2f} {cg_temp / 1e6:8.2f}",
            flush=True,
        )
