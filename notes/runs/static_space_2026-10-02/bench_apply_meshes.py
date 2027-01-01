"""Block apply: scatter-add (current) vs routing gather vs float32, on several meshes.

The routing gather is TensorGalerkin's reduce (a precomputed routing matrix)
in ELL form: each node sums its (cell, local index) contributions.
"""

import importlib.util
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, "benchmarks/benchmarks_jax/geometries_2d")
from benchmark_utils import geometries  # noqa: E402

from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import (  # noqa: E402
    EllipticFEscheme_fast,
)

geometries.FAMILY = "lagrange"
geometries.EllipticFEscheme = EllipticFEscheme_fast


def bench(f, *a, rep=200):
    jax.block_until_ready(f(*a))
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return (time.perf_counter() - t0) / rep * 1e6


def measure(label, scheme):
    x0 = scheme.variables.dofsl
    blocks, _ = jax.jit(EllipticFEscheme.element_matrices_and_residual)(scheme, x0)
    conn = jnp.asarray(scheme.variables.connectivity)
    n_nodes, out_dim = x0.shape
    n_cells, k = conn.shape
    b = blocks.reshape(n_cells, k * out_dim, k * out_dim)
    x = jax.random.normal(jax.random.PRNGKey(0), x0.shape)

    def scatter(b, xx):
        loc = jnp.einsum("eij,ej->ei", b, xx[conn].reshape(n_cells, -1))
        return (
            jnp.zeros((n_nodes, out_dim))
            .at[conn.reshape(-1)]
            .add(loc.reshape(-1, out_dim))
        )

    flat = np.asarray(conn).reshape(-1)
    order = np.argsort(flat, kind="stable")
    counts = np.bincount(flat, minlength=n_nodes)
    valence = int(counts.max())
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    slot = np.arange(flat.size) - starts[flat[order]]
    table = np.full((n_nodes, valence), flat.size, np.int64)
    table[flat[order], slot] = order
    table = jnp.asarray(table)

    def routed(b, xx):
        loc = jnp.einsum("eij,ej->ei", b, xx[conn].reshape(n_cells, -1))
        loc = jnp.concatenate([loc.reshape(-1, out_dim), jnp.zeros((1, out_dim))])
        return loc[table].sum(1)

    b32 = b.astype(jnp.float32)

    def scatter32(b, xx):
        loc = jnp.einsum(
            "eij,ej->ei", b, xx[conn].reshape(n_cells, -1).astype(jnp.float32)
        )
        return (
            jnp.zeros((n_nodes, out_dim))
            .at[conn.reshape(-1)]
            .add(loc.astype(jnp.float64).reshape(-1, out_dim))
        )

    # In a COMPILED loop, as a Krylov iteration sees it: 100 applications
    # chained in a fori_loop, the scheme flattened once, the loop-invariant
    # work (Dirichlet mask) hoisted. Normalised to keep the iterate bounded.
    def looped(apply):
        def run(sc, bl, xx):
            def body(_, v):
                w = apply(sc, bl, v)
                return w / jnp.max(jnp.abs(w))
            return jax.lax.fori_loop(0, 100, body, xx)
        return jax.jit(run)

    lib = looped(lambda sc, bl, v: EllipticFEscheme._block_apply(sc, bl, v))

    def lib_routed(sc, bl, v):
        out = routed(bl.reshape(n_cells, k * out_dim, k * out_dim), v)
        scale = sc.boundary_scale
        for name in sc.pde.boundary_conditions:
            nodes = jnp.asarray(sc._boundary_nodes(name)[0])
            mask = jnp.zeros((n_nodes, 1)).at[nodes].set(1.0)
            out = out + jnp.asarray(scale[name]) * mask * (v - out)
        return out

    rt = looped(lib_routed)
    diff = float(jnp.max(jnp.abs(lib(scheme, blocks, x) - rt(scheme, blocks, x))))
    t_lib_loop = bench(lib, scheme, blocks, x, rep=10) / 100
    t_rt_loop = bench(rt, scheme, blocks, x, rep=10) / 100
    print(f"    IN A COMPILED LOOP, per application: library {t_lib_loop:6.1f} us | "
          f"routed {t_rt_loop:6.1f} us (x{t_lib_loop / t_rt_loop:4.2f}, |diff| {diff:.0e})", flush=True)
    ref = scatter(b, x)
    err = float(jnp.max(jnp.abs(routed(b, x) - ref)) / jnp.max(jnp.abs(ref)))
    t_s = bench(jax.jit(scatter), b, x)
    t_r = bench(jax.jit(routed), b, x)
    t_32 = bench(jax.jit(scatter32), b32, x)
    # locality of the numbering: mean |node index spread| inside a cell
    spread = float(np.mean(np.ptp(np.asarray(conn), axis=1)))
    print(
        f"{label:34s} {n_nodes:6d} dofs {n_cells:5d} cells k={k:2d} valence max "
        f"{valence:2d} mean {counts.mean():4.2f}, mean in-cell index spread "
        f"{spread:7.0f} | scatter {t_s:6.1f} us | routed {t_r:6.1f} us "
        f"(x{t_s / t_r:4.2f}, err {err:.0e}) | f32 {t_32:6.1f} us (x{t_s / t_32:4.2f})",
        flush=True,
    )


for name, n in (("case_square", 64), ("case_mapped_disk", 64), ("case_unstructured_disk", 48)):
    scheme, _ = getattr(geometries, name)(n, "fem", 2)
    measure(f"{name} Q2 n={n}", scheme)

spec = importlib.util.spec_from_file_location(
    "mhd",
    "examples/examples_jax/fem/solve/time_dependent/advanced_examples/"
    "2d_current_hole_reduced_mhd.py",
)
mhd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mhd)
mhd.EllipticFEscheme = EllipticFEscheme_fast
hierarchy = mhd.make_mesh_hierarchy(mhd.MESH_SIZE, mhd.N_LEVELS)
mesh = mhd.make_mesh(hierarchy[mhd.N_LEVELS - 1])
scalar_scheme, _ = mhd.initial_flux(mesh)
measure("MHD Gmsh mesh Q2, scalar", scalar_scheme)
