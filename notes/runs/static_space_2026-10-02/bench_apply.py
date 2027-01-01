"""Where does a block apply spend its time, and what would an ELL matrix do?

Usage: python bench_apply.py DIM ORDER N
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import (
    EllipticFEscheme_fast,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

DIM, ORDER, N = (int(a) for a in sys.argv[1:4])


def _identity(x):
    return x


def _one(x):
    return jnp.ones(1)


def _zero(x):
    return jnp.zeros(1)


def _basis_fn(y, i, m):
    return local_lagrange_basis(y, i, m, order=ORDER, out_dim=1)


mesh = Mesh(
    dim=DIM,
    n_cells=(N,) * DIM,
    ref_quad=UnitSquareTensorized(dim=DIM, order=ORDER + 2),
    mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
)
basis = AnalyticBasis(
    nb_basis=(ORDER + 1) ** DIM, out_dim=1, mesh=mesh, local_basis=_basis_fn,
    basis_type="scalar",
)
model = AbstractPhysicalWeakModel.from_weak_form(
    LaplacianWeakForm(dim=DIM, f=_one), dirichlet=_zero
)
scheme = EllipticFEscheme_fast(model, VariablesFE(basis=basis, nb_variables=1)).prepare()
x0 = scheme.variables.dofsl
blocks, _ = jax.jit(EllipticFEscheme.element_matrices_and_residual)(scheme, x0)
conn = jnp.asarray(scheme.variables.connectivity)
n_nodes = x0.shape[0]
k = conn.shape[1]


def bench(f, *a, rep=200):
    jax.block_until_ready(f(*a))
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return (time.perf_counter() - t0) / rep * 1e6


# ---- the current apply, and its pieces (one jitted call each) -------------------
b2 = blocks.reshape(blocks.shape[0], k, k)  # out_dim = 1
x = jax.random.normal(jax.random.PRNGKey(0), x0.shape)
gathered = x[conn][..., 0]
local = jnp.einsum("eij,ej->ei", b2, gathered)
t_full = bench(jax.jit(lambda s, b, v: EllipticFEscheme._raw_block_apply(s, b, v)), scheme, blocks, x)
t_gather = bench(jax.jit(lambda v, c: v[c][..., 0]), x, conn)
t_prod = bench(jax.jit(lambda b, g: jnp.einsum("eij,ej->ei", b, g)), b2, gathered)
t_scatter = bench(
    jax.jit(lambda l, c: jnp.zeros((n_nodes,)).at[c.reshape(-1)].add(l.reshape(-1))),
    local, conn,
)
t_empty = bench(jax.jit(lambda v: v + 1.0), x)

# ---- ELL from the blocks ---------------------------------------------------------
rows = np.repeat(np.asarray(conn), k, axis=1).reshape(-1)  # (e*k*k,) row of each entry
cols = np.tile(np.asarray(conn), (1, k)).reshape(-1)
pairs = rows.astype(np.int64) * n_nodes + cols
unique, inverse = np.unique(pairs, return_inverse=True)
u_rows, u_cols = unique // n_nodes, unique % n_nodes
counts = np.bincount(u_rows, minlength=n_nodes)
width = int(counts.max())
starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
slot = np.arange(unique.size) - starts[u_rows]
ell_cols = np.repeat(np.arange(n_nodes)[:, None], width, axis=1)
ell_cols[u_rows, slot] = u_cols
entry_row = jnp.asarray(u_rows[inverse])  # per block entry: its ELL position
entry_slot = jnp.asarray(slot[inverse])
ell_cols = jnp.asarray(ell_cols)


def fill(b):
    return jnp.zeros((n_nodes, width)).at[entry_row, entry_slot].add(b.reshape(-1))


ell_vals = jax.jit(fill)(b2)
ref = EllipticFEscheme._raw_block_apply(scheme, blocks, x)[:, 0]
got = (ell_vals * x[:, 0][ell_cols]).sum(-1)
err = float(jnp.max(jnp.abs(got - ref)) / jnp.max(jnp.abs(ref)))
t_fill = bench(jax.jit(fill), b2, rep=20)
t_ell = bench(jax.jit(lambda v, c, xx: (v * xx[c]).sum(-1)), ell_vals, ell_cols, x[:, 0])

# ---- 16 vectors at once ---------------------------------------------------------
X = jax.random.normal(jax.random.PRNGKey(1), (16, n_nodes))
t_blocks16 = bench(
    jax.jit(jax.vmap(lambda xx: jnp.zeros((n_nodes,)).at[conn.reshape(-1)].add(
        jnp.einsum("eij,ej->ei", b2, xx[conn[..., None]][..., 0]).reshape(-1)))),
    X,
) / 16
t_ell16 = bench(jax.jit(lambda v, c, xx: jnp.einsum("rk,rkb->rb", v, xx.T[c])), ell_vals, ell_cols, X) / 16

nnz_block = blocks.shape[0] * k * k
print(
    f"{DIM}D Q{ORDER} {N}^{DIM}: {n_nodes} dofs, {blocks.shape[0]} cells, k={k}, "
    f"block entries {nnz_block}, ELL {n_nodes}x{width} ({unique.size} non-zeros, "
    f"{nnz_block / unique.size:.2f}x fewer)\n"
    f"  current apply {t_full:7.1f} us = gather {t_gather:6.1f} + product {t_prod:6.1f} "
    f"+ scatter {t_scatter:6.1f} (a trivial jit call: {t_empty:5.1f} us)\n"
    f"  ELL apply     {t_ell:7.1f} us  (x{t_full / t_ell:4.2f}), rel err {err:.1e}; "
    f"ELL fill from blocks {t_fill:7.1f} us (once per linearisation)\n"
    f"  16 vectors, per vector: blocks {t_blocks16:6.1f} us, ELL {t_ell16:6.1f} us "
    f"(x{t_blocks16 / t_ell16:4.2f})",
    flush=True,
)

# ---- three ways to read fewer bytes ----------------------------------------------
# (1) one shared block (all cells identical: uniform Cartesian, constant coefficient)
same = bool(jnp.max(jnp.abs(b2 - b2[:1])) <= 1e-12 * jnp.max(jnp.abs(b2)))
shared = b2[0]
t_shared = bench(
    jax.jit(lambda b, xx: jnp.zeros((n_nodes,)).at[conn.reshape(-1)].add(
        (xx[conn][..., 0] @ b.T).reshape(-1))),
    shared, x,
)
# (2) the transposed gather: each node sums its (cell, local) contributions
inc_cell, inc_local = np.nonzero(np.ones_like(np.asarray(conn), bool))
flat_node = np.asarray(conn).reshape(-1)
order = np.argsort(flat_node, kind="stable")
node_counts = np.bincount(flat_node, minlength=n_nodes)
valence = int(node_counts.max())
node_starts = np.concatenate([[0], np.cumsum(node_counts)[:-1]])
slot_n = np.arange(flat_node.size) - node_starts[flat_node[order]]
table = np.full((n_nodes, valence), flat_node.size, np.int64)  # padding -> a zero row
table[flat_node[order], slot_n] = order
table = jnp.asarray(table)


def gather_apply(b, xx):
    loc = jnp.einsum("eij,ej->ei", b, xx[conn][..., 0]).reshape(-1)
    loc = jnp.concatenate([loc, jnp.zeros(1)])
    return loc[table].sum(-1)


ok_gather = float(jnp.max(jnp.abs(gather_apply(b2, x) - ref)) / jnp.max(jnp.abs(ref)))
t_gather_apply = bench(jax.jit(gather_apply), b2, x)
# (3) float32 blocks, float64 vector and accumulation
b32 = b2.astype(jnp.float32)
t_f32 = bench(
    jax.jit(lambda b, xx: jnp.zeros((n_nodes,)).at[conn.reshape(-1)].add(
        jnp.einsum("eij,ej->ei", b, xx[conn][..., 0].astype(jnp.float32))
        .astype(jnp.float64).reshape(-1))),
    b32, x,
)
print(
    f"  (1) one shared block: {t_shared:7.1f} us (x{t_full / t_shared:4.2f}) "
    f"[cells all identical here: {same}]\n"
    f"  (2) transposed gather instead of scatter: {t_gather_apply:7.1f} us "
    f"(x{t_full / t_gather_apply:4.2f}), valence {valence}, rel err {ok_gather:.1e}\n"
    f"  (3) float32 blocks: {t_f32:7.1f} us (x{t_full / t_f32:4.2f})",
    flush=True,
)
