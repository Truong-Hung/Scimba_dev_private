"""Operator application per Krylov iteration, measured IN a compiled loop.

Variants, all checked against the stored blocks first:
  blocks   : gather, k x k product per cell, scatter (the library's route)
  shared   : one block for every cell (uniform mesh, constant coefficient)
  mf-dense : D_hat at the points (geometry and weight folded in), the
             reference table applied whole: B^T D B on the fly
  mf-sum   : same, the table applied direction by direction (sum
             factorisation, tensor Lagrange on a tensor quadrature)

Usage: python bench_matfree.py DIM ORDER N MESH   (MESH: uniform | stretched)
"""

import itertools
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem import elliptic_fe_scheme_fast as F
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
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
MESH = sys.argv[4]


def _identity(x):
    return x


def _stretch(x):
    return x + 0.4 * x**2


def _stretch_inv(y):
    return (-1.0 + jnp.sqrt(1.0 + 1.6 * y)) / 0.8


def _one(x):
    return jnp.ones(1)


def _zero(x):
    return jnp.zeros(1)


def _basis_fn(y, i, m):
    return local_lagrange_basis(y, i, m, order=ORDER, out_dim=1)


mapping = (
    InvertibleFunction(_identity, _identity)
    if MESH == "uniform"
    else InvertibleFunction(_stretch, _stretch_inv)
)
mesh = Mesh(
    dim=DIM,
    n_cells=(N,) * DIM,
    ref_quad=UnitSquareTensorized(dim=DIM, order=ORDER + 2),
    mapping=Mapping(mappings=[mapping]),
)
basis = AnalyticBasis(
    nb_basis=(ORDER + 1) ** DIM, out_dim=1, mesh=mesh, local_basis=_basis_fn,
    basis_type="scalar",
)
# No Dirichlet: the blocks carry the lifting's 1 - s on constrained columns,
# which the bare products below do not; natural boundary, same product.
model = AbstractPhysicalWeakModel.from_weak_form(LaplacianWeakForm(dim=DIM, f=_one))
scheme = F.EllipticFEscheme_fast(model, VariablesFE(basis=basis, nb_variables=1)).prepare()
x0 = scheme.variables.dofsl
blocks, _ = jax.jit(EllipticFEscheme.element_matrices_and_residual)(scheme, x0)
conn = jnp.asarray(scheme.variables.connectivity)
n_nodes = x0.shape[0]
n_cells, k = conn.shape
b2 = blocks.reshape(n_cells, k, k)

# ---- D_hat at the points, geometry and weight folded in ----------------------------
refs = scheme._block_refs
_, geometry, (xq, w0, scalar0) = refs  # scalar0: (q, 1+d, k), relative to cell 0
jets = jnp.zeros(xq.shape[:2] + (1 + DIM,))
_, d = jax.jit(lambda s, xx, j: F.EllipticFEscheme_fast._point_tangents(s, xx, j, True))(
    scheme, xq, jets
)  # (c, q, e, 1+d, n_u)
dq = d[:, :, 0]  # (c, q, 1+d, 1+d), scalar
if geometry is not None:
    fold, ratio = geometry
    dq = jnp.einsum("cqbB,cqba,cqaA->cqBA", fold, dq, fold) * ratio[:, :, None, None]
dq = dq * w0[None, :, None, None]
n_q = scalar0.shape[0]

# ---- 1D tables for the sum factorisation -------------------------------------------
p1 = ORDER + 1
nodes1 = np.linspace(0.0, 1.0, p1)
pts1 = np.asarray(mesh.ref_quad.points_1d)
n1 = pts1.size


def lag(t, i):
    out = 1.0
    for j in range(p1):
        if j != i:
            out = out * (t - nodes1[j]) / (nodes1[i] - nodes1[j])
    return out


V1 = np.array([[lag(t, i) for i in range(p1)] for t in pts1])
h = 1e-7
G1 = np.array([[(lag(t + h, i) - lag(t - h, i)) / (2 * h) for i in range(p1)] for t in pts1])
# unit-cell table, tensor ordering (first axis slowest, as itertools.product)
idx_q = list(itertools.product(range(n1), repeat=DIM))
idx_k = list(itertools.product(range(p1), repeat=DIM))
unit = np.zeros((n_q, 1 + DIM, k))
for qi, qa in enumerate(idx_q):
    for ki, ka in enumerate(idx_k):
        unit[qi, 0, ki] = np.prod([V1[qa[a], ka[a]] for a in range(DIM)])
        for g in range(DIM):
            unit[qi, 1 + g, ki] = np.prod(
                [(G1 if a == g else V1)[qa[a], ka[a]] for a in range(DIM)]
            )
values_ok = np.allclose(unit[:, 0], np.asarray(scalar0[:, 0]), atol=1e-10)
# cell-0 gradients = M0(q) @ unit gradients: fold M0 into D too, so that the
# sum-factorised route works on the UNIT tables
M0 = np.einsum("qak,qkb->qab", np.asarray(scalar0[:, 1:]), np.linalg.pinv(unit[:, 1:]))
fold0 = np.zeros((n_q, 1 + DIM, 1 + DIM))
fold0[:, 0, 0] = 1.0
fold0[:, 1:, 1:] = M0
dq_unit = jnp.einsum("qbB,cqba,qaA->cqBA", fold0, dq, fold0)
V1j, G1j = jnp.asarray(V1), jnp.asarray(G1)


def scatter(loc):
    return jnp.zeros((n_nodes,)).at[conn.reshape(-1)].add(loc.reshape(-1))


def apply_blocks(v):
    return scatter(jnp.einsum("eij,ej->ei", b2, v[conn]))


shared_block = b2[0]


def apply_shared(v):
    return scatter(v[conn] @ shared_block.T)


def apply_mf_dense(v):
    th = v[conn]  # (c, k)
    jet = jnp.einsum("qak,ck->cqa", scalar0, th)
    y = jnp.einsum("cqab,cqb->cqa", dq, jet)
    return scatter(jnp.einsum("qak,cqa->ck", scalar0, y))


def forward_sf(th):
    """(c, k) -> (c, q, 1+d): values and unit gradients, axis by axis."""
    t = th.reshape((n_cells,) + (p1,) * DIM)
    comps = []
    for g in range(-1, DIM):  # -1: value
        u = t
        for a in range(DIM):
            table = G1j if a == g else V1j
            u = jnp.tensordot(u, table, axes=([1], [1]))  # new axis appended
        comps.append(u.reshape(n_cells, -1))
    return jnp.stack(comps, axis=-1)


def backward_sf(y):
    """(c, q, 1+d) -> (c, k): the transpose of forward_sf."""
    out = 0.0
    for gi, g in enumerate(range(-1, DIM)):
        u = y[..., gi].reshape((n_cells,) + (n1,) * DIM)
        for a in range(DIM):
            table = G1j if a == g else V1j
            u = jnp.tensordot(u, table, axes=([1], [0]))
        out = out + u.reshape(n_cells, -1)
    return out


def apply_mf_sum(v):
    jet = forward_sf(v[conn])
    y = jnp.einsum("cqab,cqb->cqa", dq_unit, jet)
    return scatter(backward_sf(y))


def looped(apply):
    def run(v):
        def body(_, w):
            w = apply(w)
            return w / jnp.max(jnp.abs(w))

        return jax.lax.fori_loop(0, 100, body, v)

    return jax.jit(run)


def bench(f, v, rep=10):
    jax.block_until_ready(f(v))
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(v))
    return (time.perf_counter() - t0) / rep / 100 * 1e6


x = jax.random.normal(jax.random.PRNGKey(0), (n_nodes,))
ref = apply_blocks(x)
scale = float(jnp.max(jnp.abs(ref)))
variants = {"blocks": apply_blocks, "mf-dense": apply_mf_dense, "mf-sum": apply_mf_sum}
if MESH == "uniform":
    variants["shared"] = apply_shared
line = []
t_ref = None
for name, f in variants.items():
    err = float(jnp.max(jnp.abs(f(x) - ref))) / scale
    t = bench(looped(f), x)
    t_ref = t if t_ref is None else t_ref
    line.append(f"{name} {t:7.1f} us (x{t_ref / t:4.2f}, err {err:.0e})")
bytes_blocks = k * k
bytes_d = n_q * (1 + DIM) ** 2
print(
    f"{DIM}D Q{ORDER} {N}^{DIM} {MESH:9s} {n_nodes:6d} dofs k={k:3d} n_q={n_q:3d} "
    f"| reals read per cell: blocks {bytes_blocks}, D_hat {bytes_d} "
    f"| unit table matches values: {values_ok}\n    " + " | ".join(line),
    flush=True,
)
