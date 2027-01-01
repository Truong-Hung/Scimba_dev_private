"""Snapshot of every EllipticFEscheme entry point, to check the mono/multi merge.

Usage (from the repository root):
    python notes/runs/static_space_2026-10-02/fe_merge_snapshot.py save OUT.npz
    python notes/runs/static_space_2026-10-02/fe_merge_snapshot.py compare A.npz B.npz
"""

import sys
import traceback

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import test_fast_assembly as F  # noqa: E402
from tests.test_jax.linear_approximation import (  # noqa: E402
    test_fem_block_linearization as B,
)
from tests.test_jax.linear_approximation import test_nonlocal_boundary as NL  # noqa: E402
from tests.test_jax.linear_approximation import (  # noqa: E402
    test_fast_assembly_multi_space as M,
)


def schemes():
    """Yield ``(label, scheme)`` over every case the merge must preserve."""
    for label, order, n, make, out_dim in F.CASES:
        general, fast = F._pair(order, n, make, out_dim)
        yield f"{label} general", general
        yield f"{label} fast", fast
    for mesh_kind, build in F.MESHES.items():
        for name, (make, out_dim) in F.MODELS.items():
            general, fast = build(2, 2, make(), out_dim)
            yield f"{mesh_kind} {name} general", general
            yield f"{mesh_kind} {name} fast", fast
    for family, order in (("RT", 0), ("RT", 1), ("Nedelec", 0), ("Nedelec", 1)):
        for mesh_kind in ("uniform", "stretched"):
            general, fast = F._vector_pair(family, order, mesh_kind)
            yield f"{family}{order} {mesh_kind} general", general
            yield f"{family}{order} {mesh_kind} fast", fast
    for case, (make, op, _) in F.ORDER_CASES.items():
        for mesh_kind, build in F.ORDER_MESHES.items():
            general, fast = build(
                2, 2, make(), 1, post_processing=None if op is None else op()
            )
            yield f"order2 {case} {mesh_kind} general", general
            yield f"order2 {case} {mesh_kind} fast", fast
    for scale in (None, [0.0, 1.0, 0.5, 0.3], [1.0, 0.0, 1.0, 0.0]):
        for assembly in ("general", None):
            yield (
                f"mixed scale={scale} {assembly}",
                B._make_scheme(
                    2, 3, B._MixedModel(), boundary_scale=scale, assembly=assembly
                ),
            )
    for out_dim, scale in ((1, None), (1, [0.6, 1.0, 0.8]), (2, [0.6, 1.0, 0.8])):
        yield (
            f"nonlocal o={out_dim} scale={scale}",
            NL._square_scheme(NL._SquareModel(NL._SmoothKernel(), out_dim), out_dim, scale),
        )
    for case in M.CASES:
        for mesh_kind in ("uniform", "stretched"):
            general, fast = M._pair(case, mesh_kind)
            yield f"multi {case} {mesh_kind} general", general
            yield f"multi {case} {mesh_kind} fast", fast


def entries(scheme):
    """Every entry point at a random point, as a dict of arrays."""
    cls = type(scheme)
    shape = scheme._initial_dofs().shape
    d = 0.3 * jax.random.normal(jax.random.PRNGKey(0), shape)
    v = jax.random.normal(jax.random.PRNGKey(1), shape)
    out = {}

    def put(key, fn):
        try:
            value = fn()
            for i, leaf in enumerate(jax.tree_util.tree_leaves(value)):
                out[f"{key}.{i}"] = np.asarray(leaf)
        except Exception as error:  # noqa: BLE001
            out[f"{key}.error"] = np.asarray(f"{type(error).__name__}: {error}"[:300])

    put("residual", lambda: jax.jit(cls._assembly_scheme_pure)(scheme, d))
    put(
        "blocks_res",
        lambda: jax.jit(cls.element_matrices_and_residual)(scheme, d),
    )
    put("jvp", lambda: jax.jit(cls._jacobian_vector_product)(scheme, d, v))
    put("jacobian", lambda: jax.jit(cls._jacobian_scheme)(scheme, d))

    def linearized():
        res, op = cls._linearize_scheme(scheme, d)
        return res, op(v)

    put("linearize", lambda: jax.jit(linearized)())

    def block_apply():
        blocks = cls.element_matrices(scheme, d)
        return cls._block_apply(scheme, blocks, v), cls.block_row_apply(
            scheme, blocks, v, 0
        )

    put("block_apply", lambda: jax.jit(block_apply)())

    def coo():
        blocks = jax.jit(cls.element_matrices)(scheme, d)
        values, rows, cols = cls.coo_from_blocks(scheme, blocks)
        n = int(np.prod(shape))
        return jnp.zeros((n, n)).at[rows, cols].add(values)

    put("coo_dense", coo)

    def csr():
        values, indices, indptr = scheme.sparse_jacobian(d)
        n = indptr.size - 1
        rows = np.repeat(np.arange(n), np.diff(indptr))
        return jnp.zeros((n, n)).at[rows, indices].add(values)

    put("csr_dense", csr)
    return out


def save(path):
    data = {}
    for label, scheme in schemes():
        try:
            for key, value in entries(scheme).items():
                data[f"{label}|{key}"] = value
        except Exception:  # noqa: BLE001
            data[f"{label}|build.error"] = np.asarray(traceback.format_exc()[-300:])
        print("done", label, flush=True)
    np.savez(path, **data)


def compare(path_a, path_b):
    a, b = np.load(path_a), np.load(path_b)
    worst = 0.0
    for key in sorted(set(a.files) | set(b.files)):
        if key not in a.files or key not in b.files:
            print("MISSING", key, "in", "after" if key in a.files else "before")
            continue
        x, y = a[key], b[key]
        if x.dtype.kind in "US" or y.dtype.kind in "US":
            if str(x) != str(y):
                print("DIFF", key, "|", str(x)[:150], "|", str(y)[:150])
            continue
        if x.shape != y.shape:
            print("SHAPE", key, x.shape, y.shape)
            continue
        scale = max(float(np.max(np.abs(x))), 1e-300) if x.size else 1.0
        gap = float(np.max(np.abs(x - y))) / scale if x.size else 0.0
        worst = max(worst, gap)
        if gap > 1e-12:
            print(f"GAP {gap:.2e} {key}")
    print(f"compared {len(a.files)} / {len(b.files)} entries, worst relative gap {worst:.2e}")


if __name__ == "__main__":
    if sys.argv[1] == "save":
        save(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])
