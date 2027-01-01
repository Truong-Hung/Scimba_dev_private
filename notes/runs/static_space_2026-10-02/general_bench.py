import sys, time; sys.path.insert(0, ".")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from tests.test_jax.linear_approximation.test_elliptic_fe_scheme_fast import MESHES, MODELS
from tests.test_jax.linear_approximation.test_fem_block_linearization import _make_scheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import EllipticFEscheme_fast
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
def bench(f, *a, rep=5):
    t0 = time.perf_counter(); jax.block_until_ready(f(*a)); first = time.perf_counter() - t0
    t = time.perf_counter()
    for _ in range(rep): jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t) / rep * 1e3
def uniform_pair(order, n, model, od):
    g = _make_scheme(order, n, model, out_dim=od) if od <= 2 else None
    return g, EllipticFEscheme_fast(g.pde, VariablesFE(basis=g.variables.trial_basis, nb_variables=od))
N = 32
for mesh_kind in ["uniform", "stretched", "unstructured"]:
    for name, (mk, od) in MODELS.items():
        if mesh_kind == "uniform" and od > 2:
            continue
        pair = uniform_pair if mesh_kind == "uniform" else MESHES[mesh_kind]
        t_build = time.perf_counter()
        g, f = pair(2, N, mk(), od)
        t_build = time.perf_counter() - t_build
        d = 0.3 * jax.random.normal(jax.random.PRNGKey(0), g.variables.dofsl.shape)
        out = []
        for what, fn in [("blocks+res", EllipticFEscheme.element_matrices_and_residual), ("residual", EllipticFEscheme._assembly_scheme_pure)]:
            cg, tg = bench(jax.jit(fn), g, d)
            cf, tf = bench(jax.jit(fn), f, d)
            out.append(f"{what} {tg:6.2f} -> {tf:5.2f} ms (x{tg/tf:4.1f}, 1st call {cg:.2f} -> {cf:.2f} s)")
        print(f"{mesh_kind:12s} {name:26s} plan={'yes' if f._block_plan else 'NO '} build {t_build:4.1f}s | " + " | ".join(out))
