import sys, time; sys.path.insert(0, ".")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from tests.test_jax.linear_approximation.test_elliptic_fe_scheme_fast import MESHES, MODELS
def timed(s, **kw):
    t0 = time.perf_counter(); d, r = type(s).solve_pure(s, None, **kw); jax.block_until_ready(d); first = time.perf_counter() - t0
    t0 = time.perf_counter(); d, r = type(s).solve_pure(s, None, **kw); jax.block_until_ready(d); steady = time.perf_counter() - t0
    return d, r, first, steady
for mesh_kind, name, n, kw in [("unstructured", "Laplace", 32, dict(tol=1e-9)),
                               ("unstructured", "NLElliptic", 32, dict(tol=1e-9, cg_solver="gmres")),
                               ("unstructured", "Navier-Stokes single space", 16, dict(tol=1e-9, cg_solver="gmres"))]:
    mk, od = MODELS[name]
    g, f = MESHES[mesh_kind](2, n, mk(), od)
    try:
        dg, rg, fg, sg = timed(g, **kw)
        df, rf, ff, sf = timed(f, **kw)
        print(f"{mesh_kind} {name} Q2 {n}x{n}: general {sg:.3f} s (1st {fg:.1f} s) | fast {sf:.3f} s (1st {ff:.1f} s) | x{sg/sf:.2f} | "
              f"Newton {int(rg.n_iter)}/{int(rf.n_iter)}, Krylov {int(rg.n_linear)}/{int(rf.n_linear)}, res {float(rg.residual):.1e}/{float(rf.residual):.1e}, "
              f"|u_g - u_f| {float(jnp.max(jnp.abs(dg - df))):.1e}")
    except Exception as e:
        print(name, "FAILED", type(e).__name__, str(e)[:300])
