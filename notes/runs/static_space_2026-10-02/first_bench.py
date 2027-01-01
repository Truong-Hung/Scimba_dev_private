import sys, time
sys.path.insert(0, ".")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from tests.test_jax.linear_approximation.test_fem_block_linearization import _make_scheme, _dirichlet_laplacian
from tests.test_jax.linear_approximation.test_elliptic_fe_scheme_fast import _nl_elliptic, _helmholtz
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import EllipticFEscheme_fast
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

def bench(f, *a, rep=5):
    t0 = time.perf_counter(); jax.block_until_ready(f(*a)); first = time.perf_counter() - t0
    t = time.perf_counter()
    for _ in range(rep): jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t) / rep

for label, order, n, mk, od in [("Laplace Q1 64x64", 1, 64, _dirichlet_laplacian, 1),
                                ("Laplace Q2 32x32", 2, 32, _dirichlet_laplacian, 1),
                                ("NLElliptic Q2 32x32", 2, 32, _nl_elliptic, 1),
                                ("Helmholtz Q2 32x32", 2, 32, _helmholtz, 2)]:
    g = _make_scheme(order, n, mk(), out_dim=od)
    f = EllipticFEscheme_fast(g.pde, VariablesFE(basis=g.variables.trial_basis, nb_variables=od))
    d = 0.3 * jax.random.normal(jax.random.PRNGKey(0), g.variables.dofsl.shape); print(label, "plan:", f._block_plan)
    for what, fn in [("blocks+res", EllipticFEscheme.element_matrices_and_residual),
                     ("residual", EllipticFEscheme._assembly_scheme_pure)]:
        cg, tg = bench(jax.jit(fn), g, d)
        cf, tf = bench(jax.jit(fn), f, d)
        print(f"{label:22s} {what:10s} general {tg*1e3:7.2f} ms (1st call {cg:5.2f} s) | fast {tf*1e3:7.2f} ms (1st call {cf:5.2f} s) | x{tg/tf:4.1f}")
