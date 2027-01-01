"""Jet probes through the real scimba weak forms: same N as an affine (general-path-like) probe? how fast?"""
import sys, time; sys.path.insert(0, __import__('os').path.dirname(__file__))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jetprobe import jet_probe
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamScalarFunction, ParamFieldFunction, ParamVecFunction)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import LaplacianWeakForm
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import EllipticWeakForm
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import NLEllipticWeakForm
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import HelmholtzWeakForm, PerfectlyMatchedLayer
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import StokesWeakForm
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import NavierStokesWeakForm

def make_fn(kind, d, c0, c1, naive, x):
    dims = {"x": d, "mu": 0}
    if naive:
        fn = lambda pytree, y: c0 + c1 @ (y - x)
    else:
        fn = lambda pytree, y: jet_probe(y, c0, c1)
    if kind == "scalar":
        return ParamScalarFunction(dims=dims, fn=fn, f_type="x")
    if kind == "field":
        return ParamFieldFunction(dims=dims, fn=fn, f_type="x")
    return ParamVecFunction(size=c0.shape[0], dim=dims, fn=fn, f_type="x")

def zero_jet(kind, d, size):
    return (jnp.zeros(size), jnp.zeros((size, d)))

def extractor(form, spaces, d, naive):
    """spaces: list of (kind, size). Returns N(x, trial jets) -> test-jet coefficients."""
    def N(x, jets):
        def I(test):
            us = [make_fn(k, d, c0, c1, naive, x) for (k, _), (c0, c1) in zip(spaces, jets)]
            vs = [make_fn(k, d, c0, c1, naive, x) for (k, _), (c0, c1) in zip(spaces, test)]
            u = us[0] if len(us) == 1 else tuple(us)
            v = vs[0] if len(vs) == 1 else tuple(vs)
            b = form._eval_bilinear_form(u, v, pde_accessor=lambda sp: sp)
            return jnp.sum(b(form, x))
        return jax.grad(I)([zero_jet(k, d, s) for k, s in spaces])
    return N

def bench(f, *a, rep=20):
    jax.block_until_ready(f(*a)); t = time.perf_counter()
    for _ in range(rep): jax.block_until_ready(f(*a))
    return (time.perf_counter() - t) / rep * 1e3

def pointwise(N):
    return jax.jit(jax.vmap(lambda x, j: (N(x, j), jax.jacfwd(N, argnums=1)(x, j))))

pml = PerfectlyMatchedLayer(box=(0., 1., 0., 1.), thickness=0.2, k0=10.0)
cases = [
    ("Laplace 2D", LaplacianWeakForm(dim=2), [("scalar", 1)], 2),
    ("Elliptic A(x),b,c 2D", EllipticWeakForm(dim=2, A=lambda x: (1 + x[0]**2) * jnp.eye(2),
        b=lambda x: jnp.array([1.0, 0.5]), c=lambda x: 2.0 + x[1]), [("scalar", 1)], 2),
    ("NLElliptic 2D", NLEllipticWeakForm(dim=2, A=lambda x, u: (1 + u[0]**2) * jnp.eye(2),
        b=lambda x, u: jnp.array([1.0, u[0]]), c=lambda x, u: 1 + u[0]**2), [("scalar", 1)], 2),
    ("Helmholtz k(x) 2D", HelmholtzWeakForm(dim=2, kappa=lambda x: 100.0 * (1 + 0.2 * x[0]), kappa_im=lambda x: 2.0),
        [("vec", 2)], 2),
    ("Helmholtz PML 2D", HelmholtzWeakForm(dim=2, kappa=lambda x: 100.0 * (1 + 0.2 * x[0]), pml=pml), [("vec", 2)], 2),
    ("Stokes 2D", StokesWeakForm(dim=2, viscosity=0.01), [("field", 2), ("scalar", 1)], 2),
    ("Navier-Stokes 2D", NavierStokesWeakForm(dim=2, viscosity=0.01), [("field", 2), ("scalar", 1)], 2),
    ("Navier-Stokes 3D", NavierStokesWeakForm(dim=3, viscosity=0.01), [("field", 3), ("scalar", 1)], 3),
]
nq = 100_000
key = jax.random.PRNGKey(1)
for name, form, spaces, d in cases:
    ks = jax.random.split(key, 2 * len(spaces) + 1)
    X = jax.random.uniform(ks[0], (nq, d))
    jets = [(jax.random.normal(ks[1 + 2 * i], (nq, s)), 0.3 * jax.random.normal(ks[2 + 2 * i], (nq, s, d)))
            for i, (_, s) in enumerate(spaces)]
    try:
        fp, fn = pointwise(extractor(form, spaces, d, False)), pointwise(extractor(form, spaces, d, True))
        rp, rn = fp(X, jets), fn(X, jets)
        diff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(rp), jax.tree.leaves(rn)))
        scale = max(float(jnp.max(jnp.abs(b))) for b in jax.tree.leaves(rn))
        D = jax.tree.leaves(rp[1]); nnz = sum(int(jnp.any(l != 0, axis=0).sum()) for l in D); tot = sum(l[0].size for l in D)
        print(f"{name:22s} jet probe {bench(fp, X, jets):6.1f} ms | naive {bench(fn, X, jets):6.1f} ms | "
              f"rel diff {diff/scale:.1e} | D entries non-zero {nnz}/{tot}")
    except Exception as e:
        print(f"{name:22s} FAILED: {type(e).__name__}: {str(e)[:200]}")
