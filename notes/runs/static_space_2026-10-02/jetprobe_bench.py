import sys; sys.path.insert(0, __import__('os').path.dirname(__file__))
from probe_sys import *
from jetprobe import jet_probe
from jax._src.interpreters import partial_eval as pe

def P(c0, c1): return lambda y: jet_probe(y, c0, c1)

def ns_probe_jet(x, jet):
    u0, G, p0, g = jet
    d = x.shape[0]
    I = lambda v0, H, q0, h: ns_form(P(u0, G), P(p0, g), P(v0, H), P(q0, h), x)
    return jax.grad(I, argnums=(0, 1, 2, 3))(jnp.zeros(d), jnp.zeros((d, d)), 0.0, jnp.zeros(d))

def nh_probe_jet(x, jet):
    u0, G = jet
    d = x.shape[0]
    I = lambda v0, H: nh_form(P(u0, G), P(v0, H), x)
    return jax.grad(I, argnums=(0, 1))(jnp.zeros(d), jnp.zeros((d, d)))

def zero_blocks(N, x, jet, n):
    res = []
    for i in range(n):
        row = []
        for j in range(n):
            def Dij(x, jet, i=i, j=j):
                def Ni(jj):
                    jet2 = list(jet); jet2[j] = jj
                    return N(x, tuple(jet2))[i]
                return jax.jacfwd(Ni)(jet[j])
            cj = jax.make_jaxpr(Dij)(x, jet)
            _, used = pe.dce_jaxpr(cj.jaxpr, [True])
            row.append('0' if (not any(used) and float(jnp.max(jnp.abs(Dij(x, jet)))) == 0.0) else 'X')
        res.append("".join(row))
    return res

key = jax.random.PRNGKey(0)
for name, d, mk, probes, ncell, nqr in [
        ("NS 2D", 2, ns_jet, [("hand", ns_hand), ("naive probe", ns_probe), ("jet probe", ns_probe_jet)], 20_000, 9),
        ("NS 3D", 3, ns_jet, [("hand", ns_hand), ("naive probe", ns_probe), ("jet probe", ns_probe_jet)], 3_000, 27),
        ("Neo-Hookean 3D", 3, nh_jet, [("hand", nh_hand), ("naive probe", nh_probe), ("jet probe", nh_probe_jet)], 3_000, 27)]:
    nq = ncell * nqr
    X = jax.random.normal(key, (nq, d)); jet = mk(jax.random.split(key, 5)[1:], nq, d)
    ref = pointwise(probes[0][1])(X, jet)
    x0, j0 = X[0], jax.tree.map(lambda a: a[0], jet)
    for lab, N in probes:
        f = pointwise(N); t = bench(f, X, jet, rep=20)
        diff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(f(X, jet)), jax.tree.leaves(ref)))
        print(f"{name:15s} {lab:12s} {t:6.1f} ms  diff {diff:.1e}  zero blocks {zero_blocks(N, x0, j0, len(jet))}")

# second derivative must be refused loudly
def lap_form(u, v, x): return jnp.trace(jax.hessian(u)(x)) * v(x)
try:
    jax.grad(lambda v0: lap_form(P(1.0, jnp.ones(2)), P(v0, jnp.zeros(2)), jnp.zeros(2)))(0.0)
    print("hessian: NOT refused")
except NotImplementedError as e:
    print("hessian refused:", e)
