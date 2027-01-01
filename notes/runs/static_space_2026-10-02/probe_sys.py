"""Smoke test: pointwise flux extracted from a weak form by jet probes vs hand-written, on systems."""
import time, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
NU, MU, LAM = 0.01, 1.0, 2.0

# ---------- weak forms as a user writes them: functions of x, gradients by autodiff ----------
def ns_form(u, p, v, q, x):
    gu, gv = jax.jacfwd(u)(x), jax.jacfwd(v)(x)
    return (NU * jnp.sum(gu * gv) + (gu @ u(x)) @ v(x)
            - p(x) * jnp.trace(gv) + q(x) * jnp.trace(gu))

def nh_form(u, v, x):
    d = x.shape[0]
    F = jnp.eye(d) + jax.jacfwd(u)(x)
    Finv_t = jnp.linalg.inv(F).T
    P = MU * (F - Finv_t) + LAM * jnp.log(jnp.linalg.det(F)) * Finv_t
    return jnp.sum(P * jax.jacfwd(v)(x))

# ---------- extracted N: affine probes, derivative w.r.t. the test jets ----------
def aff(c0, c1, x):
    return lambda y: c0 + c1 @ (y - x)

def ns_probe(x, jet):
    u0, G, p0, g = jet
    d = x.shape[0]
    I = lambda v0, H, q0, h: ns_form(aff(u0, G, x), aff(p0, g, x), aff(v0, H, x), aff(q0, h, x), x)
    return jax.grad(I, argnums=(0, 1, 2, 3))(jnp.zeros(d), jnp.zeros((d, d)), 0.0, jnp.zeros(d))

def nh_probe(x, jet):
    u0, G = jet
    d = x.shape[0]
    I = lambda v0, H: nh_form(aff(u0, G, x), aff(v0, H, x), x)
    return jax.grad(I, argnums=(0, 1))(jnp.zeros(d), jnp.zeros((d, d)))

# ---------- hand-written N ----------
def ns_hand(x, jet):
    u0, G, p0, g = jet
    d = x.shape[0]
    return G @ u0, NU * G - p0 * jnp.eye(d), jnp.trace(G), jnp.zeros(d)

def nh_hand(x, jet):
    u0, G = jet
    d = x.shape[0]
    F = jnp.eye(d) + G
    Finv_t = jnp.linalg.inv(F).T
    return jnp.zeros(d), MU * (F - Finv_t) + LAM * jnp.log(jnp.linalg.det(F)) * Finv_t

def pointwise(N):  # residual coefficients and D_q = dN/djet at every point
    def at(x, jet):
        return N(x, jet), jax.jacfwd(N, argnums=1)(x, jet)
    return jax.jit(jax.vmap(at))

def flat_dim(tree):
    return sum(l.size for l in jax.tree.leaves(tree))

def bench(f, *args, rep=10):
    jax.block_until_ready(f(*args))
    t = time.perf_counter()
    for _ in range(rep): jax.block_until_ready(f(*args))
    return (time.perf_counter() - t) / rep * 1e3

def case(name, d, probe, hand, make_jet, n_dofs_cell, n_qref, n_cells):
    nq = n_cells * n_qref
    key = jax.random.PRNGKey(0)
    X = jax.random.normal(key, (nq, d))
    jet = make_jet(jax.random.split(key, 5)[1:], nq, d)
    res = {}
    for lab, N in [("probe", probe), ("hand", hand)]:
        f = pointwise(N)
        hlo = f.lower(X, jet).compile().as_text()
        res[lab] = (sum(1 for l in hlo.splitlines() if " = " in l), bench(f, X, jet), f(X, jet))
    diff = max(float(jnp.max(jnp.abs(a - b)))
               for a, b in zip(jax.tree.leaves(res["probe"][2]), jax.tree.leaves(res["hand"][2])))
    # element blocks: shared reference table B (n_qref, m, n_dofs), D_q dense (cells, n_qref, m, m)
    m = flat_dim(jax.tree.map(lambda a: a[0], jet))
    B = jax.random.normal(key, (n_qref, m, n_dofs_cell))
    D = jax.random.normal(key, (n_cells, n_qref, m, m))
    blocks = jax.jit(lambda B, D: jnp.einsum("qai,cqab,qbj->cij", B, D, B, optimize=True))
    t_blocks = bench(blocks, B, D)
    tp, th = res["probe"][1], res["hand"][1]
    print(f"{name:28s} jet={m:2d} dofs/cell={n_dofs_cell:3d} | HLO {res['probe'][0]:4d} vs {res['hand'][0]:4d} | "
          f"N+D probe {tp:7.1f} ms, hand {th:7.1f} ms (x{tp/th:.2f}) | blocks {t_blocks:7.1f} ms | "
          f"total overhead {(tp-th)/(th+t_blocks)*100:+5.1f} % | diff {diff:.1e}")

def ns_jet(k, nq, d):
    return (jax.random.normal(k[0], (nq, d)), 0.3 * jax.random.normal(k[1], (nq, d, d)),
            jax.random.normal(k[2], (nq,)), jax.random.normal(k[3], (nq, d)))

def nh_jet(k, nq, d):
    return (jax.random.normal(k[0], (nq, d)), 0.1 * jax.random.normal(k[1], (nq, d, d)))

case("Navier-Stokes 2D TH Q2/Q1", 2, ns_probe, ns_hand, ns_jet, 2 * 9 + 4, 9, 20_000)
case("Navier-Stokes 3D TH Q2/Q1", 3, ns_probe, ns_hand, ns_jet, 3 * 27 + 8, 27, 3_000)
case("Neo-Hookean 3D Q2", 3, nh_probe, nh_hand, nh_jet, 3 * 27, 27, 3_000)
