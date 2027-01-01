"""Element blocks Bt D B for Taylor-Hood: dense B, B by field, B by field + zero blocks of D skipped."""
import time, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def bench(f, *a, rep=10):
    jax.block_until_ready(f(*a)); t = time.perf_counter()
    for _ in range(rep): jax.block_until_ready(f(*a))
    return (time.perf_counter() - t) / rep * 1e3

E = lambda B1, D, B2: jnp.einsum("qai,cqab,qbj->cij", B1, D, B2, optimize=True)

def run(name, d, nu_dofs, np_dofs, nqr, n_cells):
    k = jax.random.split(jax.random.PRNGKey(0), 8)
    mu, mp = d + d * d, 1 + d            # jet sizes: (u, grad u), (p, grad p)
    Bu = jax.random.normal(k[0], (nqr, mu, d * nu_dofs)); Bp = jax.random.normal(k[1], (nqr, mp, np_dofs))
    D = jax.random.normal(k[2], (n_cells, nqr, mu + mp, mu + mp))
    Bdense = jnp.zeros((nqr, mu + mp, d * nu_dofs + np_dofs)).at[:, :mu, :d * nu_dofs].set(Bu).at[:, mu:, d * nu_dofs:].set(Bp)
    dense = jax.jit(lambda B, D: E(B, D, B))
    Duu, Dup, Dpu, Dpp = D[..., :mu, :mu], D[..., :mu, mu:], D[..., mu:, :mu], D[..., mu:, mu:]
    four = jax.jit(lambda Bu, Bp, Duu, Dup, Dpu, Dpp: (E(Bu, Duu, Bu), E(Bu, Dup, Bp), E(Bp, Dpu, Bu), E(Bp, Dpp, Bp)))
    three = jax.jit(lambda Bu, Bp, Duu, Dup, Dpu: (E(Bu, Duu, Bu), E(Bu, Dup, Bp), E(Bp, Dpu, Bu)))
    # finer: inside each block, keep only the non-zero (test jet, trial jet) sub-blocks found for NS:
    # v:(u,grad u)  grad v:(grad u, p)  q:(grad u). Rows of grad q are all zero -> dropped.
    iu, ig = slice(0, d), slice(d, mu)
    fine = jax.jit(lambda Bu, Bp, Duu, Dup, Dpu: (
        E(Bu[:, iu], Duu[..., iu, :], Bu) + E(Bu[:, ig], Duu[..., ig, ig], Bu[:, ig]),
        E(Bu[:, ig], Dup[..., ig, :1], Bp[:, :1]),
        E(Bp[:, :1], Dpu[..., :1, ig], Bu[:, ig])))
    t = [bench(dense, Bdense, D), bench(four, Bu, Bp, Duu, Dup, Dpu, Dpp), bench(three, Bu, Bp, Duu, Dup, Dpu),
         bench(fine, Bu, Bp, Duu, Dup, Dpu)]
    print(f"{name:22s} dense B {t[0]:7.1f} | B by field {t[1]:7.1f} | skip p-p block {t[2]:7.1f} | skip all zero sub-blocks {t[3]:7.1f} ms")

run("NS 2D Q2/Q1 20k cells", 2, 9, 4, 9, 20_000)
run("NS 3D Q2/Q1 3k cells", 3, 27, 8, 27, 3_000)
