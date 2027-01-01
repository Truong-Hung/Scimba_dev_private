"""Reference 'custom_vmap on the whole solve': block PCG + MG in the (n, B) layout.

What a custom_vmap rule on the solve would run when only the right-hand side
is batched: one layout change at the start and end, everything in between
on (n, B) blocks; per-column CG scalars and convergence masks.
"""

import jax
import jax.numpy as jnp

from scimba_jax.utils.indexing import rows_add_in_bounds, rows_in_bounds


def trailing_matvec(blocks, conn, n_nodes, comp):
    c = blocks.shape[0]
    k = blocks.shape[1] * blocks.shape[2]
    flat = blocks.reshape(c, k, k)

    def A(X):  # (n, B)
        Bn = X.shape[1]
        g = rows_in_bounds(X.reshape(n_nodes, comp, Bn), conn).reshape(c, k, Bn)
        loc = jax.lax.dot_general(flat, g, (((2,), (1,)), ((0,), (0,))))
        out = jnp.zeros((n_nodes, comp, Bn), X.dtype)
        out = rows_add_in_bounds(out, conn.reshape(-1), loc.reshape(c * 8, comp, Bn))
        return out.reshape(-1, Bn)

    return A


def chebyshev(A, inv_diag, bounds, U, R0b, steps, final):
    """MG Chebyshev recursion (smoothers._recursion) on blocks."""
    lmin, lmax = bounds
    theta, delta = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
    sigma = theta / delta
    r = R0b - A(U)
    d = inv_diag[:, None] * r / theta
    rho = 1.0 / sigma

    def step(carry, _):
        u, r, d, rho = carry
        u = u + d
        r = r - A(d)
        rho_n = 1.0 / (2.0 * sigma - rho)
        d = rho * rho_n * d + (2.0 * rho_n / delta) * (inv_diag[:, None] * r)
        return (u, r, d, rho_n), None

    (u, r, d, _), _ = jax.lax.scan(step, (U, r, d, rho), None, length=steps)
    return (u + d, r) if final else (u, r)


def mg_cycle(mg, A):
    st = mg._states[1]
    inv = st.data
    bounds = st.extra
    H = mg.hierarchy
    nu1, nu2 = mg.nu_pre, mg.nu_post
    restrict = jax.vmap(lambda r: H.restrict_dual_flat(0, r), 1, 1)
    prolong = jax.vmap(lambda e: H.prolong_flat(0, e), 1, 1)
    coarse = jax.vmap(mg._coarse_solve, 1, 1)

    def M(R):
        U = jnp.zeros_like(R)
        U = chebyshev(A, inv, bounds, U, R, nu1 - 1, True)[0]
        res = R - A(U)
        E = coarse(restrict(res))
        U = U + prolong(E)
        return chebyshev(A, inv, bounds, U, R, nu2 - 1, True)[0]

    return M


def block_pcg(A, M, Bm, tol, max_iter):
    """CG on (n, B), per-column scalars, a column frozen once converged."""

    def norms(R):
        return jnp.sqrt(jnp.sum(R * R, axis=0))

    def cond(s):
        _, R, _, _, i, _ = s
        return jnp.any(norms(R) > tol) & (i < max_iter)

    def body(s):
        X, R, P, rz_old, i, its = s
        active = norms(R) > tol
        Z = M(R)
        rz = jnp.sum(R * Z, axis=0)
        beta = jnp.where(i == 0, 0.0, rz / jnp.where(rz_old == 0, 1.0, rz_old))
        P = Z + beta * P
        AP = A(P)
        pap = jnp.sum(P * AP, axis=0)
        alpha = jnp.where(active, rz / jnp.where(pap == 0, 1.0, pap), 0.0)
        return (X + alpha * P, R - alpha * AP, P, rz, i + 1, its + active)

    X0 = jnp.zeros_like(Bm)
    init = (X0, Bm, jnp.zeros_like(Bm), jnp.ones(Bm.shape[1]), 0,
            jnp.zeros(Bm.shape[1], int))
    X, R, _, _, _, its = jax.lax.while_loop(cond, body, init)
    return X, its, norms(R)
