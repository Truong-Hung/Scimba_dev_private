"""Matrix-free conjugate gradient with preconditioner."""

from functools import partial
from typing import Callable

import scimba

NDARRAY_TYPE = scimba.xp.ndarray


def _id(a: NDARRAY_TYPE) -> NDARRAY_TYPE:
    return a


# @scimba.jit(static_argnames=["g", "pginv"]) # only valid in recent versions of jax
@partial(scimba.jit, static_argnames=["g", "pginv"])
def conjugate_gradient(
    g: Callable,
    b: NDARRAY_TYPE,
    rtol: float = 1e-10,
    max_iter: int | None = None,
    pginv: Callable | None = None,
):
    """Matrix-free conjugate gradient with preconditioner for Gx=b.

    Implements algo 5.1 (page 10) in [Frangella and al. 2021].

    Args:
        g: The product matrix-vector function for G.
        b: The right member.
        rtol: the relative error to stop.
        max_iter: the max number of iterations.
        pginv: The product matrix-vector function for the preconditioner,
            which should approximate inverse of G.

    Returns:
        the approximate solution and the numer of iterations.

    [Frangella and al. 2021] RANDOMIZED NYSTROM PRECONDITIONING,
        Z. Frangella, J. A. Tropp, M. Udell
        https://arxiv.org/abs/2110.02820
    """
    n = b.shape[0]
    max_iter = n if max_iter is None else max_iter
    pginv = _id if pginv is None else pginv
    x = scimba.xp.zeros_like(b)
    r = b - g(x)
    nbrtol = scimba.xp.sqrt(scimba.xp.dot(b, b)) * rtol
    z = pginv(r)
    p = z
    rz = scimba.xp.dot(r, z)

    def cond_fn(state):
        _, r, _, _, _, i = state
        return (scimba.xp.sqrt(scimba.xp.dot(r, r)) > nbrtol) & (i <= max_iter)

    def body_fn(state):
        x, r, z, p, rz, i = state
        v = g(p)
        alpha = rz / scimba.xp.dot(p, v)
        x = x + alpha * p
        r = r - alpha * v
        z = pginv(r)
        nrz = scimba.xp.dot(r, z)
        beta = nrz / rz
        p = z + beta * p
        rz = nrz
        return (x, r, z, p, rz, i + 1)

    x, _, _, _, _, n_iter = scimba.lax.while_loop(cond_fn, body_fn, (x, r, z, p, rz, 0))
    return x, n_iter
