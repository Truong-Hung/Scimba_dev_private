"""Gradient through solve_pure_batch with the bricks: adjoint vs central differences."""

import jax
import numpy as np

import scimba
from octet_setup import EllipticFEscheme, batched_bricks, build, cell_problem, solver, strains_batch

scheme, mg, basis6, tol = build()
tol = tol * 1e-3  # tight, so that the differences measure the derivative
S = strains_batch(basis6, 3)
rng = np.random.default_rng(1)
# The operator is singular (rigid translations of the periodic cell): the
# cotangent must be orthogonal to the constants of each component, or the
# adjoint system has no solution. A linear loss with a mean-free weight.
_shape = scheme._initial_dofs().shape
W = rng.standard_normal((3,) + _shape)
W = W - W.mean(axis=1, keepdims=True)
W = scimba.xp.asarray(W.reshape(3, -1))
D = scimba.xp.asarray(rng.standard_normal(S.shape))


@scimba.jit
def loss(scheme, mg, strains):
    d, _ = EllipticFEscheme.solve_pure_batch(
        cell_problem, scheme, strains, solver=solver(mg, tol)
    )
    return scimba.xp.sum(W * d.reshape(3, -1))


g = jax.jit(jax.grad(loss, argnums=2))(scheme, mg, S)
eps = 1e-4
fd = (loss(scheme, mg, S + eps * D) - loss(scheme, mg, S - eps * D)) / (2 * eps)
ad = float(scimba.xp.sum(g * D))
import time

S16 = strains_batch(basis6, 16)
W16 = scimba.xp.concatenate([W] * 6)[:16]


@scimba.jit
def vg16(scheme, mg, strains):
    def lo(st):
        d, _ = EllipticFEscheme.solve_pure_batch(
            cell_problem, scheme, st, solver=solver(mg, tol * 1e3)
        )
        return scimba.xp.sum(W16 * d.reshape(16, -1))

    return jax.value_and_grad(lo)(strains)


scimba.block_until_ready(vg16(scheme, mg, S16))
ts = []
for _ in range(2):
    t = time.perf_counter()
    scimba.block_until_ready(vg16(scheme, mg, S16))
    ts.append(time.perf_counter() - t)
print(f"value_and_grad B=16 (forward + adjoint): {min(ts):.3f}s")
print(f"bricks {batched_bricks.ENABLED}: <grad, D> = {ad:.10e}, central FD = {float(fd):.10e}, rel {abs(ad - fd) / abs(fd):.1e}")
