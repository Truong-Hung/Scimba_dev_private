"""A learned DG basis inside a trace (conditioned neural operator): general vs fast.

Usage: python bench_learned_dg.py N_CELLS   (from the repository root)
The construction of tests/test_jax/neural_operator/test_conditioned_galerkin.py
(1D, a basis enriched by a network, gradient through the solve), larger.
"""

import sys
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.neural_operator import test_conditioned_galerkin as T  # noqa: E402
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (  # noqa: E402
    EllipticDGscheme,
)

T.N_CELLS = int(sys.argv[1])
domain = T.Segment1D((0.0, 1.0), is_main_domain=True)
points = jnp.linspace(0.0, 1.0, 21)[:, None]


def bench(fn, *a, rep=5):
    fn = jax.jit(fn)
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(fn(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


out = {}
for assembly in ("general", "auto"):
    EllipticDGscheme.DEFAULT_ASSEMBLY = assembly
    jax.clear_caches()
    net = T.MLP(in_size=T.DIM + T.LATENT, out_size=1, hidden_sizes=[8], key=jax.random.key(7))
    operator = T.ConditionedDGOperator(
        T.make_space(T.ConditionedNet(net, T.LATENT)),
        T.make_flux(),
        T.mu_of,
        weak_model_fn=T.weak_model_of,
    )
    pde = T.AdvectionDiffusion(domain, [1.0, 0.4])

    def loss(op):
        return jnp.sum(op.evaluate_at(op.propagator(op.encoder(pde)), points) ** 2)

    out[assembly] = (bench(loss, operator), bench(jax.grad(loss), operator), float(loss(operator)))
(lg, gg, vg), (lf, gf, vf) = out["general"], out["auto"]
print(
    f"{T.N_CELLS} cells | loss {lg[1]:7.1f} -> {lf[1]:6.1f} ms (1st {lg[0]:.2f} -> {lf[0]:.2f} s) | "
    f"grad {gg[1]:7.1f} -> {gf[1]:6.1f} ms (1st {gg[0]:.2f} -> {gf[0]:.2f} s) | "
    f"|loss diff| {abs(vf - vg):.1e}",
    flush=True,
)
