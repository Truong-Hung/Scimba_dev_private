"""DG projection cost: classical (local masses) and post-processed (local Newton).

Usage: python dg_projection_profile.py ORDER N   (from the repository root)
"""

import sys
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import test_dg_block_linearization as T  # noqa: E402
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG  # noqa: E402
from scimba_jax.physical_models.abstract_postprocessing_op import (  # noqa: E402
    AbstractPostProcessingOp,
)

ORDER, N = int(sys.argv[1]), int(sys.argv[2])


class Square(AbstractPostProcessingOp):
    def __init__(self):
        super().__init__(dim=2)

    def formula(self, u):
        return u * u


def f(x):
    # Batched: (n, 2) -> (n, 1).
    return (1.5 + jnp.sin(3.0 * x[..., 0]) * jnp.cos(2.0 * x[..., 1]))[..., None]


def bench(fn, *a, rep=3):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(fn(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


basis = T._scheme(2, ORDER, N, T._laplacian(2), taylor=True).variables.trial_basis
for label, op in (("classical", None), ("Op = u**2", Square())):
    v = VariablesDG(basis=basis, nb_variables=1, post_processing=op)
    proj = jax.jit(lambda vp: VariablesDG.projector(vp, f))
    first, t = bench(proj, v)
    print(f"Taylor Q{ORDER} {N}^2 {label:10s} | projection {t:8.1f} ms (1st {first:5.2f} s)", flush=True)
