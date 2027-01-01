"""A/B timing of the mono/multi FE merge: same cases, old and new code.

Usage (from the repository root): python fe_merge_bench.py LABEL
"""

import sys
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import (  # noqa: E402
    test_fast_assembly_multi_space as M,
)
from tests.test_jax.linear_approximation import test_fem_block_linearization as B  # noqa: E402
from tests.test_jax.linear_approximation import test_fast_assembly as F  # noqa: E402
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_multi_space import (  # noqa: E402,E501
    EllipticFEschemeMultipleSpaces,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (  # noqa: E402
    EllipticSaddleScheme,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (  # noqa: E402
    StokesWeakForm,
)

LABEL = sys.argv[1]


def bench(f, *a, rep=20):
    jax.clear_caches()
    t0 = time.perf_counter()
    jax.block_until_ready(f(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


def solve(s):
    jax.clear_caches()
    t0 = time.perf_counter()
    dofs, rep = type(s).solve_pure(s, None, tol=1e-8)
    jax.block_until_ready(dofs)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    dofs, rep = type(s).solve_pure(s, None, tol=1e-8)
    jax.block_until_ready(dofs)
    return first, (time.perf_counter() - t0) * 1e3, int(rep.n_linear)


def mono_cases():
    yield "mono Laplace Q1 64^2", B._make_scheme(1, 64, B._dirichlet_laplacian())
    yield "mono Laplace Q2 48^2", B._make_scheme(2, 48, B._dirichlet_laplacian())
    yield "mono Robin+Neumann Q2 48^2", B._make_scheme(2, 48, B._MixedModel())
    yield "mono Helmholtz Q2 32^2", B._make_scheme(2, 32, F._helmholtz(), out_dim=2)


def multi_cases():
    mesh = M._mesh("uniform", 24)
    spaces = [M._space(mesh, 2, 2, "field"), M._space(mesh, 1, 1, "scalar")]
    form = StokesWeakForm(dim=2, f=M._source, viscosity=0.1)
    yield "multi Stokes TH 24^2", EllipticSaddleScheme(M._flow(form), spaces)
    mesh = M._mesh("stretched", 16)
    spaces = [M._space(mesh, 2, 1, "scalar"), M._space(mesh, 1, 1, "scalar")]
    yield (
        "multi coupled Q2+Q1 16^2",
        EllipticFEschemeMultipleSpaces(M._coupled_model(), spaces),
    )


for name, s in list(mono_cases()) + list(multi_cases()):
    cls = type(s)
    d = 0.3 * jax.random.normal(jax.random.PRNGKey(0), s._initial_dofs().shape)
    out = []
    for what, fn in (
        ("res", cls._assembly_scheme_pure),
        ("blocks+res", cls.element_matrices_and_residual),
    ):
        c, t = bench(jax.jit(fn), s, d)
        out.append(f"{what} {t:7.2f} ms ({c:4.2f} s)")
    if name.startswith("mono Laplace") or name.startswith("multi Stokes"):
        f1, t1, it = solve(s)
        out.append(f"solve {t1:7.1f} ms ({f1:4.2f} s) it {it}")
    print(f"{LABEL:4s} {name:28s} | " + " | ".join(out), flush=True)
