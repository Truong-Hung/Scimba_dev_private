"""Several right-hand sides on ONE operator: does vmap turn the block apply into a GEMM?

1. The block apply alone: one vector against a batch of B vectors, same blocks.
2. A batched linear solve (`solve_pure_batch`), B Gaussian sources, general vs fast.

Usage: python bench_multisource.py ORDER N
"""

import copy
import sys
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import (
    EllipticFEscheme_fast,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else 2
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64


def _identity(x):
    return x


def _zero(x):
    return jnp.zeros(1)


def _basis_fn(y, i, m):
    return local_lagrange_basis(y, i, m, order=ORDER, out_dim=1)


class Gaussian(ScimbaPytree):
    """A Gaussian source; its centre is a leaf, so a batch of centres vmaps."""

    def __init__(self, centre):
        self.centre = jnp.asarray(centre)

    def __call__(self, x):
        return jnp.exp(-jnp.sum((x - self.centre) ** 2) / 0.01) * jnp.ones(1)


def model(centre):
    return AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=Gaussian(centre)), dirichlet=_zero
    )


mesh = Mesh(
    dim=2,
    n_cells=(N, N),
    ref_quad=UnitSquareTensorized(dim=2, order=ORDER + 2),
    mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
)
basis = AnalyticBasis(
    nb_basis=(ORDER + 1) ** 2,
    out_dim=1,
    mesh=mesh,
    local_basis=_basis_fn,
    basis_type="scalar",
)


def bench(f, *a, rep=5):
    t0 = time.perf_counter()
    jax.block_until_ready(f(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t0) / rep


solver = LinearKrylov(tol=1e-8, max_iter_linear=2000)
for label, cls in (("general", EllipticFEscheme), ("fast", EllipticFEscheme_fast)):
    template = cls(model(jnp.array([0.5, 0.5])), VariablesFE(basis=basis, nb_variables=1))
    if isinstance(template, EllipticFEscheme_fast):
        template.prepare()
    zeros = template.variables.dofsl
    blocks, _ = jax.jit(EllipticFEscheme.element_matrices_and_residual)(template, zeros)

    # 1. block apply, one vector vs a batch
    apply_one = jax.jit(lambda s, b, v: EllipticFEscheme._block_apply(s, b, v))
    apply_many = jax.jit(
        jax.vmap(
            lambda s, b, v: EllipticFEscheme._block_apply(s, b, v),
            in_axes=(None, None, 0),
        )
    )
    line = []
    for B in (1, 4, 16):
        V = jax.random.normal(jax.random.PRNGKey(B), (B,) + zeros.shape)
        if B == 1:
            _, t = bench(apply_one, template, blocks, V[0], rep=50)
        else:
            _, t = bench(apply_many, template, blocks, V, rep=50)
        line.append(f"B={B:2d} {t / B * 1e6:7.1f} us/vec")
    print(f"[{label}] Q{ORDER} {N}^2 block apply: " + " | ".join(line), flush=True)

    # 2. batched solve, B sources on the same operator
    def build(shared, centre, _template=template):
        scheme = copy.copy(_template)
        scheme.pde = model(centre)
        return scheme

    line = []
    for B in (1, 4, 16):
        centres = 0.2 + 0.6 * jax.random.uniform(jax.random.PRNGKey(10 + B), (B, 2))
        run = jax.jit(
            lambda c, _cls=cls, _build=build: _cls.solve_pure_batch(
                _build, None, c, solver=solver
            )
        )
        first, t = bench(run, centres, rep=3)
        dofs, report = run(centres)
        line.append(
            f"B={B:2d} {t / B * 1e3:6.1f} ms/src (1st {first:5.2f} s, "
            f"it max {int(jnp.max(report.n_linear))})"
        )
    print(f"[{label}] Q{ORDER} {N}^2 batched CG solve: " + " | ".join(line), flush=True)
