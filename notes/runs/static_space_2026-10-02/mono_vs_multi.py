"""Same problem, EllipticFEscheme against EllipticFEschemeMultipleSpaces with one space.

Usage: python mono_vs_multi.py ORDER N   (from the repository root)
"""

import os
import sys
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_multi_space import (
    EllipticFEschemeMultipleSpaces,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

ORDER, N = int(sys.argv[1]), int(sys.argv[2])


class _OneSpace(AbstractWeakForm):
    """A single-space weak form, read through the multi-space tuple interface."""

    def __init__(self, inner):
        super().__init__(dim=inner.dim)
        self.inner = inner

    def bilinear_form(self, u, v):
        return self.inner.bilinear_form(u[0], v[0])

    def linear_form(self, v):
        return self.inner.linear_form(v[0])


def _identity(x):
    return x


def _one(x):
    return jnp.ones(1)


def _zero1(x):
    return jnp.zeros(1)


def _src2(x):
    return jnp.array([1.0, 0.0])


def _zero2(x):
    if os.environ.get("DIRICHLET_X"):
        return 1e-3 * x[0] * jnp.ones(2)
    return jnp.zeros(2)


def _kappa(x):
    return 20.0 * (1.0 + 0.2 * x[0])


WEAK_FORMS = {
    "Laplace": (lambda: LaplacianWeakForm(dim=2, f=_one), _zero1, 1),
    "Helmholtz": (
        lambda: HelmholtzWeakForm(dim=2, kappa=_kappa, kappa_im=2.0, f=_src2),
        _zero2,
        2,
    ),
}


def bench(f, *a, rep=30):
    jax.clear_caches()
    t0 = time.perf_counter()
    jax.block_until_ready(f(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


def variables(out_dim):
    mesh = Mesh(
        dim=2, n_cells=(N, N), ref_quad=UnitSquareTensorized(dim=2, order=ORDER + 2),
        mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    )
    basis = AnalyticBasis(
        nb_basis=(ORDER + 1) ** 2,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=lambda y, i, m: local_lagrange_basis(
            y, i, m, order=ORDER, out_dim=out_dim
        ),
        basis_type="scalar" if out_dim == 1 else "vec",
    )
    return VariablesFE(basis=basis, nb_variables=out_dim)


for name, (make, dirichlet, out_dim) in [(k, v) for k, v in WEAK_FORMS.items() if k in sys.argv[3:] or len(sys.argv) == 3]:
    mono = EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(make(), dirichlet=dirichlet),
        variables(out_dim),
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", make())
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    model.add_boundary_condition("boundary", Dirichlet(dirichlet))
    multi = EllipticFEschemeMultipleSpaces(model, [variables(out_dim)])
    d_mono = 0.3 * jax.random.normal(jax.random.PRNGKey(0), mono.variables.dofsl.shape)
    d_multi = d_mono.reshape(multi._initial_dofs().shape)

    r_mono = jax.jit(EllipticFEscheme._assembly_scheme_pure)(mono, d_mono)
    r_multi = jax.jit(EllipticFEschemeMultipleSpaces._assembly_scheme_pure)(
        multi, d_multi
    )
    gap = float(jnp.max(jnp.abs(r_mono.reshape(-1) - r_multi.reshape(-1))))
    line = [f"|res gap| {gap:.1e}"]
    for what, fm, fM in (
        (
            "residual",
            EllipticFEscheme._assembly_scheme_pure,
            EllipticFEschemeMultipleSpaces._assembly_scheme_pure,
        ),
        (
            "blocks+res",
            EllipticFEscheme.element_matrices_and_residual,
            EllipticFEschemeMultipleSpaces.element_matrices_and_residual,
        ),
    ):
        c1, t1 = bench(jax.jit(fm), mono, d_mono)
        c2, t2 = bench(jax.jit(fM), multi, d_multi)
        line.append(
            f"{what} {t1:6.2f} vs {t2:6.2f} ms (1st {c1:4.2f} vs {c2:4.2f} s)"
        )
    solves = []
    if os.environ.get("SKIP_SOLVE"):
        print(f"Q{ORDER} {N}^2 {name:9s} mono vs multi | " + " | ".join(line), flush=True)
        continue
    for s in (mono, multi):
        jax.clear_caches()
        t0 = time.perf_counter()
        dofs, rep = type(s).solve_pure(s, None, tol=1e-8)
        jax.block_until_ready(dofs)
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        dofs, rep = type(s).solve_pure(s, None, tol=1e-8)
        jax.block_until_ready(dofs)
        solves.append((first, time.perf_counter() - t0, int(rep.n_linear), dofs))
    (f1, s1, i1, u1), (f2, s2, i2, u2) = solves
    line.append(
        f"solve {s1 * 1e3:6.1f} vs {s2 * 1e3:6.1f} ms (1st {f1:4.2f} vs {f2:4.2f} s) "
        f"it {i1}/{i2} |du| {float(jnp.max(jnp.abs(u1.reshape(-1) - u2.reshape(-1)))):.0e}"
    )
    print(f"Q{ORDER} {N}^2 {name:9s} mono vs multi | " + " | ".join(line), flush=True)
