"""Q_k on a square or a cube, uniform and stretched: assembly and a CG solve, general vs fast.

Usage: python bench_nd.py DIM ORDER N"""

import sys
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)


DIM = int(sys.argv[1])


def _identity(x):
    return x


def _stretch(x):
    return x + 0.4 * x**2


def _stretch_inv(y):
    return (-1.0 + jnp.sqrt(1.0 + 1.6 * y)) / 0.8


MAPPINGS = {
    "uniform": Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    "stretched": Mapping(mappings=[InvertibleFunction(_stretch, _stretch_inv)]),
}
BASES = {
    (k, o): (lambda y, i, m, _k=k, _o=o: local_lagrange_basis(y, i, m, order=_k, out_dim=_o))
    for k in (1, 2, 3, 4, 5)
    for o in (1, 2)
}


def _one(x):
    return jnp.ones(1)


def _zero1(x):
    return jnp.zeros(1)


def _src2(x):
    return jnp.array([1.0, 0.0])


def _zero2(x):
    return jnp.zeros(2)


def _kappa(x):
    return 20.0 * (1.0 + 0.2 * x[0])


def models():
    return {
        "Laplace": (
            AbstractPhysicalWeakModel.from_weak_form(
                LaplacianWeakForm(dim=DIM, f=_one), dirichlet=_zero1
            ),
            1,
        ),
        "Helmholtz": (
            AbstractPhysicalWeakModel.from_weak_form(
                HelmholtzWeakForm(dim=DIM, kappa=_kappa, kappa_im=2.0, f=_src2),
                dirichlet=_zero2,
            ),
            2,
        ),
    }


def bench(f, *a, rep=3):
    t0 = time.perf_counter()
    jax.block_until_ready(f(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t0) / rep


def pair(order, n, mesh_kind, model, out_dim):
    mesh = Mesh(
        dim=DIM,
        n_cells=(n,) * DIM,
        ref_quad=UnitSquareTensorized(dim=DIM, order=order + 2),
        mapping=MAPPINGS[mesh_kind],
    )
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=BASES[order, out_dim],
        basis_type="scalar" if out_dim == 1 else "vec",
    )
    return (
        EllipticFEscheme(
            model, VariablesFE(basis=basis, nb_variables=out_dim), assembly="general"
        ),
        EllipticFEscheme(model, VariablesFE(basis=basis, nb_variables=out_dim)),
    )


DIM = int(sys.argv[1])
ORDER = int(sys.argv[2])
N = int(sys.argv[3])
for mesh_kind in ("uniform", "stretched"):
    for name, (model, out_dim) in models().items():
        g, f = pair(ORDER, N, mesh_kind, model, out_dim)
        d = 0.3 * jax.random.normal(jax.random.PRNGKey(0), g.variables.dofsl.shape)
        line = []
        for what, fn in (
            ("blocks+res", EllipticFEscheme.element_matrices_and_residual),
            ("residual", EllipticFEscheme._assembly_scheme_pure),
        ):
            jax.clear_caches()
            cg, tg = bench(jax.jit(fn), g, d)
            jax.clear_caches()
            cf, tf = bench(jax.jit(fn), f, d)
            line.append(
                f"{what} {tg * 1e3:8.1f} -> {tf * 1e3:7.1f} ms (x{tg / tf:5.1f}; "
                f"1st {cg:5.2f} -> {cf:5.2f} s)"
            )
        print(
            f"{DIM}D Q{ORDER} {N}^{DIM} {mesh_kind:9s} {name:9s} dofs {d.size:6d} "
            f"plan={'yes' if getattr(f, '_fast_plan', None) or getattr(f, '_block_plan', None) else 'NO'} | " + " | ".join(line),
            flush=True,
        )
        if name == "Laplace":
            out = {}
            for lab, s in (("general", g), ("fast", f)):
                jax.clear_caches()
                t0 = time.perf_counter()
                dofs, rep = type(s).solve_pure(s, None, tol=1e-8)
                jax.block_until_ready(dofs)
                first = time.perf_counter() - t0
                t0 = time.perf_counter()
                dofs, rep = type(s).solve_pure(s, None, tol=1e-8)
                jax.block_until_ready(dofs)
                out[lab] = (first, time.perf_counter() - t0, int(rep.n_linear), dofs)
            (fg, sg, ig, dg), (ff, sf, i_f, df) = out["general"], out["fast"]
            print(
                f"    CG solve: 1st {fg:5.2f} -> {ff:5.2f} s (x{fg / ff:4.2f}) | "
                f"2nd {sg:6.3f} -> {sf:6.3f} s (x{sg / sf:4.2f}) | it {ig}/{i_f} | "
                f"|du| {float(jnp.max(jnp.abs(dg - df))):.1e}",
                flush=True,
            )
