"""Full FEM Laplacian runs, 2D and 3D: build, cold solve, warm solve.

Usage: fem_full_run.py DIM ORDER N   (backend from SCIMBA_BACKEND)
"""

import sys
import time

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

dim, order, n = (int(a) for a in sys.argv[1:4])
xp = scimba.xp


def source(x):
    return dim * xp.pi**2 * xp.prod(xp.sin(xp.pi * x[:dim]))


def make():
    mesh = Mesh(
        dim=dim,
        n_cells=(n,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=order + 2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda c, i, m: local_lagrange_basis(c, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=dim, f=source), dirichlet=lambda x: xp.zeros(1)
    )
    return EllipticFEscheme(model, VariablesFE(basis=basis, nb_variables=1))


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    scimba.block_until_ready(out.variables.dofsl)
    return out, time.perf_counter() - t0


t0 = time.perf_counter()
scheme = make()
build = time.perf_counter() - t0
ndof = int(xp.size(scheme.variables.dofsl))
for tag, kw in (
    ("matrix-free", dict(matrix_free=True, max_iter=1, tol=1e-10)),
    ("assembled", dict(max_iter=1)),
):
    s = make()
    s, cold = timed(lambda: EllipticFEscheme.solve(s, **kw))
    warm = []
    for _ in range(3):
        s.variables.dofsl = xp.zeros_like(s.variables.dofsl)
        s, t = timed(lambda: EllipticFEscheme.solve(s, **kw))
        warm.append(t)
    print(
        f"{scimba.get_backend():5s} {dim}D Q{order} n={n} ndof={ndof:7d} {tag:11s} "
        f"build {build:5.2f} s  cold {cold:6.2f} s  warm {1e3 * sorted(warm)[1]:8.1f} ms  "
        f"max|u| {float(xp.max(xp.abs(s.variables.dofsl))):.12f}",
        flush=True,
    )
