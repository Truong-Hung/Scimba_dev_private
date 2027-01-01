"""Case A: octet truss (operator shared, only the strain/load changes). Setup only."""

import copy
import os
import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    periodic_unstructured_nodal_dof_map,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.periodic_homogenisation import (
    mandel_basis,
)
from scimba_jax.linear_approximation.meshes.gmsh_shapes import gmsh_hex_octet_truss
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.sparse import (
    galerkin_matrix_level,
    simplex_coarse_transfer,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
    lame_parameters,
)

import sys

from scimba_jax.utils import batched_bricks

for _a in list(sys.argv):
    if _a.startswith("--") and "=" in _a:
        _k, _v = _a[2:].split("=", 1)
        os.environ[_k] = _v
        sys.argv.remove(_a)

batched_bricks.ENABLED = os.environ.get("BRICKS", "1") == "1"
batched_bricks.BATCHED_BLOCKS_PATH = os.environ.get("BB_PATH", "classic")
print("bricks enabled:", batched_bricks.ENABLED, batched_bricks.BATCHED_BLOCKS_PATH)
MESH_SIZE = float(os.environ.get("OCTET_H", "0.15"))
mu, lam = lame_parameters(1.0, 0.3)


def cell_model(strain):
    form = LinearElasticityWeakForm(dim=3, mu=mu, lam=lam, macro_strain=strain)
    return AbstractPhysicalWeakModel.from_weak_form(form)


def cell_problem(scheme, strain):
    member = copy.copy(scheme)
    member.pde = cell_model(strain)
    return member


def build():
    t0 = time.perf_counter()
    gm = gmsh_hex_octet_truss(0.1, 1.0, MESH_SIZE, face_strut_radius=0.05)
    mesh = gm.unstructured_mesh(UnitSquareTensorized(dim=3, order=2))
    dof_map = periodic_unstructured_nodal_dof_map({a: (0.0, 1.0) for a in range(3)})
    space = lagrange_space(mesh, 1, 3, basis_type="field", dof_map=dof_map)
    basis6 = scimba.xp.asarray(mandel_basis(3))
    scheme = EllipticFEscheme(cell_model(basis6[0]), space)
    level = level_from_scheme(scheme)
    transfer = simplex_coarse_transfer(space, gm.simplices)
    coarse = galerkin_matrix_level(level, transfer)
    mg = MG(
        Hierarchy([coarse, level], [transfer]),
        ChebyshevSmoother(lower_fraction=0.1),
        nu_pre=3,
        nu_post=3,
        coarse_kernel="constants",
    )
    loads = np.stack(
        [np.asarray(cell_problem(scheme, s).assembly_scheme()).ravel() for s in basis6]
    )
    tol = 1e-8 * float(np.linalg.norm(loads, axis=1).max())
    print(
        f"octet h={MESH_SIZE}: {gm.n_cells} hex, fine dofs {level.n_dofs}, "
        f"coarse dofs {coarse.n_dofs}, setup {time.perf_counter() - t0:.1f}s"
    )
    return scheme, mg, basis6, tol


def strains_batch(basis6, B, seed=0):
    """B strains: random combinations of the six Mandel ones (the first six exact)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((B, 6))
    w[: min(B, 6)] = np.eye(6)[: min(B, 6)]
    return scimba.xp.einsum("bk,kij->bij", scimba.xp.asarray(w), basis6)


def solver(mg, tol):
    return LinearKrylov(tol=tol, cg_solver="lax", preconditioner=mg, max_iter_linear=1000)
