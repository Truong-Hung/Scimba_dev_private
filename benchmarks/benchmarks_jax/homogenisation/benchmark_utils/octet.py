"""The octet-truss cell: mesh, periodic solve, Mandel stiffness.

Reference (EasyFEA ``Homog5``, TETRA4, 11112 elements, ``E = 1``, ``nu = 0.3``):
``C11 = 0.0798``, ``C12 = 0.0339``, ``C44 = 0.0669`` (Mandel, shear entries
twice the engineering modulus).

The six cell problems go through the user API, as in the example
``solve_3d_homogenisation_octet_truss.py``: ``EllipticFEscheme.solve_pure_batch``
over the strains, a ``LinearKrylov`` CG. The preconditioner is a parameter:
``"mg"`` (a two-level multigrid whose coarse level is P1 on the tetrahedra the
hexahedra were split from) or ``"cg"`` (Jacobi). Recorded: the
iterations per strain, the set-up and solve times, the compiled programs
(``jax_log_compiles``) and the peak memory (``ru_maxrss``).
"""

from __future__ import annotations

import copy
import logging
import resource
import time

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    periodic_unstructured_nodal_dof_map,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.gmsh_shapes import gmsh_hex_octet_truss
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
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
    isotropic_mandel_stiffness,
    lame_parameters,
    mandel_basis,
)

EASYFEA = {"c11": 0.0798, "c12": 0.0339, "c44": 0.0669}
# microgen's octet-truss example (examples/Lattices/octetTruss/test_octet.dat):
# radius 0.1 on the octahedron edges, 0.05 on the face diagonals.
STRUT_RADIUS = 0.1
FACE_STRUT_RADIUS = 0.05


class _Count(logging.Handler):
    """The names of the programs JAX compiles."""

    def __init__(self):
        super().__init__()
        self.names = []

    def emit(self, record):
        message = record.getMessage()
        if "Compiling" in message:
            self.names.append(message.split()[1])


_COUNTER = _Count()
jax.config.update("jax_log_compiles", True)
logging.getLogger("jax").addHandler(_COUNTER)


def _peak_mb() -> float:
    """Peak resident memory of the process (macOS reports bytes)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)


YOUNG, POISSON = 1.0, 0.3
MU, LAM = lame_parameters(YOUNG, POISSON)


def _cell_problem(scheme, strain):
    """The shared scheme with the model of one strain (a leaf of the model)."""
    member = copy.copy(scheme)
    form = LinearElasticityWeakForm(dim=3, mu=MU, lam=LAM, macro_strain=strain)
    member.pde = AbstractPhysicalWeakModel.from_weak_form(form)
    return member


def _solver(tol, preconditioner):
    return LinearKrylov(
        tol=tol, cg_solver="lax", preconditioner=preconditioner, max_iter_linear=20000
    )


def study(
    strut_radius: float, face_strut_radius: float, mesh_size: float, solver: str = "mg"
) -> dict:
    """One mesh, one solver: ``C11, C12, C44``, their gap to EasyFEA, and the cost."""
    gmsh_mesh = gmsh_hex_octet_truss(
        strut_radius, 1.0, mesh_size, face_strut_radius=face_strut_radius
    )
    mesh = gmsh_mesh.unstructured_mesh(UnitSquareTensorized(dim=3, order=2))
    dof_map = periodic_unstructured_nodal_dof_map({a: (0.0, 1.0) for a in range(3)})
    compiled = len(_COUNTER.names)
    start = time.perf_counter()
    strains = scimba.xp.asarray(mandel_basis(3))
    space = lagrange_space(mesh, 1, 3, basis_type="field", dof_map=dof_map)
    scheme = EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(
            LinearElasticityWeakForm(dim=3, mu=MU, lam=LAM, macro_strain=strains[0])
        ),
        space,
    )
    loads = np.stack(
        [
            np.asarray(_cell_problem(scheme, e).assembly_scheme()).ravel()
            for e in strains
        ]
    )
    tol = 1e-8 * float(np.linalg.norm(loads, axis=1).max())
    setup = time.perf_counter()
    n_coarse = 0
    if solver == "mg":
        level = level_from_scheme(scheme)
        transfer = simplex_coarse_transfer(space, gmsh_mesh.simplices)
        coarse = galerkin_matrix_level(level, transfer)
        preconditioner = MG(
            Hierarchy([coarse, level], [transfer]),
            ChebyshevSmoother(lower_fraction=0.1),
            nu_pre=3,
            nu_post=3,
            coarse_kernel="constants",
        )
        n_coarse = coarse.n_dofs

        @scimba.jit
        def solve_cells(scheme, multigrid, strains):
            return EllipticFEscheme.solve_pure_batch(
                _cell_problem, scheme, strains, solver=_solver(tol, multigrid)
            )

        run = lambda: solve_cells(scheme, preconditioner, strains)  # noqa: E731
    else:
        preconditioner = coloured_jacobi(scheme)  # not a pytree: closed over

        @scimba.jit
        def solve_cells(scheme, strains):
            return EllipticFEscheme.solve_pure_batch(
                _cell_problem, scheme, strains, solver=_solver(tol, preconditioner)
            )

        run = lambda: solve_cells(scheme, strains)  # noqa: E731
    scimba.block_until_ready(preconditioner)
    setup_time = time.perf_counter() - setup
    solve_start = time.perf_counter()
    dofs, report = scimba.block_until_ready(run())
    solve_time = time.perf_counter() - solve_start
    solutions = np.asarray(dofs).reshape(len(strains), -1)
    solid = float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())
    stiffness = isotropic_mandel_stiffness(3, YOUNG, POISSON) * solid
    stiffness = stiffness + loads @ solutions.T  # |Y| = 1
    stiffness = 0.5 * (stiffness + stiffness.T)
    elapsed = time.perf_counter() - start
    c11 = float(np.mean(np.diag(stiffness)[:3]))
    c12 = float(np.mean(stiffness[[0, 0, 1], [1, 2, 2]]))
    c44 = float(np.mean(np.diag(stiffness)[3:]))
    return dict(
        c11=c11,
        c12=c12,
        c44=c44,
        rel_c11=abs(c11 - EASYFEA["c11"]) / EASYFEA["c11"],
        n_cells=int(gmsh_mesh.n_cells),
        n_dofs=int(solutions.shape[1]),
        n_coarse=int(n_coarse),
        n_linear=int(np.max(np.asarray(report.n_linear))),
        setup_time=float(setup_time),
        solve_time=float(solve_time),
        total_time=elapsed,
        n_compiles=len(_COUNTER.names) - compiled,
        peak_mb=_peak_mb(),
    )
