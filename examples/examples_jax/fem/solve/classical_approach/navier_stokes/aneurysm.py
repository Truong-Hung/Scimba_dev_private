"""The idealised fusiform aneurysm, shared by its FEM reference and the PINNs.

Geometry (:class:`FusiformAneurysm3D`), the O-grid hexahedral mesh of the tube
and its nested refinements, the Taylor-Hood ``Q2 / Q1`` spaces, the inflow,
the velocity multigrid of the block preconditioner, and the reading back of a
saved reference. Not a script.

Units: the parent vessel has radius ``r0 = 1`` and the mean inflow velocity
is 1, so ``Re = U_mean D / nu = 2 / nu``.
"""

from __future__ import annotations

import ctypes
import os
import resource
import sys

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_3d import FusiformAneurysm3D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    ChebyshevInverse,
    LSCInverse,
    MultigridInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import cell_closure_patches
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.mapping.hex_macro_mesh import macro_mesh_ogrid_tube
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic

xp = scimba.xp
U, P = 0, 1  # the two spaces
U_MEAN = 1.0
DIM = 3


class Poiseuille(ScimbaPytree):
    """The parabolic inflow ``2 u_mean (1 - r^2 / R^2) e_z`` (``u_mean`` a leaf).

    Args:
        u_mean: Mean velocity through the inlet.
        radius: Inlet radius.
        center: Inlet centre ``(x, y)``.
    """

    u_mean = dynamic()

    def __init__(self, u_mean, radius, center=(0.0, 0.0)):
        self.u_mean = u_mean
        self.radius = float(radius)
        self.cx, self.cy = float(center[0]), float(center[1])

    def __call__(self, x):
        r2 = (x[0] - self.cx) ** 2 + (x[1] - self.cy) ** 2
        # Clipped: a node of a refined level may sit a hair outside the circle.
        axial = 2.0 * self.u_mean * xp.maximum(1.0 - r2 / self.radius**2, 0.0)
        return xp.stack([0.0 * axial, 0.0 * axial, axial])


def zero_velocity(x):
    return xp.zeros(DIM)


class Vessel:
    """The aneurysm, its nested meshes and the Taylor-Hood spaces of the finest.

    Args:
        stretch: Stretch ``lambda`` of the bulge along ``z``.
        offset: Lateral offset of the bulge (0: axisymmetric).
        n_segments: Macro-cell segments along the tube (coarsest level).
        n_levels: Number of nested levels, the last one is solved on.
        geometry_order: Degree of the macro-cells' geometry. Refined levels
            split a macro-cell on its own map, so this degree is the
            accuracy of the wall at every level: the volume error is 1.2e-2
            at degree 2 (the quadratic quarter circles of the O-grid), 6.5e-4
            at degree 4.
        quad_order: Gauss points per direction.
    """

    def __init__(
        self,
        stretch=1.0,
        offset=0.0,
        n_segments=12,
        n_levels=2,
        geometry_order=4,
        quad_order=4,
    ):
        self.geometry = FusiformAneurysm3D(stretch=stretch, offset=offset)
        self.options = dict(
            stretch=float(stretch),
            offset=float(offset),
            n_segments=int(n_segments),
            n_levels=int(n_levels),
            geometry_order=int(geometry_order),
            quad_order=int(quad_order),
        )
        g = self.geometry
        macro = macro_mesh_ogrid_tube(
            g.radius,
            g.length,
            n_segments,
            center=g.center if offset else None,
            order=geometry_order,
        )
        self.levels = mesh_hierarchy(macro, n_levels=n_levels)
        self.quadrature = UnitSquareTensorized(dim=DIM, order=quad_order)
        self._meshes = {}
        self.mesh = self.mesh_of(self.levels.finest)
        self.velocity, self.pressure = self.spaces_of(self.levels.finest)
        centre = np.asarray(g.center(np.array([0.0])))[0]
        self.inflow = Poiseuille(U_MEAN, float(g.radius(0.0)), centre)

    def mesh_of(self, level):
        if id(level) not in self._meshes:
            length = self.geometry.length
            tol = 1e-6 * length
            m = UnstructuredMesh.from_macro_mesh(level, self.quadrature)
            m.label_boundary("inlet", lambda p: p[:, 2] < tol)
            m.label_boundary("outlet", lambda p: p[:, 2] > length - tol)
            m.label_boundary(
                "wall", lambda p: (p[:, 2] >= tol) & (p[:, 2] <= length - tol)
            )
            self._meshes[id(level)] = m
        return self._meshes[id(level)]

    def space(self, level, order, out_dim, kind):
        return lagrange_space(
            self.mesh_of(level), order, out_dim, kind, dof_map=UnstructuredNodalDofMap
        )

    def spaces_of(self, level):
        return [self.space(level, 2, DIM, "field"), self.space(level, 1, 1, "scalar")]

    @property
    def n_dofs(self):
        return int(self.velocity.ndof_linear + self.pressure.ndof_linear)

    def describe(self):
        return (
            f"{self.mesh.n_cells_total} Q2 cells (geometry degree "
            f"{self.options['geometry_order']}), {self.levels.n_levels} levels, "
            f"{self.n_dofs} DOFs ({int(self.velocity.ndof_linear)} velocity, "
            f"{int(self.pressure.ndof_linear)} pressure)"
        )

    def navier_stokes(self, viscosity):
        """The stationary Navier-Stokes scheme: Poiseuille inlet, no-slip wall,
        do-nothing outlet (the natural condition of the weak form)."""
        model = AbstractPhysicalWeakModel(dim=DIM)
        model.add_weak_form("main", NavierStokesWeakForm(dim=DIM, viscosity=viscosity))
        model.add_boundary_condition("0/inlet", Dirichlet(self.inflow))
        model.add_boundary_condition("0/wall", Dirichlet(zero_velocity))
        return EllipticSaddleScheme(model, [self.velocity, self.pressure])

    # -- The pieces of the block preconditioner -------------------------------

    def velocity_multigrid(self, smoother, **options):
        """A cycle on the velocity block, its operator read off the system."""

        def scheme(level):
            model = AbstractPhysicalWeakModel(dim=DIM)
            model.add_weak_form("main", VectorLaplacianWeakForm(dim=DIM))
            for side in ("inlet", "wall"):
                model.add_boundary_condition(side, Dirichlet(zero_velocity))
            return EllipticFEscheme(model, self.space(level, 2, DIM, "field"))

        return MG(build_hierarchy_nested(scheme, self.levels), smoother, **options)

    def block_preconditioner(self):
        """Block-triangular: velocity V-cycle, LSC on the Schur complement.

        The smoother is multiplicative Schwarz on the cell closures (one
        patch per cell): with the default face patches (two cells each) the
        iterations are the same and the solve takes twice the memory (3.1
        against 1.45 GB at 13 708 DOFs, 6.3 GB at 27 124).
        """
        velocity = MultigridInverse(
            self.velocity_multigrid(Schwarz(patches=cell_closure_patches)),
            component=U,
        )
        pressure = LSCInverse(self.velocity_mass_diagonal(), rtol=1e-4, max_iter=500)
        return BlockSchurPreconditioner(
            sweep=[P, U], inverses={U: velocity, P: pressure}
        )

    def velocity_mass_diagonal(self):
        model = AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=DIM))
        mass = EllipticFEscheme(model, self.velocity)
        lumped = ChebyshevInverse(mass, 1, bounds=(1.0, 2.0))
        return 1.0 / lumped.inverse_diagonal

    # -- Outputs ----------------------------------------------------------------

    def set_dofs(self, velocity_dofs, pressure_dofs):
        self.velocity.dofsl = xp.asarray(velocity_dofs)
        self.pressure.dofsl = xp.asarray(pressure_dofs)

    def evaluate(self, points):
        """``(u, v, w, p)`` at physical points inside the vessel, ``(n, 4)``."""
        points = xp.asarray(points)
        u = np.asarray(self.velocity.evaluate(points)).reshape(-1, DIM)
        p = np.asarray(self.pressure.evaluate(points)).reshape(-1, 1)
        return np.concatenate([u, p], axis=1)

    def inside(self, points, margin=1e-3):
        """Points strictly inside the vessel, by ``margin`` (relative)."""
        g = self.geometry
        z = points[:, 2]
        rho = np.linalg.norm(points[:, :2] - np.asarray(g.center(z)), axis=1)
        return (rho < (1.0 - margin) * g.radius(z)) & (z > 0.0) & (z < g.length)


def load_reference(path):
    """Rebuild the vessel of a saved reference, its solution in the spaces.

    Args:
        path: The ``.npz`` written by ``solve_aneurysm_3d.py``.

    Returns:
        ``(vessel, data)``: the :class:`Vessel` with its spaces holding the
        solution (``vessel.evaluate(points)`` anywhere inside), and the
        loaded arrays.
    """
    data = dict(np.load(path))
    options = {
        key: data[key].item()
        for key in (
            "stretch",
            "offset",
            "n_segments",
            "n_levels",
            "geometry_order",
            "quad_order",
        )
    }
    vessel = Vessel(**options)
    vessel.set_dofs(data["velocity_dofs"], data["pressure_dofs"])
    return vessel, data


def peak_memory_gb():
    """The process's peak physical footprint (macOS), or its peak RSS, in GB."""
    if sys.platform == "darwin":
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        buffer = ctypes.create_string_buffer(512)
        # RUSAGE_INFO_V4: ri_lifetime_max_phys_footprint at byte 240
        if libproc.proc_pid_rusage(os.getpid(), 4, buffer) == 0:
            return int.from_bytes(buffer.raw[240:248], "little") / 2**30
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
