"""The channel of the Schäfer-Turek benchmarks, shared by the cylinder examples.

Geometry, curved gmsh mesh and its nested refinements, Q2/Q1 spaces, the pieces
of the block preconditioners and the forces by the residual: what the stationary
example (2D-1) and the unsteady ones (2D-2, 2D-3) have in common. Not a script.

Channel [0, 2.2] x [0, 0.41], cylinder of radius 0.05 centred at (0.2, 0.2).
Needs the optional mesh extra (gmsh).
"""

import copy

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schur import (
    CahouetChabatInverse,
    ChebyshevInverse,
    LSCInverse,
    MultigridInverse,
    PCDInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    PressureConvectionDiffusionWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic

xp = scimba.xp
L, H, CX, CY, R = 2.2, 0.41, 0.2, 0.2, 0.05
DIAMETER = 2.0 * R
U, P = 0, 1  # the two spaces
NO_SLIP = ("walls", "cylinder")


class Inflow(ScimbaPytree):
    """The parabolic inflow of maximum ``u_max`` (a leaf: no recompilation)."""

    u_max = dynamic()

    def __init__(self, u_max):
        self.u_max = u_max

    def __call__(self, x):
        profile = 4.0 * self.u_max * x[1] * (H - x[1]) / H**2
        return xp.stack([profile, xp.zeros_like(profile)])


def zero_velocity(x):
    return xp.zeros(2)


def zero_pressure(x):
    return xp.zeros(1)


class Channel:
    """The mesh, its nested levels and the Taylor-Hood spaces of the finest.

    Args:
        mesh_size: Cell size of the coarsest mesh, away from the cylinder (0.35
            of it at the cylinder).
        n_levels: Number of nested levels, the last one is solved on.
    """

    def __init__(self, mesh_size=0.06, n_levels=2):
        def size(x, y):
            near = min(1.0, np.hypot(x - CX, y - CY) / 0.5)
            return mesh_size * (0.35 + 0.65 * near)

        macro = macro_mesh_from_loops(
            np.array([[0, 0], [L, 0], [L, H], [0, H]], float),
            holes=[ExactCircle(CX, CY, R)],
            order=2,
            mesh_size=size,
            smooth=False,
        )
        self.levels = mesh_hierarchy(macro, n_levels=n_levels)
        self.quadrature = UnitSquareTensorized(dim=2, order=4)
        self._meshes = {}
        self.mesh = self.mesh_of(self.levels.finest)
        self.velocity, self.pressure = self.spaces_of(self.levels.finest)

    def mesh_of(self, level):
        if id(level) not in self._meshes:
            m = UnstructuredMesh.from_macro_mesh(level, self.quadrature)
            m.label_boundary("inlet", lambda p: p[:, 0] < 1e-6)
            m.label_boundary("outlet", lambda p: p[:, 0] > L - 1e-6)
            m.label_boundary("walls", lambda p: (p[:, 1] < 1e-6) | (p[:, 1] > H - 1e-6))
            m.label_boundary(
                "cylinder", lambda p: np.hypot(p[:, 0] - CX, p[:, 1] - CY) < 1.5 * R
            )
            self._meshes[id(level)] = m
        return self._meshes[id(level)]

    def space(self, level, order, out_dim, kind):
        mesh = self.mesh_of(level)
        return lagrange_space(
            mesh, order, out_dim, kind, dof_map=UnstructuredNodalDofMap
        )

    def spaces_of(self, level):
        return [self.space(level, 2, 2, "field"), self.space(level, 1, 1, "scalar")]

    @property
    def n_dofs(self):
        return int(self.velocity.ndof_linear + self.pressure.ndof_linear)

    def describe(self):
        return (
            f"{self.mesh.n_cells_total} curved Q2 cells, {self.levels.n_levels} "
            f"levels, {self.n_dofs} DOFs"
        )

    # -- The pieces of the block preconditioners ------------------------------

    def velocity_multigrid(self, smoother, **options):
        """A cycle on the velocity block, its operator read off the system."""

        def scheme(level):
            model = AbstractPhysicalWeakModel(dim=2)
            model.add_weak_form("main", VectorLaplacianWeakForm(dim=2))
            for side in ("inlet", *NO_SLIP):
                model.add_boundary_condition(side, Dirichlet(zero_velocity))
            return EllipticFEscheme(model, self.space(level, 2, 2, "field"))

        return MG(build_hierarchy_nested(scheme, self.levels), smoother, **options)

    def pressure_laplacian_inverse(self):
        """One cycle on the pressure Laplacian, zero on the outlet (do-nothing)."""

        def scheme(level):
            model = AbstractPhysicalWeakModel(dim=2)
            form = PressureConvectionDiffusionWeakForm(self.velocity)
            model.add_weak_form("main", form)
            model.add_boundary_condition("outlet", Dirichlet(zero_pressure))
            return EllipticFEscheme(model, self.space(level, 1, 1, "scalar"))

        mg = MG(
            build_hierarchy_nested(scheme, self.levels),
            DampedJacobiSmoother(omega=2.0 / 3.0),
        )
        return MultigridInverse(mg, constant=True, parameter_free=True)

    def mass(self, space):
        model = AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2))
        return EllipticFEscheme(model, space)

    def velocity_mass_diagonal(self):
        lumped = ChebyshevInverse(self.mass(self.velocity), 1, bounds=(1.0, 2.0))
        return 1.0 / lumped.inverse_diagonal

    def schur_inverse(self, kind, coefficients_of):
        """The Schur complement of an implicit time stage.

        Args:
            kind: ``"cahouet_chabat"``, ``"pcd"`` or ``"lsc"``.
            coefficients_of: ``stage scheme -> (a_ii dt, nu)``.
        """
        laplace = self.pressure_laplacian_inverse()
        if kind == "lsc":
            diagonal = self.velocity_mass_diagonal()
            return LSCInverse(
                diagonal, laplace_inverse=laplace, rtol=1e-2, max_iter=100
            )
        mass = ChebyshevInverse(self.mass(self.pressure), 2, parameter_free=True)
        if kind == "cahouet_chabat":
            return CahouetChabatInverse(mass, laplace, coefficients_of)
        if kind != "pcd":
            raise ValueError(f"unknown Schur complement {kind!r}")
        # S^-1 ~ -(1/s) M_p^-1 (M_p / s + nu K_p + w . grad) A_p^-1, s = a_ii dt
        form = PressureConvectionDiffusionWeakForm(
            self.velocity, xp.zeros_like(self.velocity.dofsl), delta=1.0
        )
        convection = EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(form), self.pressure
        )
        fields, factor = PcdFields(coefficients_of), PcdFactor(coefficients_of)
        return ScaledInverse(
            PCDInverse(mass, laplace, convection, fields_of=fields), factor
        )

    # -- Outputs ---------------------------------------------------------------

    def cylinder_nodes(self):
        return np.asarray(self.velocity.boundary_dofs("cylinder"))

    def pressure_drop_weights(self):
        """The linear functional ``p(0.15, 0.2) - p(0.25, 0.2)`` of the pressure DOFs."""
        points = xp.asarray([[CX - R, CY], [CX + R, CY]])

        def drop(dofs):
            space = copy.copy(self.pressure)
            space.dofsl = dofs
            front, back = space.evaluate(points)[:, 0]
            return front - back

        return scimba.grad(drop)(xp.zeros_like(self.pressure.dofsl)).reshape(-1)


class PcdFields(ScimbaPytree):
    """What ``F_p`` reads off the stage solved: the viscosity and the mass shift."""

    def __init__(self, coefficients_of):
        self.coefficients_of = coefficients_of

    def __call__(self, scheme):
        step, viscosity = self.coefficients_of(scheme)
        return {"viscosity": viscosity, "delta": 1.0 / step}


class PcdFactor(ScimbaPytree):
    """``1 / (a_ii dt)`` of the stage solved."""

    def __init__(self, coefficients_of):
        self.coefficients_of = coefficients_of

    def __call__(self, scheme):
        return 1.0 / self.coefficients_of(scheme)[0]


def force_on_cylinder(momentum_residual, nodes):
    """The force of the fluid on the cylinder, by the residual.

    The momentum residual of the solution, assembled with the cylinder left
    free, summed over its nodes (the test function 1 on the cylinder).
    """
    return -momentum_residual.reshape(-1, 2)[nodes].sum(axis=0)


def coefficients(force, u_mean):
    """``(C_D, C_L) = 2 F / (rho U_mean^2 D)``."""
    return 2.0 / (u_mean**2 * DIAMETER) * force
