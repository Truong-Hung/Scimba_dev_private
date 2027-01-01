"""Scattering of a plane wave by a perfectly conducting disk, Nedelec FEM.

The first test case of Fure, Pernet, Sirdey and Tordeux (SN PDE Appl. 2020,
section 4.2.2), at low frequency: time-harmonic Maxwell in 2D, transverse
electric polarisation, ``exp(-i omega t)``,

    curl curl E - k0^2 E = 0                    in Omega = [-1, 1]^2 minus D(0, 0.4),
    n x E = 0                                   on the circle (perfect conductor),
    i k0 Y n x (E x n) - n x curl E = h         on the square, Y = -1,

with the incident wave ``E_inc = (0, exp(i k0 x))``. ``E = E_re + i E_im`` is
ONE Nedelec space holding two fields (``VariablesVectorElement(n_fields=2)``),
the real and the imaginary part.

The disk has an exact solution, the Mie series: for the perfect conductor in TE,

    H_z = sum_n i^n [J_n(k r) - J_n'(k a) / H_n'(k a) H_n(k r)] exp(i n theta),
    E = (i / k) curl H_z,

so the FEM error is measured, not judged by eye. Two outer conditions:

* the exact data (``h`` of the Mie field): the error is the discretisation's;
* the condition of the paper (``h`` of the incident wave only): the scattered
  wave is absorbed to first order, the error adds the reflection off the
  square.

Low frequency and a small mesh, solved directly (dense Jacobian): the
validation of the physics before the multigrid solver of the next cases.
Needs the optional ``mesh`` extra (gmsh) and scipy. Saves
``scattering_pec_disk_mie.png`` next to this file.
"""

# %%
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from scipy import special

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    nedelec_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredFaceDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearSolve
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.maxwell_weak_form import (
    MaxwellImpedance,
    MaxwellWeakForm,
    PlaneWave,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)

_HERE = Path(__file__).resolve().parent
K0 = np.pi  # half a wavelength across the square's side (the paper: 10 pi)
RADIUS = 0.4
ORDER = 1  # Nedelec_1
MESH_SIZE = 0.1

# %% The Mie series
N_TERMS = int(1.5 * K0 * np.sqrt(2) + 20)
_n = np.arange(-N_TERMS, N_TERMS + 1)
_coef = (1j) ** _n.astype(complex)
_ratio = special.jvp(_n, K0 * RADIUS) / special.h1vp(_n, K0 * RADIUS)


def mie(points):
    """Total field of the perfectly conducting disk: ``E`` (complex) and ``H_z``.

    Args:
        points: ``(N, 2)``, outside the disk.

    Returns:
        ``(E, H_z)``, ``(N, 2)`` and ``(N,)`` complex.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    r = np.hypot(points[:, 0], points[:, 1])
    theta = np.arctan2(points[:, 1], points[:, 0])
    kr = K0 * r[:, None]
    radial = special.jv(_n, kr) - _ratio * special.hankel1(_n, kr)
    d_radial = special.jvp(_n, kr) - _ratio * special.h1vp(_n, kr)
    phase = np.exp(1j * _n * theta[:, None])
    h_z = np.sum(_coef * radial * phase, axis=1)
    d_r = np.sum(_coef * K0 * d_radial * phase, axis=1)
    d_theta = np.sum(_coef * 1j * _n * radial * phase, axis=1)
    cos, sin = np.cos(theta), np.sin(theta)
    d_x = cos * d_r - sin / r * d_theta
    d_y = sin * d_r + cos / r * d_theta
    return (1j / K0) * np.stack([d_y, -d_x], axis=1), h_z


class MieImpedance(MaxwellImpedance):
    """The impedance condition with the data of the exact (Mie) field."""

    def data(self, x, n):
        def host(x, n):
            shape = x.shape[:-1]
            xs, ns = np.asarray(x).reshape(-1, 2), np.asarray(n).reshape(-1, 2)
            e, h_z = mie(xs)
            curl = 1j * K0 * h_z  # curl E = i k0 H_z
            tangential = e - np.sum(e * ns, axis=1, keepdims=True) * ns
            n_cross_curl = np.stack([ns[:, 1] * curl, -ns[:, 0] * curl], axis=1)
            h = 1j * K0 * self.admittance * tangential - n_cross_curl
            return h.reshape(*shape, 2).astype(np.complex128)

        # JAX only: the scimba hat has no host callback, so this condition (the
        # exact Mie data, computed by numpy) does not run on the torch backend.
        return jax.pure_callback(
            host,
            jax.ShapeDtypeStruct(x.shape, np.complex128),
            x,
            n,
            vmap_method="expand_dims",
        )


# %% Mesh and space
def zero(x):
    return scimba.xp.zeros(4)  # (E_re, E_im)


square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
macro = macro_mesh_from_loops(
    square,
    holes=[ExactCircle(0.0, 0.0, RADIUS)],
    order=2,
    mesh_size=MESH_SIZE,
    smooth=False,  # the square's sides are segments, not a spline through the corners
)
mesh = UnstructuredMesh.from_macro_mesh(
    macro, UnitSquareTensorized(dim=2, order=2 * ORDER + 4)
)
mesh.label_boundary("obstacle", lambda p: np.hypot(p[:, 0], p[:, 1]) < 0.7)
mesh.label_boundary("outer", lambda p: np.hypot(p[:, 0], p[:, 1]) >= 0.7)
layout = nedelec_dof_layout(ORDER)
basis = AnalyticBasis(
    nb_basis=layout.nb_local_dofs(2),
    out_dim=2,
    mesh=mesh,
    basis_type="field",
    local_basis=lambda y, i, m: local_nedelec_basis(y, i, m, order=ORDER, out_dim=2),
    local_basis_by_logical=lambda y, i, m: local_nedelec_basis_by_logical(
        y, i, m, order=ORDER, out_dim=2
    ),
    dof_layout=layout,
)


def solve(outer_condition):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", MaxwellWeakForm(K0))
    model.add_boundary_condition("obstacle", Dirichlet(zero))
    model.add_boundary_condition("outer", outer_condition)
    variables = VariablesVectorElement(
        basis=basis, nb_variables=2, n_fields=2, dof_map=UnstructuredFaceDofMap
    )
    scheme = EllipticFEscheme(model, variables)
    t0 = time.perf_counter()
    dofs, _ = EllipticFEscheme.solve_pure(scheme, solver=LinearSolve())
    return variables, scimba.block_until_ready(dofs), time.perf_counter() - t0


incident = PlaneWave(K0, (1.0, 0.0))
conditions = {
    "exact (Mie) data": MieImpedance(K0, incident=incident),
    "paper: incident data": MaxwellImpedance(K0, incident=incident),
}

# %% Solve, then compare with Mie on a grid
grid_x, grid_y = np.meshgrid(
    np.linspace(-0.99, 0.99, 121), np.linspace(-0.99, 0.99, 121)
)
grid = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
outside = np.hypot(grid[:, 0], grid[:, 1]) > RADIUS * 1.01
exact = np.full((len(grid), 2), np.nan + 0j)
exact[outside] = mie(grid[outside])[0]
# Located once, as a batch (a point-by-point search costs minutes).
points = scimba.xp.asarray(grid[outside])
cells, preimages, _ = mesh.locate(points)

fields = {}
for label, condition in conditions.items():
    variables, dofs, seconds = solve(condition)
    values = np.asarray(
        scimba.vmap(
            lambda c, x, x_hat: VariablesVectorElement.local_expansion_pure(
                variables, dofs, c, x, x_hat
            )
        )(cells, points, preimages)
    )
    field = np.full((len(grid), 2), np.nan + 0j)
    field[outside] = values[:, :2] + 1j * values[:, 2:]
    fields[label] = field
    error = np.sqrt(np.nanmean(np.sum(np.abs(field - exact) ** 2, axis=1)))
    error /= np.sqrt(np.nanmean(np.sum(np.abs(exact) ** 2, axis=1)))
    print(
        f"{label:22s} {scimba.xp.size(dofs)} DOFs, solve {seconds:.1f} s, "
        f"relative L2 error vs Mie {error:.2e}"
    )

# %% Figures
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
shape = grid_x.shape
panels = [
    ("Re E_x, FEM (exact data)", fields["exact (Mie) data"][:, 0].real),
    ("Re E_x, Mie", exact[:, 0].real),
    (
        "|E_FEM - E_Mie|, exact data",
        np.linalg.norm(fields["exact (Mie) data"] - exact, axis=1),
    ),
    (
        "|E_FEM - E_Mie|, paper's condition",
        np.linalg.norm(fields["paper: incident data"] - exact, axis=1),
    ),
    ("Re E_y, FEM (exact data)", fields["exact (Mie) data"][:, 1].real),
    ("Re E_y, Mie", exact[:, 1].real),
    ("Re E_y, FEM (paper's condition)", fields["paper: incident data"][:, 1].real),
    ("|E|, Mie", np.linalg.norm(exact, axis=1)),
]
for ax, (title, values) in zip(axes.ravel(), panels):
    image = ax.pcolormesh(grid_x, grid_y, values.reshape(shape), cmap="RdBu_r")
    fig.colorbar(image, ax=ax)
    ax.add_patch(plt.Circle((0.0, 0.0), RADIUS, color="0.6"))
    ax.set_aspect("equal")
    ax.set_title(title)
fig.suptitle(f"PEC disk, k0 = {K0 / np.pi:.0f} pi, Nedelec_{ORDER}, h = {MESH_SIZE}")
fig.tight_layout()
fig.savefig(_HERE / "scattering_pec_disk_mie.png", dpi=120)
plt.show()
