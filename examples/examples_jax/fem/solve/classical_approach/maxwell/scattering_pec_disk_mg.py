"""Scattering by a perfectly conducting disk at k0 = 10 pi: Nedelec FEM, multigrid.

The first case of section 4.2.2 of Fure, Pernet, Sirdey and Tordeux (SN PDE
Appl. 2020), with its values: time-harmonic Maxwell in 2D, transverse electric
polarisation, ``exp(-i omega t)``, ``eps_r = mu_r = 1``, ``k0 = 10 pi`` (ten
wavelengths across the square),

    curl curl E - k0^2 E = 0                    in [-1, 1]^2 minus D(0, 0.4),
    n x E = 0                                   on the circle (perfect conductor),
    i k0 Y n x (E x n) - n x curl E = h         on the square, Y = -1,

with the incident wave ``E_inc = (0, exp(i k0 x))``. ``E = E_re + i E_im`` is
one Nedelec_2 space holding two fields. The paper meshes at 1/30 next to the
obstacle and 1/15 next to the square; Nedelec_2 is given cells 1.5 times
larger, 1/20 and 1/10 (graded in between). Measured against Mie (exact data /
paper's condition), at about the same number of DOFs:

* Nedelec_1 at 1/30 - 1/15: 50 592 DOFs, 204 iterations, 5.5e-2 / 6.3e-2;
* Nedelec_2 at 1/20 - 1/10: 45 960 DOFs, 558 iterations, 1.3e-2 / 3.4e-2;
* Nedelec_2 at 1/30 - 1/15: 113 520 DOFs, 435 iterations, 3.3e-3 / 3.2e-2.

With the paper's first-order absorbing condition the error stops near 3e-2:
the truncation dominates once the element is accurate enough.

The linear system is solved by FGMRES preconditioned by one V-cycle of a
geometric multigrid on the SHIFTED operator ``k0^2 -> k0^2 (1 + 0.5 i)``
(complex shifted Laplacian): Hiptmair smoother (point relaxation plus a
relaxation in the Q3 potential space, Re and Im of a node together), Galerkin
coarse levels, on a gmsh mesh refined 1-to-4 twice. The coarsest level has
``k0 h`` up to 12: it does not resolve the wave, the shift is what makes it
usable.

The disk has an exact solution, the Mie series, so two outer conditions are
solved and compared with it:

* the exact data (``h`` of the Mie field): the error is the discretisation's;
* the condition of the paper (``h`` of the incident wave only): the scattered
  wave is absorbed to first order, the error adds the reflection off the
  square.

Figures as the paper's Fig. 11: scattered ``E_x`` and ``E_y``, total ``E_y``,
the mesh, plus the errors against Mie. Needs the optional ``mesh`` extra
(gmsh) and scipy. Saves ``scattering_pec_disk_mg*.png`` next to this file.
"""

# %%
import copy
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy import special

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    nedelec_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredFaceDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import HiptmairSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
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
K0 = 10 * np.pi
RADIUS = 0.4
# Finest level, next to the obstacle / the square. The paper meshes at
# 1/30 and 1/15; Nedelec_2 is given cells 1.5 times larger (see the docstring).
H_OBS, H_EXT = 1 / 20, 1 / 10
ORDER = 2  # Nedelec_ORDER, potential Q_{ORDER+1}
N_LEVELS = 3  # with 4, the coarsest mesh is as coarse as gmsh can make it
SHIFT = 0.5  # k0^2 -> k0^2 (1 + i SHIFT) in the preconditioner
N_GRID = 501  # points per direction of the plotting grid
# The fields' colour map: ParaView's "Rainbow Desaturated", the one of the
# paper's figures (read off the colour bar of its Fig. 11).
CMAP = LinearSegmentedColormap.from_list(
    "rainbow_desaturated",
    [
        (0.278, 0.278, 0.858),
        (0.0, 0.0, 0.357),
        (0.0, 1.0, 1.0),
        (0.0, 0.5, 0.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.380, 0.0),
        (0.420, 0.0, 0.0),
        (0.878, 0.301, 0.301),
    ],
)

TIMINGS = {}  # phase -> seconds, printed as they end and summed at the end


def timed(label, start):
    """Record and print the time since ``start``."""
    TIMINGS[label] = time.perf_counter() - start
    print(f"  [{TIMINGS[label]:6.1f} s] {label}", flush=True)
    return time.perf_counter()


T_START = time.perf_counter()
SCHEME_SECONDS = []  # per level: mesh, basis, DOF map, scheme

# %% The Mie series
N_TERMS = int(1.5 * K0 * np.sqrt(2) + 20)
_n = np.arange(-N_TERMS, N_TERMS + 1)
_coef = (1j) ** _n.astype(complex)
# The Bessel functions by their three-term recurrence, J downward (Miller's
# algorithm, normalised by J_0 + 2 sum J_2k = 1) and Y upward, both stable in
# that direction; negative orders by J_{-m} = (-1)^m J_m, derivatives by
# J_m' = (J_{m-1} - J_{m+1}) / 2. Measured: 4.7e-15 from scipy's `jv`/`yv`,
# 350 times faster. scipy order by order (`jv`, `jvp`, `hankel1`, `h1vp` from
# -N to N) took 75 s on the 300 x 300 grid, against 2 s for the FEM solve.
_order = np.abs(_n)
_parity = np.where(_n < 0, (-1.0) ** _order, 1.0)


def _bessel_jy(n_max, x):
    """``J_m(x)`` and ``Y_m(x)`` for ``m = 0 .. n_max``, ``x`` ``(P,)``."""
    start = int(n_max + np.max(x) + 40) // 2 * 2 + 2  # even, well past both
    j = np.zeros((x.size, n_max + 1))
    above, current = np.zeros_like(x), np.full_like(x, 1e-30)
    total = np.zeros_like(x)  # J_0 + 2 sum J_2k, not yet normalised
    for k in range(start, 0, -1):
        above, current = current, 2 * k / x * current - above  # order k - 1
        if k - 1 <= n_max:
            j[:, k - 1] = current
        if (k - 1) % 2 == 0:
            total += (2.0 if k > 1 else 1.0) * current
        scale = np.where(np.abs(current) > 1e250, 1e-250, 1.0)
        above, current, total = above * scale, current * scale, total * scale
        j *= scale[:, None]
    j /= total[:, None]
    y = np.empty_like(j)
    y[:, 0], y[:, 1] = special.y0(x), special.y1(x)
    for k in range(1, n_max):
        y[:, k + 1] = 2 * k / x * y[:, k] - y[:, k - 1]
    return j, y


def _bessel(x):
    """``J_n(x)``, ``H_n(x)`` and their derivatives for ``n = -N .. N``, ``x`` ``(P,)``."""
    j, y = _bessel_jy(N_TERMS + 1, x)
    h = j + 1j * y

    def derivative(f):
        below = np.concatenate([-f[:, 1:2], f[:, :-2]], axis=1)  # f_{-1} = -f_1
        return 0.5 * (below - f[:, 1:])

    j_d, h_d = derivative(j), derivative(h)
    return tuple(_parity * f[:, _order] for f in (j[:, :-1], j_d, h[:, :-1], h_d))


_j_a, _jd_a, _h_a, _hd_a = _bessel(np.array([K0 * RADIUS]))
_ratio = (_jd_a / _hd_a)[0]


def mie(points, chunk=8192):
    """Total field of the perfectly conducting disk: ``E`` (complex) and ``H_z``.

    Args:
        points: ``(N, 2)``, outside the disk.
        chunk: Points per batch (bounds the ``(chunk, 2 N + 1)`` tables).

    Returns:
        ``(E, H_z)``, ``(N, 2)`` and ``(N,)`` complex.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    fields, h_zs = [], []
    for start in range(0, len(points), chunk):
        part = points[start : start + chunk]
        r = np.hypot(part[:, 0], part[:, 1])
        theta = np.arctan2(part[:, 1], part[:, 0])
        j, j_d, h, h_d = _bessel(K0 * r)
        radial = j - _ratio * h
        d_radial = j_d - _ratio * h_d
        phase = _coef * np.exp(1j * _n * theta[:, None])
        h_z = np.sum(radial * phase, axis=1)
        d_r = K0 * np.sum(d_radial * phase, axis=1)
        d_theta = np.sum(1j * _n * radial * phase, axis=1)
        cos, sin = np.cos(theta), np.sin(theta)
        d_x = cos * d_r - sin / r * d_theta
        d_y = sin * d_r + cos / r * d_theta
        fields.append((1j / K0) * np.stack([d_y, -d_x], axis=1))
        h_zs.append(h_z)
    return np.concatenate(fields), np.concatenate(h_zs)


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


# %% The nested meshes: the coarsest has the sizes x 2^(N_LEVELS - 1)
def mesh_size(x, y):
    """Graded from the obstacle to the square, on the coarsest level."""
    to_obstacle = max(np.hypot(x, y) - RADIUS, 0.0)
    to_square = max(1.0 - max(abs(x), abs(y)), 0.0)
    t = to_obstacle / max(to_obstacle + to_square, 1e-12)
    return 2 ** (N_LEVELS - 1) * (H_OBS + (H_EXT - H_OBS) * t)


print("meshes", flush=True)
t0 = time.perf_counter()
square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
macro = macro_mesh_from_loops(
    square,
    holes=[ExactCircle(0.0, 0.0, RADIUS)],
    order=2,
    mesh_size=mesh_size,
    smooth=False,  # the square's sides are segments, not a spline through the corners
)
t0 = timed(f"gmsh: coarsest mesh (sizes x {2 ** (N_LEVELS - 1)})", t0)
hierarchy_meshes = mesh_hierarchy(macro, n_levels=N_LEVELS)
t0 = timed(f"mesh hierarchy: {N_LEVELS - 1} refinements 1-to-4", t0)


def zero(x):
    return scimba.xp.zeros(4)  # (E_re, E_im)


incident = PlaneWave(K0, (1.0, 0.0))


def model(shift, outer_condition):
    pde = AbstractPhysicalWeakModel(dim=2)
    pde.add_weak_form("main", MaxwellWeakForm(K0, shift=shift))
    pde.add_boundary_condition("obstacle", Dirichlet(zero))
    pde.add_boundary_condition("outer", outer_condition)
    return pde


def shifted_scheme(level_macro):
    """One level of the preconditioner: the shifted operator on that mesh."""
    start = time.perf_counter()
    mesh = UnstructuredMesh.from_macro_mesh(
        level_macro, UnitSquareTensorized(dim=2, order=2 * ORDER + 4)
    )
    mesh.label_boundary("obstacle", lambda p: np.hypot(p[:, 0], p[:, 1]) < 0.7)
    mesh.label_boundary("outer", lambda p: np.hypot(p[:, 0], p[:, 1]) >= 0.7)
    layout = nedelec_dof_layout(ORDER)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(2),
        out_dim=2,
        mesh=mesh,
        basis_type="field",
        local_basis=lambda y, i, m: local_nedelec_basis(
            y, i, m, order=ORDER, out_dim=2
        ),
        local_basis_by_logical=lambda y, i, m: local_nedelec_basis_by_logical(
            y, i, m, order=ORDER, out_dim=2
        ),
        dof_layout=layout,
    )
    variables = VariablesVectorElement(
        basis=basis, nb_variables=2, n_fields=2, dof_map=UnstructuredFaceDofMap
    )
    scheme = EllipticFEscheme(
        model(SHIFT, MaxwellImpedance(K0, incident=incident)), variables
    )
    SCHEME_SECONDS.append(time.perf_counter() - start)
    return scheme


def potential(mesh):
    """Hiptmair's potential space on a level: Q_{ORDER+1}, whose gradients lie in Nedelec_ORDER."""
    return lagrange_space(mesh, ORDER + 1, dof_map=UnstructuredNodalDofMap)


print("preconditioner", flush=True)
t0 = time.perf_counter()
hierarchy = build_hierarchy_nested(shifted_scheme, hierarchy_meshes)
TIMINGS["levels: meshes, bases, DOF maps, schemes"] = sum(SCHEME_SECONDS)
print(
    f"  [{sum(SCHEME_SECONDS):6.1f} s] levels: meshes, bases, DOF maps, schemes "
    f"({', '.join(f'{v:.1f}' for v in SCHEME_SECONDS)} s, coarse first)",
    flush=True,
)
# The rest of the hierarchy build, the schemes' share taken out.
t0 = timed(
    "levels: transfers, fine blocks, Galerkin coarse blocks", t0 + sum(SCHEME_SECONDS)
)
multigrid = MG(
    hierarchy,
    HiptmairSmoother(potential, omega=0.35, omega_aux=1.0),
    nu_pre=2,
    nu_post=2,
    own_operator=True,  # the cycle smooths the shifted operator, not FGMRES's
)
finest = hierarchy.levels[-1].scheme
t0 = timed("multigrid setup: Hiptmair (G, node blocks), coarsest factorisation", t0)
print(f"  DOFs per level: {[level.n_dofs for level in hierarchy.levels]}", flush=True)
solver = LinearKrylov(
    tol=1e-8, cg_solver="fgmres:50", preconditioner=multigrid, max_iter_linear=1500
)


def solve(outer_condition, label):
    """The unshifted problem on the finest mesh, FGMRES + one V-cycle."""
    scheme = copy.copy(finest)
    scheme.pde = model(0.0, outer_condition)
    t = time.perf_counter()
    dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
    dofs = scimba.block_until_ready(dofs)
    timed(f"{label}: assembly + FGMRES (compilation included)", t)
    print(
        f"           FGMRES {int(report.n_linear)} iterations, converged "
        f"{bool(report.converged)}",
        flush=True,
    )
    return scheme, dofs


def resolve(scheme, label):
    """The same solve again, already compiled: what a new right-hand side costs."""
    t = time.perf_counter()
    dofs, _ = EllipticFEscheme.solve_pure(scheme, solver=solver)
    scimba.block_until_ready(dofs)
    timed(f"{label}: assembly + FGMRES again (compiled)", t)


# %% Solve, then evaluate on a grid and compare with Mie
print("grid", flush=True)
t0 = time.perf_counter()
grid_x, grid_y = np.meshgrid(
    np.linspace(-0.995, 0.995, N_GRID), np.linspace(-0.995, 0.995, N_GRID)
)
grid = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
outside = np.hypot(grid[:, 0], grid[:, 1]) > RADIUS * 1.005
exact = np.full((len(grid), 2), np.nan + 0j)
exact[outside] = mie(grid[outside])[0]
e_incident = np.full((len(grid), 2), np.nan + 0j)
e_incident[outside] = np.asarray(
    scimba.vmap(incident)(scimba.xp.asarray(grid[outside]))
)
points = scimba.xp.asarray(grid[outside])
t0 = timed("Mie series on the grid", t0)
cells, preimages, _ = finest.variables.mesh.locate(points)
t0 = timed(f"point location of {len(points)} grid points", t0)

fields = {}
for label, condition in {
    "exact (Mie) data": MieImpedance(K0, incident=incident),
    "paper: incident data": MaxwellImpedance(K0, incident=incident),
}.items():
    print(label, flush=True)
    scheme, dofs = solve(condition, label)
    variables = scheme.variables
    t0 = time.perf_counter()
    values = np.asarray(
        scimba.vmap(
            lambda c, x, x_hat: VariablesVectorElement.local_expansion_pure(
                variables, dofs, c, x, x_hat
            )
        )(cells, points, preimages)
    )
    t0 = timed(f"{label}: field on the grid", t0)
    field = np.full((len(grid), 2), np.nan + 0j)
    field[outside] = values[:, :2] + 1j * values[:, 2:]
    fields[label] = field
    error = np.sqrt(np.nanmean(np.sum(np.abs(field - exact) ** 2, axis=1)))
    error /= np.sqrt(np.nanmean(np.sum(np.abs(exact) ** 2, axis=1)))
    print(f"  relative L2 error vs Mie on the grid: {error:.2e}", flush=True)
resolve(scheme, label)

# %% Figures, once everything is computed
print("figures", flush=True)
t0 = time.perf_counter()
total = fields["paper: incident data"]
scattered = total - e_incident
shape = grid_x.shape


def panel(ax, values, title):
    # The 99.5th percentile, not the maximum: the field is singular at the
    # corners of an obstacle, and a few peaks there would flatten the rest of
    # the map into the middle of the colour scale.
    bound = np.nanpercentile(np.abs(values), 99.5)
    image = ax.pcolormesh(
        grid_x, grid_y, values.reshape(shape), cmap=CMAP, vmin=-bound, vmax=bound
    )
    plt.colorbar(image, ax=ax, extend="both")
    ax.add_patch(plt.Circle((0.0, 0.0), RADIUS, color="white"))
    ax.set_aspect("equal")
    ax.set_title(title)


# As the paper's Fig. 11, with the paper's outer condition.
fig, axes = plt.subplots(2, 2, figsize=(13, 12))
panel(axes[0, 0], scattered[:, 0].real, "scattered field, Re E_x")
panel(axes[0, 1], scattered[:, 1].real, "scattered field, Re E_y")
panel(axes[1, 0], total[:, 1].real, "total field, Re E_y")
corner_ids = [0, 2, 8, 6]  # corners of an order-2 cell, in turn
finest_macro = hierarchy_meshes.levels[-1]
quads = np.asarray(finest_macro.nodes)[np.asarray(finest_macro.cells)[:, corner_ids]]
axes[1, 1].add_collection(
    PolyCollection(quads, facecolors="none", edgecolors="k", linewidths=0.1)
)
axes[1, 1].set_xlim(-1, 1)
axes[1, 1].set_ylim(-1, 1)
axes[1, 1].set_aspect("equal")
axes[1, 1].set_title(f"finest mesh: {len(quads)} cells, 1/20 to 1/10")
fig.suptitle(f"PEC disk, k0 = 10 pi, Nedelec_{ORDER}, FGMRES + shifted multigrid")
fig.tight_layout()
fig.savefig(_HERE / "scattering_pec_disk_mg.png", dpi=110)

# Against Mie.
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
panel(axes[0], exact[:, 1].real, "Mie, total Re E_y")
for ax, label in zip(axes[1:], fields):
    gap = np.linalg.norm(fields[label] - exact, axis=1)
    image = ax.pcolormesh(grid_x, grid_y, gap.reshape(shape), cmap="magma")
    plt.colorbar(image, ax=ax)
    ax.add_patch(plt.Circle((0.0, 0.0), RADIUS, color="white"))
    ax.set_aspect("equal")
    ax.set_title(f"|E_FEM - E_Mie|, {label}")
fig.tight_layout()
fig.savefig(_HERE / "scattering_pec_disk_mg_vs_mie.png", dpi=110)
timed("figures", t0)
print(f"total {time.perf_counter() - T_START:.1f} s, of which:")
for phase, seconds in TIMINGS.items():
    print(f"  {seconds:6.1f} s  {phase}")
plt.show()
