"""Scattering by a sound-soft disk: Schwarz methods on an unstructured annulus.

    Delta u_s + k^2 u_s = 0     in 0.25 < |x| < 1,
    u_s = -u_inc                on |x| = 0.25 (the sound-soft hole),
    d_n u_s - i k u_s = 0       on |x| = 1 (impedance, first-order Sommerfeld),

the field scattered by the hole when the plane wave ``u_inc = exp(i k x)``
hits it; ``u_s = (u_Re, u_Im)`` in real form (``HelmholtzWeakForm``,
``Sommerfeld(k)``), the Dirichlet datum ``(-cos k x, -sin k x)`` imposed by
lifting (``Dirichlet``). The total field is ``u_inc + u_s``.

Mesh and space. GMSH meshes the annulus (both circles exact,
``macro_mesh_from_loops``) in quads of degree 2 at size ``2 h``, and every
cell is split into four (``unstructured_mesh_hierarchy``): a nested pair
whose fine level is the solve mesh and whose coarse level serves the
two-level methods. Isoparametric Q2 (``UnstructuredLagrangeDofMap``), ``h``
set for 11 nodes per wavelength (two per cell). Q2 rather than Q1: the
curved Q2 cells follow the two circles to ``O(h^3)`` where Q1 cells leave a
polygon, and Q2 has the smaller pollution error at the same number of
nodes per wavelength. Measured at k = 20 (checked by script, not run
here): Q1 on a GMSH mesh at ``h / 2`` (11 nodes per wavelength, 8 972
DOFs) is 8.2e-2 from the exact solution, Q2 (11 256 DOFs) 6.7e-3. GMSH
gives the same mesh on every call (checked by digest across processes,
GMSH 4.15), so the mesh is not stored.

Solvers. FGMRES(20) to an absolute residual of 1e-8 (one preconditioner
application per iteration), with:

- none;
- CSL-MG: one V-cycle of a two-level multigrid on the shifted operator
  ``Delta + k^2 + 2 i k`` (complex shifted Laplacian), damped Jacobi
  (``omega = 0.5``, one sweep before and after), the coarse level solved by
  a dense LU (``build_hierarchy_nested`` on the nested pair, ``MG``);
- RAS: ``Schwarz(Subdomains(parts), combine="restricted")``, Dirichlet local
  problems;
- ORAS: the impedance condition on the artificial boundaries
  (``transmission=complex_robin(0, -k)``), restricted (additive) and
  multiplicative;
- two levels, ORAS with a hybrid coarse correction: GDSW (``GDSWCoarse``,
  the interface classes extended discrete-harmonically) or the geometric
  space of the coarse level (``GeometricCoarse``, Q2 at ``2 h``, about 5.5
  nodes per wavelength, the nested prolongation).

The subdomains come from a recursive coordinate bisection of the cells
(``Subdomains(parts=...)`` on an unstructured mesh), one cell of overlap,
dense complex local inverses (``local_solver="complex_inverse"``). Two
decompositions: 16 subdomains at every k, and ``(k / 5)^2`` (4, 16, 64),
subdomains of a fixed size in wavelengths (about 1.4 across). Each Schwarz
is set up once (``freeze``), outside the solves.

Measured (CPU, FGMRES iterations to 1e-8; "> n": stopped unconverged at
the cap, 2 000 without preconditioner, 500 otherwise):

                            k = 10          k = 20     k = 40
    DOFs (coarse level)     2 832 (744)     11 256     40 392 (10 236)
                                            (2 884)
    subdomains              4       16      16         16       64
    none                    > 2000          > 2000     > 2000
    CSL-MG                  25              21         24
    RAS                     61      > 500   > 500      > 500    > 500
    ORAS                    18      45      51         55       132
    ORAS mult               8       22      25         28       61
    ORAS + GDSW             18      64      112        261      > 500
    ORAS + geometric        16      33      18         18       22

GDSW coarse functions: 8 and 96 (k = 10), 98 (k = 20), 96 and 500
(k = 40); the geometric space is the coarse level (744, 2 884, 10 236
DOFs).

Times at k = 40, in seconds (a machine shared with two other jobs: up to
1.5x from one run to the next): set-up (``freeze``, or the multigrid's
construction; the first Schwarz of a decomposition also compiles its local
problems), compilation (first solve less the second) and solve (the
second solve):

                           16 subdomains              64 subdomains
                         set-up  compile  solve     set-up  compile  solve
    none                    -     1.28     1.42
    CSL-MG                6.87    0.88     2.04
    RAS                   6.00    1.33     5.78      1.24    1.08     2.55
    ORAS                 10.80    0.11     0.72      4.80    0.01     0.39
    ORAS mult             4.47    1.63     1.42      0.77    0.74     1.09
    ORAS + GDSW           6.03    0.82     3.25      1.40    0.92     2.18
    ORAS + geometric     21.38    1.18     2.78     16.95    1.85     3.60

At k = 10 and 20 every solve takes less than 0.5 s, every set-up less than
1.3 s but the first ORAS of a decomposition (3.7 to 6.5 s, the compilation
of its local Robin problems). The whole script runs in about 4.5 minutes
(264 s), 5.1 GB at most.

Accuracy, against the exact solutions as Bessel series (``scipy.special``),
relative L2 error over the quadrature points of the solve mesh, of the ORAS
multiplicative solution (its residual 5e-9 to 8e-9): (a) the series of the
same problem (the impedance condition at ``|x| = 1``), the discretisation
error; (b) the scattering of the sound-soft cylinder in free space (Hankel
series), which adds the reflection of the first-order condition; (c) the
distance between the two series:

    k     (a) same problem   (b) free space   (c) (a) and (b) series
    10        7.0e-3             3.7e-2            3.8e-2
    20        6.7e-3             2.1e-2            2.2e-2
    40        1.2e-2             1.8e-2            1.5e-2

With ``SCIMBA_BACKEND=torch`` (``--quick``, k = 10, 4 subdomains) the
counts are the same (none > 2000, CSL-MG 25, RAS 61, ORAS 18, ORAS mult 8,
GDSW 18, geometric 16) and so are the errors; solves 0.3 to 0.7 s, 5 to
10 s without preconditioner, 25 s in all (18 s with JAX).

What it says:

- Without a preconditioner FGMRES(20) does not converge in 2 000
  iterations, and RAS (Dirichlet local problems, which carry no outgoing
  wave across the interfaces) stalls except on 4 subdomains at k = 10.
- ORAS works on the ragged subdomains of a coordinate bisection as on
  boxes. On 16 subdomains its count hardly moves with k (45, 51, 55 from
  k = 10 to 40), as on the square of
  ``solve_helmholtz_schwarz_oras_vs_shifted_laplacian.py``; with subdomains
  of a fixed size in wavelengths it grows with their number (18, 51, 132 on
  4, 16, 64): one level. The multiplicative sweep halves the counts.
- GDSW makes ORAS worse, more so as the subdomains get more numerous (261
  against 55 at k = 40 on 16 subdomains, unconverged on 64): its coarse
  functions are interface indicators extended by local Helmholtz solves,
  about 100 of them for a field 13 wavelengths across at k = 40, and they
  do not resolve the waves. RGDSW (``reduced=True``, checked separately on
  the same meshes) is no better: 160 and > 500 at k = 40.
- The geometric coarse space (the coarse level, 5.5 nodes per wavelength)
  makes the count independent of k and almost of the number of subdomains
  (16 to 33). The multigrid on the shifted operator, built on the same
  coarse level, is as flat (21 to 25). Both pay a dense LU of a coarse
  problem a quarter of the fine one: 10 236 DOFs at k = 40, 7 s of set-up
  for CSL-MG and 17 to 21 s for the geometric space, whose ``E = Z^T A Z``
  goes through the operator column by column (CSL-MG builds its coarse
  operator from element blocks), and 2 to 3.6 s per solve.
- At these sizes the one-level ORAS is the fastest once set up (0.4 to
  0.7 s at k = 40, for 55 to 132 iterations); the two-level methods buy a
  count independent of k with a coarse problem that grows like the fine
  one. A sparse or recursive coarse solve is what would make them pay at
  larger k.
- At 11 nodes per wavelength the Q2 discretisation error is 7e-3 at k = 10
  and 20, 1.2e-2 at k = 40 (the pollution error grows with k). Against free
  space, the reflection of the first-order condition dominates at low k
  (3.8e-2 at k = 10) and decreases as the circle gets larger in
  wavelengths (1.5e-2 at k = 40).

Figures: ``helmholtz_scattering_annulus_k<k>.png``, ``Re`` and ``|.|`` of
the total field at each k; ``helmholtz_scattering_annulus_partition.png``,
the subdomains of the ``(k / 5)^2`` decompositions on the solve meshes.

Run: ``python solve_helmholtz_scattering_annulus_schwarz.py`` (``--quick``:
k = 10 and 4 subdomains only, the check for ``SCIMBA_BACKEND=torch``).
Needs the optional ``mesh`` extra (gmsh) and scipy.
"""

# %%
import argparse
import functools
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation
from scipy import special

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    GeometricCoarse,
    PatchSet,
    Schwarz,
    Subdomains,
    complex_robin,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
    transfer_between_spaces,
)
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Sommerfeld

jax.config.update("jax_enable_x64", True)

WAVE_NUMBERS = (10.0, 20.0, 40.0)
INNER, OUTER = 0.25, 1.0
ORDER = 2
QUAD_ORDER = 2 * ORDER + 2
#: Nodes per wavelength on the solve mesh (Q2: two per cell).
NODES_PER_WAVELENGTH = 11
#: The decomposition kept at every k; the other one is (k / 5)^2.
FIXED_PARTS = 16
TOL = 1e-8
MAX_ITER = 500
MAX_ITER_NONE = 2000
KRYLOV = "fgmres:20"
HERE = Path(__file__).parent


class SoundSoftData:
    """The Dirichlet datum on the hole, ``-u_inc = (-cos k x, -sin k x)``.

    Equal by value: a new one per scheme would recompile the solve.

    Args:
        k: The wavenumber.
    """

    def __init__(self, k):
        self.k = float(k)

    def __eq__(self, other):
        return isinstance(other, SoundSoftData) and other.k == self.k

    def __hash__(self):
        return hash((SoundSoftData, self.k))

    def __call__(self, x):
        phase = self.k * x[0]
        return -scimba.xp.stack([scimba.xp.cos(phase), scimba.xp.sin(phase)])


def on_hole(points):
    return np.hypot(points[:, 0], points[:, 1]) < 0.5 * (INNER + OUTER)


def on_outer_circle(points):
    return ~on_hole(points)


def annulus_hierarchy(k):
    """GMSH at ``2 h``, every cell split into four: ``(coarse, solve mesh)``."""
    h = 2 * (2 * np.pi / k) / NODES_PER_WAVELENGTH
    macro = macro_mesh_from_loops(
        ExactCircle(0.0, 0.0, OUTER),
        holes=[ExactCircle(0.0, 0.0, INNER)],
        order=ORDER,
        mesh_size=2 * h,
    )
    coarse = UnstructuredMesh.from_macro_mesh(
        macro, UnitSquareTensorized(dim=2, order=QUAD_ORDER)
    )
    coarse.label_boundary("hole", on_hole)
    coarse.label_boundary("outer", on_outer_circle)
    # the fine level inherits the named sides
    return unstructured_mesh_hierarchy(coarse, n_levels=2)


def make_scheme(mesh, k, shift=0.0):
    """The scattering problem on ``mesh`` (``shift``: ``k^2 -> k^2 + i shift``)."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", HelmholtzWeakForm(dim=2, kappa=k**2, kappa_im=shift))
    model.add_boundary_condition("hole", Dirichlet(SoundSoftData(k)))
    model.add_boundary_condition("outer", Sommerfeld(k))
    variables = lagrange_space(
        mesh, ORDER, 2, basis_type="vec", dof_map=UnstructuredLagrangeDofMap
    )
    return EllipticFEscheme(model, variables)


def scaled_parts(k):
    """(k / 5)^2 subdomains: a fixed size in wavelengths."""
    return int(round((k / 5.0) ** 2))


def decompositions(k):
    """16 subdomains, and (k / 5)^2."""
    return sorted({FIXED_PARTS, scaled_parts(k)})


def krylov(preconditioner=None, max_iter=MAX_ITER):
    return LinearKrylov(
        tol=TOL,
        cg_solver=KRYLOV,
        preconditioner=preconditioner,
        max_iter_linear=max_iter,
    )


def run(mesh, k, solver):
    """``(count, first, warm, solved, report)``: the first solve compiles, the
    second one is the cost of the method."""
    timings = []
    for _ in range(2):
        start = time.perf_counter()
        solved, report = EllipticFEscheme.solve(
            make_scheme(mesh, k), solver=solver, return_report=True
        )
        scimba.block_until_ready(solved.variables.dofsl)
        timings.append(time.perf_counter() - start)
    count = int(report.n_linear)
    count = str(count) if bool(report.converged) else f"> {count}"
    return count, timings[0], timings[1], solved, report


def frozen(schwarz, scheme):
    """A Schwarz set up once, outside the solves, and the time it took.

    The whole preconditioner is waited for: the LU of a coarse space is
    dispatched asynchronously, and would otherwise land in the first solve.
    """
    start = time.perf_counter()
    preconditioner = schwarz.freeze(scheme)
    scimba.block_until_ready(preconditioner)
    return preconditioner, time.perf_counter() - start


def coarse_dimension(preconditioner):
    """The coarse DOFs of a two-level Schwarz, or ``"-"``."""
    coarse = getattr(preconditioner, "coarse", None)
    if coarse is None:
        return "-"
    if coarse.sizes is not None:
        return str(coarse.sizes[1])
    return str(int(np.prod(coarse.coarse_shape)))


def methods(rule, k, geometric):
    """``label -> Schwarz`` on one decomposition."""
    impedance = dict(transmission=complex_robin(0.0, -k))
    # the local blocks are complex matrices in real form: their inverses
    # kept as (Re, Im) halves
    dense = dict(local_solver="complex_inverse")
    return {
        "RAS": Schwarz(rule, combine="restricted", **dense),
        "ORAS": Schwarz(rule, combine="restricted", **impedance, **dense),
        "ORAS mult": Schwarz(rule, combine="multiplicative", **impedance, **dense),
        "ORAS + GDSW": Schwarz(
            rule, combine="restricted", coarse=GDSWCoarse(rule), **impedance, **dense
        ),
        "ORAS + geometric": Schwarz(
            rule, combine="restricted", coarse=geometric, **impedance, **dense
        ),
    }


# %% The exact solutions, as Bessel series
def scattered_field(points, k, impedance=True):
    """``u_s`` at ``points`` (complex), mode by mode in ``exp(i n theta)``.

    ``u_inc = sum_n i^n J_n(k r) exp(i n theta)``. With ``impedance`` the
    mode of the annulus problem, ``J_n(k r) Z_Y - Y_n(k r) Z_J`` with
    ``Z = k^-1 d_r - i`` at ``r = 1`` (it satisfies the impedance
    condition there), scaled to ``-i^n J_n(k a)`` at ``r = a``; otherwise
    the outgoing ``H_n(k r)`` of free space. Modes up to ``k a + 30``: the
    coefficient ``J_n(k a)`` is below 1e-16 past ``k a + 25`` or so.

    Args:
        points: ``(N, 2)``.
        k: The wavenumber.
        impedance: The annulus problem (True) or free space (False).

    Returns:
        ``(N,)`` complex.
    """
    x = np.asarray(points, dtype=float).reshape(-1, 2)
    r = np.hypot(x[:, 0], x[:, 1])[:, None]
    theta = np.arctan2(x[:, 1], x[:, 0])[:, None]
    top = int(k * INNER) + 30
    n = np.arange(-top, top + 1)
    if impedance:
        z_j = special.jvp(n, k * OUTER) - 1j * special.jv(n, k * OUTER)
        z_y = special.yvp(n, k * OUTER) - 1j * special.yv(n, k * OUTER)
        mode = special.jv(n, k * r) * z_y - special.yv(n, k * r) * z_j
        at_hole = special.jv(n, k * INNER) * z_y - special.yv(n, k * INNER) * z_j
    else:
        mode = special.hankel1(n, k * r)
        at_hole = special.hankel1(n, k * INNER)
    weight = -(1j**n) * special.jv(n, k * INNER) / at_hole
    return np.sum(weight * mode * np.exp(1j * n * theta), axis=1)


def quadrature_values(solved):
    """``(weights, points, u_s)`` at the quadrature points of the solve mesh."""
    variables = solved.variables
    weights, points = variables.mesh.evaluate_mesh_weights_points()
    values = scimba.to_numpy(variables.evaluate_quad(points)).reshape(-1, 2)
    return (
        scimba.to_numpy(weights).reshape(-1),
        scimba.to_numpy(points).reshape(-1, 2),
        values[:, 0] + 1j * values[:, 1],
    )


def relative_l2(weights, approximation, exact):
    return float(
        np.sqrt(
            np.sum(weights * np.abs(approximation - exact) ** 2)
            / np.sum(weights * np.abs(exact) ** 2)
        )
    )


# %% Figures
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
HOLE = "#e1e0d9"
#: Categorical slots in their fixed order, one per subdomain colour.
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
#: Blue <-> red around a gray midpoint (Re u), and the blue ramp (|u|).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red",
    ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f2a3a2", "#e34948", "#8f1d1d"],
)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)
#: The boundary nodes of a Q2 cell (tensor order), in turn.
Q2_LOOP = [0, 1, 2, 5, 8, 7, 6, 3]


def _frame(ax, title):
    for radius, face in ((OUTER, "none"), (INNER, HOLE)):
        ax.add_patch(plt.Circle((0.0, 0.0), radius, fc=face, ec=INK_MUTED, lw=0.8))
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, color=INK)


def save_field(points, total, k, n_dofs):
    """``Re`` and ``|.|`` of the total field, at the quadrature points."""
    triangulation = Triangulation(points[:, 0], points[:, 1])
    centres = points[triangulation.triangles].mean(axis=1)
    # Delaunay fills the hole: drop the triangles whose centre lies in it
    triangulation.set_mask(np.hypot(centres[:, 0], centres[:, 1]) < INNER)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), constrained_layout=True)
    bound = np.abs(total.real).max()
    panels = (
        (axes[0], total.real, DIVERGING, (-bound, bound), r"$\mathrm{Re}\,u$"),
        (axes[1], np.abs(total), SEQUENTIAL, (0.0, np.abs(total).max()), r"$|u|$"),
    )
    for ax, values, cmap, (low, high), name in panels:
        image = ax.tripcolor(
            triangulation, values, shading="gouraud", cmap=cmap, vmin=low, vmax=high
        )
        _frame(ax, f"{name}, total field, $k = {k:g}$ ({n_dofs} DOFs, Q2)")
        bar = plt.colorbar(image, ax=ax, shrink=0.8)
        bar.ax.tick_params(labelsize=8, colors=INK_SECONDARY)
        bar.outline.set_edgecolor(INK_MUTED)
    path = HERE / f"helmholtz_scattering_annulus_k{k:g}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_partitions(cases):
    """The subdomains of each ``(k, parts, scheme)``, coloured so that two
    touching subdomains differ (the colouring of their non-overlapping
    patches), numbered at their centres."""
    fig, axes = plt.subplots(
        1, len(cases), figsize=(4.2 * len(cases), 4.4), constrained_layout=True
    )
    for ax, (k, parts, scheme) in zip(np.atleast_1d(axes), cases):
        mesh = scheme.variables.mesh
        nodes, cells = np.asarray(mesh.nodes), np.asarray(mesh.cells)
        seeds = Subdomains(parts=parts, overlap=0)
        owner = np.empty(len(cells), dtype=int)
        for index, seed in enumerate(seeds.seeds(scheme)):
            owner[seed] = index
        n_dofs = int(scimba.xp.size(scheme.variables.dofsl))
        colours = PatchSet(seeds(scheme), n_dofs, cover=False).colours
        faces = [SLOTS[colours[s] % len(SLOTS)] for s in owner]
        ax.add_collection(
            PolyCollection(
                nodes[cells[:, Q2_LOOP]], facecolors=faces, edgecolors="w", lw=0.15
            )
        )
        for index in range(parts):
            centre = nodes[cells[owner == index]].reshape(-1, 2).mean(axis=0)
            ax.text(*centre, str(index), fontsize=6, ha="center", va="center")
        _frame(ax, f"$k = {k:g}$: {parts} subdomains, {len(cells)} cells")
    path = HERE / "helmholtz_scattering_annulus_partition.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick", action="store_true", help="k = 10 and 4 subdomains only"
    )
    quick = parser.parse_args().quick
    wave_numbers = WAVE_NUMBERS[:1] if quick else WAVE_NUMBERS
    print(f"backend {scimba.get_backend()}, {KRYLOV} to {TOL:g}")
    start_all = time.perf_counter()
    partitions = []
    for k in wave_numbers:
        hierarchy = annulus_hierarchy(k)
        coarse_mesh, mesh = hierarchy.levels
        scheme = make_scheme(mesh, k)
        n_dofs = int(scimba.xp.size(scheme.variables.dofsl))
        print(
            f"\nk = {k:g}: {mesh.n_cells_total} cells, {n_dofs} DOFs "
            f"(coarse level {coarse_mesh.n_cells_total} cells)"
        )
        print(
            f"  {'':<24} {'iterations':>10} {'coarse':>7} {'setup':>8} "
            f"{'compile':>8} {'solve':>8}"
        )

        def report(label, solver, setup=0.0, coarse="-"):
            count, first, warm, solved, outcome = run(mesh, k, solver)
            # compile: the first call less the second (same shapes, same
            # executable); solve: the second call
            print(
                f"  {label:<24} {count:>10} {coarse:>7} {setup:7.2f}s "
                f"{max(first - warm, 0):7.2f}s {warm:7.2f}s",
                flush=True,
            )
            return solved, outcome

        report("none", krylov(max_iter=MAX_ITER_NONE))
        start = time.perf_counter()
        multigrid = MG(
            build_hierarchy_nested(
                functools.partial(make_scheme, k=k, shift=2 * k), hierarchy
            ),
            DampedJacobiSmoother(0.5),
            nu_pre=1,
            nu_post=1,
            # the cycle smooths the shifted operator, not the Krylov's one
            own_operator=True,
        )
        report("CSL-MG", krylov(multigrid), time.perf_counter() - start)
        del multigrid
        coarse_space = make_scheme(coarse_mesh, k).variables
        geometric = GeometricCoarse(
            coarse_space,
            transfer=transfer_between_spaces(
                coarse_space, scheme.variables, hierarchy.children_of(0)
            ),
        )
        parts_list = (4,) if quick else decompositions(k)
        for parts in parts_list:
            rule = Subdomains(parts=parts, overlap=1)
            for label, schwarz in methods(rule, k, geometric).items():
                preconditioner, setup = frozen(schwarz, scheme)
                solved, outcome = report(
                    f"{label} {parts}",
                    krylov(preconditioner),
                    setup,
                    coarse_dimension(preconditioner),
                )
                if label == "ORAS mult":
                    # converged at every k and decomposition
                    reference, residual = solved, float(outcome.residual)
                del preconditioner
        partitions.append((k, scaled_parts(k), scheme))

        weights, points, u_s = quadrature_values(reference)
        series = [scattered_field(points, k, impedance) for impedance in (True, False)]
        print(
            f"  ORAS mult solution: residual {residual:.1e}, relative L2 error "
            f"{relative_l2(weights, u_s, series[0]):.2e} (impedance series), "
            f"{relative_l2(weights, u_s, series[1]):.2e} (free space); the "
            f"two series differ by {relative_l2(weights, series[0], series[1]):.2e}"
        )
        total = np.exp(1j * k * points[:, 0]) + u_s
        print(f"  saved {save_field(points, total, k, n_dofs).name}")
    print(f"  saved {save_partitions(partitions).name}")
    print(f"\ntotal {time.perf_counter() - start_all:.0f} s")
