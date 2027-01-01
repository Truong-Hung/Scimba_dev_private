"""Maxwell scattering at k0 = 10 pi: optimised Schwarz against the shifted-Laplacian multigrid.

The two cases of ``scattering_pec_disk_mg.py`` and ``scattering_l_shape_mg.py``
(Fure, Pernet, Sirdey and Tordeux 2020, section 4.2.2): time-harmonic Maxwell
in 2D, ``curl curl E - k0^2 E = 0`` outside a perfectly conducting disk or L,
the first-order absorbing condition ``i k0 Y n x (E x n) - n x curl E = h`` on
the square, ``E = E_re + i E_im`` one Nedelec_2 space holding two fields, the
same graded gmsh meshes (1/20 next to the obstacle, 1/10 next to the
square, refined 1-to-4 twice). Solved to 1e-8 with:

- the examples' preconditioner: one V-cycle of a geometric multigrid on the
  shifted operator ``k0^2 -> k0^2 (1 + 0.5 i)`` (Hiptmair smoother,
  Galerkin coarse levels), FGMRES(50);
- ORAS: ``Schwarz(Subdomains(parts=n), transmission=complex_robin(0, k0),
  trace="tangential", local_solver="complex_inverse")``, subdomains by
  coordinate bisection of the unstructured mesh, one cell of overlap, the
  transmission the absorbing condition itself (``i k0 Y (E_t, w_t)`` with
  ``Y = -1``: ``complex_robin(0, +k0)`` on the tangential trace; with the
  opposite sign the local problems are not absorbing and nothing
  converges), the local blocks inverted as complex matrices; additive
  (restricted) with FGMRES(50), multiplicative with BiCGStab. One level,
  and, with ``TWO_LEVEL=1``, one two-level row: the coarse space ``GeometricCoarse`` on the
  multigrid's middle level (11 604 DOFs, the coarsest that resolves the
  wave), the hybrid correction ``Q + (I - Q A) M^-1 (I - A Q)``.

Measured (CPU; set-up: the multigrid's hierarchy and smoother, or the
Schwarz ``freeze``; solve: the second solve, compiled):

    case            preconditioner        iterations   set-up    solve
    disk, 45 960    multigrid (current)       558       9.4 s     9.1 s
                    ORAS 16, additive       > 1500
                    ORAS 8, additive            76      24.7 s     1.5 s
                    ORAS mult 8                 15      19.2 s     2.2 s
                    ORAS mult 32                51      11.2 s     4.4 s
                    ORAS mult 32 + coarse       29       5.1 s     9.1 s
    L, 69 696       multigrid (current)       568      15.2 s    18.9 s
                    ORAS 16, additive       > 1500
                    ORAS mult 16                37      19.8 s     5.2 s
                    ORAS mult 32                89      14.4 s     9.6 s
                    ORAS mult 64               785      10.7 s    62.9 s

(set-ups measured with two other jobs on the machine: within 2x of a quiet
one; the counts do not move.) The ORAS solutions agree with the multigrid's to 2.4e-11 (the error against
the Mie series, 3.3e-2 with the paper's condition, is in
``scattering_pec_disk_mg.py``).

What it says:

- The multiplicative ORAS sweep with the absorbing transmission solves both
  scatterings in 15 to 90 iterations against about 560 for the multigrid;
  the solve is 2 to 4 times shorter with 8 to 32 subdomains, the set-up
  comparable (dense local inverses).
- The additive (restricted) ORAS barely reduces the residual beyond 8
  subdomains (one level, a strongly indefinite operator with the gradients'
  large kernel); the sweep, which carries the waves across the subdomains
  one colour after the other, is what makes the decomposition work.
- One level: the count grows with the number of subdomains (64 on the L:
  785). Few large subdomains cost set-up (dense local inverses of a few
  thousand DOFs), many small ones iterations.
- The multigrid's coarsest level does not resolve the wave (``k0 h`` up to
  12); its shift is what makes it usable, at the price of the 560
  iterations.
- Two levels: a coarse space that resolves the wave halves the sweep's
  iterations at 32 subdomains (51 -> 29), but it is a dense LU of 11 604
  unknowns applied twice per iteration, so the solve is longer (9.1 s
  against 4.4 s). On the coarsest level (2 958 DOFs, not resolving) it is
  worse than one level (63). It does not rescue the additive ORAS, and the
  spectral coarse spaces do not apply to curl-curl (GenEO's right-hand
  matrix is indefinite; H_k-GenEO's negative eigenvectors are the
  gradients of the overlap): see the Schwarz NOTES.md.

Memory: the set-up of a Schwarz row handles ``chunk`` patches at a time. By
default the chunk holds a quarter of the available memory over 4 (transients)
in real bytes of local blocks, between 512 MB and 2 GB;
``SCIMBA_SCHWARZ_CHUNK_MB=256`` fixes the
budget, ``Schwarz(chunk=n)`` the number of patches. A bigger chunk saves a few
seconds of set-up and costs memory (the 8-subdomain rows of the reduced case,
``K0_FACTOR=0.5``: 14.3 s and 3.1 GB at one patch per chunk, 11.5 s and
4.9 GB at four, above 6 GB with all eight). When the memory is short, use more
subdomains with a coarse space (``TWO_LEVEL=1``) rather than a bigger chunk.

Run: ``python scattering_schwarz_vs_mg.py [disk | l]`` (both by default).
Needs the optional ``mesh`` extra (gmsh).
"""

# %%
import copy
import gc
import os
import resource
import sys
import time

import jax
import numpy as np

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
from scimba_jax.linear_approximation.solvers.schwarz import (
    GeometricCoarse,
    Schwarz,
    Subdomains,
    complex_robin,
)
from scimba_jax.linear_approximation.solvers.smoothers import HiptmairSmoother
from scimba_jax.linear_approximation.transfer import ComposedTransfer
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
from scimba_jax.utils.memory import release_freed_memory

jax.config.update("jax_enable_x64", True)

#: K0_FACTOR=0.5 halves the frequency and doubles the mesh sizes (same k0 h,
#: about half the DOFs): a cheap version of the case.
K0_FACTOR = float(os.environ.get("K0_FACTOR", "1"))
K0 = 10 * np.pi * K0_FACTOR
H_OBS, H_EXT = 1 / 20 / K0_FACTOR, 1 / 10 / K0_FACTOR  # the examples' finest sizes
ORDER = 2  # Nedelec_ORDER, Hiptmair's potential Q_{ORDER+1}
N_LEVELS = 3
SHIFT = 0.5  # k0^2 -> k0^2 (1 + i SHIFT) in the multigrid
TOL = 1e-8
SQUARE = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
RADIUS = 0.4
L_SHAPE = np.array(
    [[-0.5, -0.5], [0.5, -0.5], [0.5, -0.3], [-0.3, -0.3], [-0.3, 0.5], [-0.5, 0.5]]
)
L_ARMS = [((-0.5, -0.3), (-0.5, 0.5)), ((-0.5, 0.5), (-0.5, -0.3))]
#: Schwarz variants per case: (label, combine, subdomains, Krylov method,
#: multigrid level of the coarse space or None)
SCHWARZ = {
    "disk": [
        ("ORAS 16, additive", "restricted", 16, "fgmres:50", None),
        ("ORAS 8, additive", "restricted", 8, "fgmres:50", None),
        ("ORAS mult 8", "multiplicative", 8, "bicgstab", None),
        ("ORAS mult 32", "multiplicative", 32, "bicgstab", None),
    ],
    "l": [
        ("ORAS 16, additive", "restricted", 16, "fgmres:50", None),
        ("ORAS mult 16", "multiplicative", 16, "bicgstab", None),
        ("ORAS mult 32", "multiplicative", 32, "bicgstab", None),
        ("ORAS mult 64", "multiplicative", 64, "bicgstab", None),
    ],
}
#: The two-level row (about 15 s and 1 to 2 GB more): TWO_LEVEL=1 adds it.
if os.environ.get("TWO_LEVEL", "0") != "0":
    SCHWARZ["disk"].append(
        ("ORAS mult 32 + coarse", "multiplicative", 32, "bicgstab", 1)
    )


def distance_to_obstacle(case, x, y):
    if case == "disk":
        return max(np.hypot(x, y) - RADIUS, 0.0)
    return min(
        np.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))
        for (x0, x1), (y0, y1) in L_ARMS
    )


def zero(x):
    return scimba.xp.zeros(4)  # (E_re, E_im)


def nedelec(y, i, m):
    return local_nedelec_basis(y, i, m, order=ORDER, out_dim=2)


def nedelec_logical(y, i, m):
    return local_nedelec_basis_by_logical(y, i, m, order=ORDER, out_dim=2)


def potential(mesh):
    """Hiptmair's potential space: Q_{ORDER+1}, whose gradients lie in Nedelec_ORDER."""
    return lagrange_space(mesh, ORDER + 1, dof_map=UnstructuredNodalDofMap)


def setup_case(case):
    """The meshes, the multigrid of the examples, and the unshifted fine scheme."""
    incident = PlaneWave(K0, (1.0, 0.0) if case == "disk" else (-1.0, -1.0))
    if case == "disk":

        def on_obstacle(p):
            return np.hypot(p[:, 0], p[:, 1]) < 0.7

        holes = [ExactCircle(0.0, 0.0, RADIUS)]
    else:

        def on_obstacle(p):
            return np.abs(p).max(axis=1) < 0.9

        holes = [L_SHAPE]

    def mesh_size(x, y):
        to_obstacle = distance_to_obstacle(case, x, y)
        to_square = max(1.0 - max(abs(x), abs(y)), 0.0)
        t = to_obstacle / max(to_obstacle + to_square, 1e-12)
        return 2 ** (N_LEVELS - 1) * (H_OBS + (H_EXT - H_OBS) * t)

    def model(shift):
        pde = AbstractPhysicalWeakModel(dim=2)
        pde.add_weak_form("main", MaxwellWeakForm(K0, shift=shift))
        pde.add_boundary_condition("obstacle", Dirichlet(zero))
        pde.add_boundary_condition("outer", MaxwellImpedance(K0, incident=incident))
        return pde

    def shifted_scheme(level_macro):
        mesh = UnstructuredMesh.from_macro_mesh(
            level_macro, UnitSquareTensorized(dim=2, order=2 * ORDER + 4)
        )
        mesh.label_boundary("obstacle", on_obstacle)
        mesh.label_boundary("outer", lambda p: ~on_obstacle(p))
        layout = nedelec_dof_layout(ORDER)
        basis = AnalyticBasis(
            nb_basis=layout.nb_local_dofs(2),
            out_dim=2,
            mesh=mesh,
            basis_type="field",
            local_basis=nedelec,
            local_basis_by_logical=nedelec_logical,
            dof_layout=layout,
        )
        variables = VariablesVectorElement(
            basis=basis, nb_variables=2, n_fields=2, dof_map=UnstructuredFaceDofMap
        )
        return EllipticFEscheme(model(SHIFT), variables)

    start = time.perf_counter()
    macro = macro_mesh_from_loops(
        SQUARE, holes=holes, order=2, mesh_size=mesh_size, smooth=False
    )
    hierarchy = build_hierarchy_nested(
        shifted_scheme, mesh_hierarchy(macro, n_levels=N_LEVELS)
    )
    multigrid = MG(
        hierarchy,
        HiptmairSmoother(potential, omega=0.35, omega_aux=1.0),
        nu_pre=2,
        nu_post=2,
        own_operator=True,
    )
    setup = time.perf_counter() - start
    fine = copy.copy(hierarchy.levels[-1].scheme)
    fine.pde = model(0.0)
    return fine, multigrid, setup


def run(scheme, solver):
    """``(count, converged, solve seconds, dofs)``: the second (compiled) solve."""
    for _ in range(2):
        start = time.perf_counter()
        dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
        scimba.block_until_ready(dofs)
        seconds = time.perf_counter() - start
    return int(report.n_linear), bool(report.converged), seconds, np.asarray(dofs)


def release():
    """Give the memory freed by a row back to the system.

    Called between the rows: the dense local inverses of a row are released
    before the next one is set up, so the peak of the run is the largest row,
    not their accumulation. The compiled programs are kept (clearing them
    made the next row compile again: 10 s more over the run).
    """
    gc.collect()
    release_freed_memory()


def selected_rows(case):
    """The indices to run (0 is the multigrid): ``ROWS=0,3`` selects some."""
    everything = list(range(len(SCHWARZ[case]) + 1))
    wanted = os.environ.get("ROWS")
    if not wanted:
        return everything
    return [i for i in everything if str(i) in wanted.split(",")]


if __name__ == "__main__":
    for case in sys.argv[1:] or ("disk", "l"):
        rows = selected_rows(case)
        scheme, multigrid, mg_setup = setup_case(case)
        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        print(f"\n{case}: {n_dofs} DOFs")
        print(f"  {'':<24} {'iterations':>10} {'set-up':>8} {'solve':>8}")
        reference = None
        if 0 in rows:
            solver = LinearKrylov(
                tol=TOL,
                cg_solver="fgmres:50",
                preconditioner=multigrid,
                max_iter_linear=1500,
            )
            count, converged, seconds, reference = run(scheme, solver)
            print(
                f"  {'multigrid (current)':<24} {count:>10} {mg_setup:7.1f}s {seconds:7.1f}s",
                flush=True,
            )
            del solver
        hierarchy = multigrid.hierarchy
        # the hierarchy is only read by a coarse space: dropped otherwise
        if not any(SCHWARZ[case][i - 1][4] is not None for i in rows if i > 0):
            del multigrid, hierarchy
            hierarchy = None
        release()
        for i in rows:
            if i == 0:
                continue
            label, combine, parts, krylov, level = SCHWARZ[case][i - 1]
            start = time.perf_counter()
            # the coarse space: a level of the multigrid's hierarchy, and the
            # product of the transfers from it to the fine level
            coarse = (
                None
                if level is None
                else GeometricCoarse(
                    hierarchy.levels[level].scheme,
                    transfer=ComposedTransfer(hierarchy.transfers[level:]),
                )
            )
            preconditioner = Schwarz(
                Subdomains(parts=parts, overlap=1),
                combine=combine,
                transmission=complex_robin(0.0, K0),
                trace="tangential",
                local_solver="complex_inverse",
                coarse=coarse,
            ).freeze(scheme)
            setup = time.perf_counter() - start
            solver = LinearKrylov(
                tol=TOL,
                cg_solver=krylov,
                preconditioner=preconditioner,
                max_iter_linear=1500,
            )
            count, converged, seconds, dofs = run(scheme, solver)
            gap = (
                f"|x - x_MG| / |x_MG| = {np.linalg.norm(dofs - reference) / np.linalg.norm(reference):.1e}"
                if reference is not None
                else ""
            )
            shown = str(count) if converged else f"> {count}"
            print(
                f"  {label:<24} {shown:>10} {setup:7.1f}s {seconds:7.1f}s   {gap}",
                flush=True,
            )
            del preconditioner, solver, coarse, dofs
            release()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak /= 1 if sys.platform == "darwin" else 1024  # bytes / KiB
        print(f"  peak resident set size {peak / 2**30:.1f} GB", flush=True)
