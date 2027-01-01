"""High-contrast diffusion: one-level Schwarz, geometric and GenEO coarse spaces.

    -div(kappa grad u) = f   in (0, 1)^2,   u = 0 on the boundary,

``f = sin(13 x) cos(7 y) + x``, Q1 on 32 x 32 cells (1 089 DOFs). ``kappa``
is 1, and equals the contrast in six channels two cells wide (four
horizontal, two vertical) that cross the interfaces of a 4 x 4
decomposition and stop two cells away from the walls: the bench of
``tests/test_jax/linear_approximation/test_schwarz.py``. CG to 1e-8 with
each preconditioner:

- none;
- one level: ``Schwarz(Subdomains(parts=(4, 4), overlap=1),
  combine="additive")``, additive Schwarz with Dirichlet local problems on
  boxes of 8 x 8 cells grown by one cell;
- geometric: the same with ``coarse=GeometricCoarse(...)``, Q1 on 4 x 4
  cells (one coarse cell per subdomain, 25 coarse DOFs), hybrid;
- GenEO: the same with ``coarse=GenEOCoarse(..., nev=12, tau=0.5)``,
  hybrid: on each subdomain the eigenvectors of
  ``A_i^N v = lambda D_i A_i D_i v`` with ``lambda < 0.5``, at most 12
  (``A_i^N`` the Neumann problem of the subdomain's cells, ``A_i`` the
  Dirichlet one, ``D_i`` the partition of unity).

Each Schwarz is set up once per contrast (``freeze``), outside the solves.
The contrast is an array, a leaf of the scheme: the four contrasts share the
compiled assembly, set-up and solve of each method.

Measured (CPU, CG iterations to 1e-8; in parentheses the coarse dimension:
the coarse DOFs of the geometric space, the GenEO eigenvectors kept below
``tau`` over the 16 subdomains):

    contrast   none   one level   geometric      GenEO
    1            60       22       16 (25)      18 (16)
    1e2         285       36       25 (25)      18 (80)
    1e4         979       43       28 (25)      18 (103)
    1e6        1728       48       28 (25)      20 (103)

Times, in ms: set-up (``freeze``), compilation (first solve less a warm one)
and solve (the best of two warm solves):

    contrast   method      set-up   compile   solve
    1          none           -       297       3.2
               one level    212       147       4.0
               geometric    125       194       3.8
               GenEO        563       193       4.6
    1e6        none           -         0      17.8
               one level      5         0       4.4
               geometric      4         1       4.2
               GenEO         24         1       4.7

At contrast 1 the set-ups compile (GenEO its local Neumann problems; its
eigenproblems run in LAPACK, the ``nev`` smallest pairs only) and the first
one assembles the element matrices; the other contrasts reuse all of it. The whole script runs in
about 5 s.

With ``SCIMBA_BACKEND=torch`` the Schwarz counts and the GenEO dimensions
are the same, except GenEO at contrast 1e6 (20); CG alone takes 980 and
1657 iterations at 1e4 and 1e6 (rounding, at condition numbers this
large). Set-up 10 - 50 ms, solves 15 - 35 ms, 300 ms for CG alone at 1e6.

What it says:

- CG alone needs 29 times more iterations at contrast 1e6 than at 1.
- The one-level additive Schwarz removes most of that growth, but its count
  still doubles (22 to 48).
- The geometric coarse space lowers every count and stays sensitive to the
  contrast: 16 to 28 (+75 %). The slow modes are nearly constant along each
  channel, and a Q1 function on 4 x 4 coarse cells cannot represent them:
  the channels are thinner than a coarse cell and cross the subdomains.
- GenEO is robust: 18 to 20. At contrast 1 it keeps one vector per
  subdomain (the constant of the four floating ones, a smooth mode of the
  others), 16 in all, and needs 18 iterations where the geometric space
  needs 16 with 25 coarse DOFs. From contrast 1e2 on it adds the channel
  modes, one small eigenvalue per channel piece in a subdomain (below 1e-4
  at 1e6, then a gap): 80 vectors at 1e2, 103 at 1e4 and 1e6 (1 to 10 per
  subdomain).
- Once compiled, the GenEO set-up costs about 5 times the others (16
  generalized eigenproblems of 117 slots), and a GenEO solve as much as a
  geometric one for fewer iterations (``Z`` stored by subdomain blocks, 16 x
  117 x 12). At this size every solve is a few ms; the iteration count is the
  measure that carries over to larger problems.

Figure: ``high_contrast_schwarz_coarse_spaces.png``, the coefficient at
contrast 1e6 with the 4 x 4 subdomains, and the CG iterations against the
contrast.

Run: ``python solve_high_contrast_schwarz_coarse_spaces.py`` (``--quick``:
contrasts 1 and 1e6 only, no figure).
"""

# %%
import argparse
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    GenEOCoarse,
    GeometricCoarse,
    Schwarz,
    Subdomains,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)

N_CELLS = 32
H = 1.0 / N_CELLS
#: The decomposition: 4 x 4 boxes of 8 x 8 cells, grown by one cell.
SUBDOMAINS = Subdomains(parts=(4, 4), overlap=1)
#: Cells per side of the geometric coarse space: one coarse cell per subdomain.
COARSE_CELLS = 4
#: Lower edges of the channels, in cells: horizontal (in y), vertical (in x).
HORIZONTAL = (5, 13, 21, 27)
VERTICAL = (9, 19)
GENEO_NEV = 12
GENEO_TAU = 0.5
CONTRASTS = (1.0, 1e2, 1e4, 1e6)
TOL = 1e-8
MAX_ITER = 500
#: CG alone needs 1 728 iterations at contrast 1e6.
MAX_ITER_NONE = 3000
HERE = Path(__file__).parent


class Channels(ScimbaPytree):
    """The diffusion ``kappa(x) I``: 1, and ``contrast`` in the channels.

    A channel covers ``(c - h / 2, c + 3 h / 2)`` across its direction, ``c``
    the lower edge of a cell, and stops two cells away from the walls. The
    contrast is an array, a leaf of the scheme: the contrasts share the
    compiled assembly and solves.

    Args:
        contrast: The value of ``kappa`` in the channels.
    """

    def __init__(self, contrast):
        self.contrast = scimba.xp.asarray(float(contrast))

    def kappa(self, x):
        """The scalar coefficient at ``x`` (``x[0]``, ``x[1]`` may be batches).

        Args:
            x: The point.

        Returns:
            ``kappa(x)``.
        """

        def band(t, cell):
            c = cell * H
            return (t > c - H / 2 - 1e-12) & (t < c + 1.5 * H)

        inside_x = (x[0] > 2 * H) & (x[0] < 1 - 2 * H)
        inside_y = (x[1] > 2 * H) & (x[1] < 1 - 2 * H)
        horizontal = band(x[1], HORIZONTAL[0])
        for cell in HORIZONTAL[1:]:
            horizontal = horizontal | band(x[1], cell)
        vertical = band(x[0], VERTICAL[0])
        for cell in VERTICAL[1:]:
            vertical = vertical | band(x[0], cell)
        on = (horizontal & inside_x) | (vertical & inside_y)
        return 1.0 + (self.contrast - 1.0) * on

    def __call__(self, x):
        return self.kappa(x) * scimba.xp.eye(2)


# Module-level functions: part of the compile key (a fresh closure per scheme
# would recompile the solve).
def rough_source(x):
    return scimba.xp.sin(13 * x[0]) * scimba.xp.cos(7 * x[1]) + x[0]


def zero(x):
    return scimba.xp.zeros(1)


def q1_space(n):
    """The Q1 space on ``n x n`` cells of the unit square."""
    mesh = cartesian_mesh((n, n), quad_order=3)
    return lagrange_space(mesh, 1, by_logical=False, value_equal=True)


def make_scheme(contrast):
    """The channel problem at one contrast."""
    pde = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(dim=2, A=Channels(contrast), f=rough_source), dirichlet=zero
    )
    return EllipticFEscheme(pde, q1_space(N_CELLS))


def preconditioners():
    """``label -> Schwarz`` (None: CG alone)."""
    return {
        "none": None,
        "one level": Schwarz(SUBDOMAINS, combine="additive"),
        "geometric": Schwarz(
            SUBDOMAINS,
            combine="additive",
            coarse=GeometricCoarse(q1_space(COARSE_CELLS)),
        ),
        "GenEO": Schwarz(
            SUBDOMAINS,
            combine="additive",
            coarse=GenEOCoarse(SUBDOMAINS, nev=GENEO_NEV, tau=GENEO_TAU),
        ),
    }


def frozen(schwarz, scheme):
    """A Schwarz set up once, outside the solves, and the time it took."""
    start = time.perf_counter()
    preconditioner = schwarz.freeze(scheme)
    # the whole preconditioner: the coarse LU is asynchronous too
    scimba.block_until_ready(preconditioner)
    return preconditioner, time.perf_counter() - start


def coarse_dimension(preconditioner):
    """The coarse DOFs of a geometric space, the GenEO vectors kept below
    ``tau``, or ``"-"`` (one level, none)."""
    coarse = getattr(preconditioner, "coarse", None)
    if coarse is None:
        return "-"
    if coarse.eigenvalues is not None:
        # GenEO: the columns above tau are zeroed (E is regularised there)
        return str(int(np.sum(np.asarray(coarse.eigenvalues) < GENEO_TAU)))
    return str(int(np.prod(coarse.coarse_shape)))


def run(contrast, preconditioner, repeats=3):
    """``(iterations, converged, first, warm)``: the first solve compiles, the
    best of the following ones is the cost of the method (a solve takes a few
    ms here, the minimum filters the noise of a shared machine)."""
    max_iter = MAX_ITER_NONE if preconditioner is None else MAX_ITER
    solver = LinearKrylov(
        tol=TOL, preconditioner=preconditioner, max_iter_linear=max_iter
    )
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        solved, report = EllipticFEscheme.solve(
            make_scheme(contrast), solver=solver, return_report=True
        )
        scimba.block_until_ready(solved.variables.dofsl)
        timings.append(time.perf_counter() - start)
    return int(report.n_linear), bool(report.converged), timings[0], min(timings[1:])


INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
#: Categorical slots 1 to 3 of the reference palette, one per method.
SERIES = {"one level": "#2a78d6", "geometric": "#eb6834", "GenEO": "#1baf7a"}
#: The sequential blue ramp (steps 100 to 650) for log10(kappa).
BLUES = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281")


def save_figure(counts):
    """The coefficient at the largest contrast with the subdomains, and the
    iterations against the contrast."""
    from matplotlib.colors import LinearSegmentedColormap

    contrast = max(CONTRASTS)
    n = 8 * N_CELLS
    grid = (np.arange(n) + 0.5) / n
    xx, yy = np.meshgrid(grid, grid)
    points = scimba.xp.asarray(np.stack([xx.ravel(), yy.ravel()]))
    kappa = np.asarray(Channels(contrast).kappa(points)).reshape(xx.shape)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.9), constrained_layout=True)
    image = left.imshow(
        np.log10(kappa),
        origin="lower",
        extent=(0.0, 1.0, 0.0, 1.0),
        cmap=LinearSegmentedColormap.from_list("blues", BLUES),
        vmin=0.0,
        vmax=np.log10(contrast),
        interpolation="nearest",
    )
    for edge in (0.25, 0.5, 0.75):
        left.axvline(edge, color=INK, lw=1.0, ls=(0, (4, 3)))
        left.axhline(edge, color=INK, lw=1.0, ls=(0, (4, 3)))
    left.set_aspect("equal")
    left.set_title(
        rf"$\log_{{10}}\kappa$, contrast $10^{{{np.log10(contrast):.0f}}}$, "
        "4 x 4 subdomains (dashed)",
        fontsize=9,
        color=INK,
    )
    bar = plt.colorbar(image, ax=left, shrink=0.85)
    bar.ax.tick_params(labelsize=8, colors=INK_SECONDARY)
    bar.outline.set_edgecolor(INK_MUTED)

    for label, colour in SERIES.items():
        values = [counts[c][label] for c in CONTRASTS]
        right.plot(
            CONTRASTS, values, color=colour, lw=2.0, marker="o", ms=6, label=label
        )
        right.annotate(
            label,
            (CONTRASTS[-1], values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK_SECONDARY,
        )
    right.set_xscale("log")
    right.set_xticks(CONTRASTS)
    right.minorticks_off()
    right.set_xlim(0.4, 3e7)
    right.set_ylim(0, None)
    right.set_xlabel("contrast", fontsize=9, color=INK_SECONDARY)
    right.set_ylabel("CG iterations to 1e-8", fontsize=9, color=INK_SECONDARY)
    plain = [counts[c]["none"] for c in (CONTRASTS[0], CONTRASTS[-1])]
    right.set_title(
        f"additive Schwarz, overlap 1 (CG alone: {plain[0]} to {plain[1]})",
        fontsize=9,
        color=INK,
    )
    right.grid(True, color=GRID, lw=0.8)
    right.legend(fontsize=8, frameon=False, loc="upper left")
    for ax in (left, right):
        ax.tick_params(labelsize=8, colors=INK_SECONDARY)
        for spine in ax.spines.values():
            spine.set_color(INK_MUTED)
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    path = HERE / "high_contrast_schwarz_coarse_spaces.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick", action="store_true", help="contrasts 1 and 1e6, no figure"
    )
    quick = parser.parse_args().quick
    contrasts = (CONTRASTS[0], CONTRASTS[-1]) if quick else CONTRASTS
    print(
        f"{N_CELLS} x {N_CELLS} Q1, {(N_CELLS + 1) ** 2} DOFs, 4 x 4 subdomains, "
        f"overlap 1, CG to {TOL:g}, backend {scimba.get_backend()}"
    )
    counts = {}
    for contrast in contrasts:
        scheme = make_scheme(contrast)
        print(f"\ncontrast {contrast:g} (times in ms)")
        print(
            f"  {'':<10} {'iterations':>10} {'coarse dim':>10} {'setup':>8} "
            f"{'compile':>8} {'solve':>8}"
        )
        counts[contrast] = {}
        for label, schwarz in preconditioners().items():
            preconditioner, setup = (None, None)
            if schwarz is not None:
                preconditioner, setup = frozen(schwarz, scheme)
            count, converged, first, warm = run(contrast, preconditioner)
            counts[contrast][label] = count
            # "> n": stopped at the cap, unconverged
            count = str(count) if converged else f"> {count}"
            # compile: the first call less a warm one (same shapes, same
            # executable); solve: the best warm call
            setup_text = "-" if setup is None else f"{1e3 * setup:.0f}"
            print(
                f"  {label:<10} {count:>10} {coarse_dimension(preconditioner):>10} "
                f"{setup_text:>8} {1e3 * max(first - warm, 0):8.0f} "
                f"{1e3 * warm:8.1f}",
                flush=True,
            )
            del preconditioner
    if not quick:
        print(f"\nsaved {save_figure(counts).name}")
