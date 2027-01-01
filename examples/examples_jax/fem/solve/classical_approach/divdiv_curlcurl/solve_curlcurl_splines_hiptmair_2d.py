"""Curl-curl on multipatch B-spline H(curl), preconditioned by Hiptmair-Xu.

    u + curl(curl u) = f   on the unit square,   u.t = 0 on the boundary

The unit square is cut into three affine patches meeting in a T-junction, and
the unknown lives in the spline H(curl) space of the de Rham sequence
(``SplineDeRham``, degree 2, tangential continuity across the patches). The
exact solution ``u = (sin(pi y), sin(pi x))`` has a zero tangential trace, and
the source follows from ``curl curl u = pi^2 u`` in this case.

The linear system is solved by PCG with the auxiliary space (Hiptmair-Xu)
preconditioner of scimba, ``spline_auxiliary_space``: a spline smoother of
H(curl) itself, plus corrections through the discrete gradient (the potential
space, an H1 multigrid) and through the commuting interpolation of vector H1
splines (the vector space, an H1 multigrid). The multigrid hierarchies are
nested in the number of cells ``n`` per patch direction.

Expected: the number of iterations does not grow with ``n``, and the
relative L2 error decreases as ``h^3`` for degree 2 (the exact field is
smooth).

Usage: ``python solve_curlcurl_splines_hiptmair_2d.py [--no-plot]``.
"""

import sys
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
    spline_auxiliary_space,
)
from scimba_jax.mapping.macro_mesh import MacroMesh, Segment
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm

xp = scimba.xp
DEGREE = 2
REFINEMENTS = ((4, 2), (8, 3), (16, 4))  # (cells per patch direction, MG levels)


def u_exact(x):
    """Exact field, with a zero tangential trace on the unit square."""
    return xp.stack([xp.sin(np.pi * x[1]), xp.sin(np.pi * x[0])])


def source(x):
    """``u + curl curl u = (1 + pi^2) u``."""
    return (1.0 + np.pi**2) * u_exact(x)


def _affine(p, params):
    return params[0:2] + p[0] * params[2:4] + p[1] * params[4:6]


def make_macro_mesh():
    """Three affine patches of the unit square, in a T-junction."""
    maps = [
        FunctionQuadMapping(_affine, np.r_[0, 0, 0.5, 0, 0, 1]),
        FunctionQuadMapping(_affine, np.r_[1.0, 0.0, 0, 0.5, -0.5, 0]),
        FunctionQuadMapping(_affine, np.r_[0.5, 0.5, 0.5, 0, 0, 0.5]),
    ]
    segments = [
        Segment(0, 1, (0, 1), 1, 2, (0, 1), False),
        Segment(0, 1, (1, 2), 2, 3, (0, 1), False),
        Segment(1, 1, (0, 1), 2, 0, (0, 1), True),
    ]
    unit = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    return MacroMesh.from_segments(
        maps,
        segments,
        [(np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0])), unit, unit],
    )


MACRO = make_macro_mesh()


def layout(n):
    """The block mesh with ``n`` cells per patch direction (nested in ``n``)."""
    g = np.linspace(0.0, 1.0, n + 1)
    breaks = [(g, np.r_[0.5 * g, 0.5 + 0.5 * g[1:]]), (g, g), (g, g)]
    return BlockStructuredMesh(
        MACRO, None, UnitSquareTensorized(dim=2, order=6), breaks=breaks
    )


GRID = (np.arange(80) + 0.5) / 80
POINTS = xp.asarray(
    np.stack(np.meshgrid(GRID, GRID, indexing="ij"), axis=-1).reshape(-1, 2)
)

results = []
for n, levels in REFINEMENTS:
    start = time.perf_counter()
    form = HcurlWeakForm(dim=2, f=source)
    sequence = SplineDeRham(layout(n), DEGREE)
    container = sequence.container("hcurl", form)
    hiptmair = spline_auxiliary_space(layout, DEGREE, "hcurl", n, levels, container)
    flat, report = container.solve_linear(
        tol=1e-8, return_report=True, preconditioner=hiptmair
    )
    elapsed = time.perf_counter() - start

    u_h = container.field(flat).evaluate(POINTS)
    u_ref = scimba.vmap(u_exact)(POINTS)
    error = float(xp.linalg.norm(u_h - u_ref) / xp.linalg.norm(u_ref))
    results.append((n, int(flat.shape[0]), int(report.n_linear), error))
    print(
        f"n = {n:3d} ({levels} levels): {flat.shape[0]:6d} DOFs, "
        f"{int(report.n_linear):3d} PCG iterations, relative L2 error "
        f"{error:.2e}, set-up + solve {elapsed:5.1f} s"
    )

if "--no-plot" not in sys.argv:
    xy = np.asarray(POINTS)
    speed = np.linalg.norm(np.asarray(u_h), axis=1).reshape(80, 80)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    image = ax[0].pcolormesh(GRID, GRID, speed.T, shading="auto", cmap="viridis")
    stride = 6
    ax[0].quiver(
        xy[:, 0].reshape(80, 80)[::stride, ::stride],
        xy[:, 1].reshape(80, 80)[::stride, ::stride],
        np.asarray(u_h)[:, 0].reshape(80, 80)[::stride, ::stride],
        np.asarray(u_h)[:, 1].reshape(80, 80)[::stride, ::stride],
        color="white",
    )
    fig.colorbar(image, ax=ax[0])
    ax[0].set_title(f"$|u_h|$ and arrows, n = {results[-1][0]} per patch")
    ax[0].set_aspect("equal")
    ns = [r[0] for r in results]
    errors = [r[3] for r in results]
    ax[1].loglog(ns, errors, "o-", label="relative L2 error")
    ax[1].loglog(ns, [errors[0] * (ns[0] / m) ** 3 for m in ns], "k--", label="$h^3$")
    for n, _, its, error in results:
        ax[1].annotate(f"{its} its", (n, error), fontsize=8)
    ax[1].set_xlabel("cells per patch direction")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
