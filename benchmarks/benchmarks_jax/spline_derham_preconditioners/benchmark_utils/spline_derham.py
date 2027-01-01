"""Preconditioners of the multipatch spline H(curl) / H(div) Hodge-Laplacians.

One row = one PCG solve of ``A = curl curl + mass`` (``grad div + mass``) on a
layout of ``tests/test_jax/linear_approximation/test_spline_derham_multipatch``
(``curved``: one curved patch; ``ogrid``: the O-grid disk; ``tjunction``) or
the unit square (``square``, one affine patch),
homogeneous essential conditions, a random right-hand side, PCG to a relative
``1e-8``:

==========  ======================================================================
method      preconditioner
==========  ======================================================================
``asp``     ``SplineAuxiliarySpace`` (solvers/spline_auxiliary_space.py):
            smoother + ``Pi`` (vector H1) + gradient / rot, each H1 part one
            V(2, 2) of the spline H1 multigrid (Chebyshev over cell closures),
            ``combine`` additive or multiplicative, the vector space with
            slip frames (``slip``) or ``(H1_0)^2``
``stars``   one V(2, 2) multigrid of ``A`` with the multiplicative spline AFW
            stars (``SplineSupportStars``), the reference before the ASP
==========  ======================================================================

Both hierarchies coarsen to 4 cells per patch direction. The value is the
iteration count; the criterion is that it does not grow with the fine cell
count. ``kappa_row`` reports, without solving, the conditioning of the 1D
spline masses and of ``B_M M`` for the patchwise Kronecker mass inverse.
Measurements and decisions: solvers notes ``spline_auxiliary_space.md``.
"""

from __future__ import annotations

import logging
import pathlib
import resource
import sys
import time

import jax
import numpy as np
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tests" / "test_jax" / "linear_approximation"))

import test_spline_derham_multipatch as T  # noqa: E402, N812

import scimba  # noqa: E402
from scimba_jax import splines  # noqa: E402
from scimba_jax.linear_approximation.basis.spline_multipatch import (  # noqa: E402
    SplineDeRham,
)
from scimba_jax.linear_approximation.solvers import (  # noqa: E402
    spline_auxiliary_space as asp_module,
)
from scimba_jax.linear_approximation.solvers.krylov import cg_lax  # noqa: E402
from scimba_jax.linear_approximation.solvers.multigrid import MG  # noqa: E402
from scimba_jax.linear_approximation.solvers.schwarz.patches import (  # noqa: E402
    SplineSupportStars,
)
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import (  # noqa: E402
    Schwarz,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (  # noqa: E402
    build_hierarchy_structured,
    level_from_scheme,
)
from scimba_jax.physical_models.abstract_weak_form import (  # noqa: E402
    AbstractWeakForm,
)
from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (  # noqa: E402
    HodgeWeakForm,
)

xp = scimba.xp


class _VectorMass(AbstractWeakForm):
    """``(u, v)`` of a vector field (``MassWeakForm`` multiplies componentwise)."""

    def bilinear_form(self, u, v):
        return u.dot(v)

    def linear_form(self, v):
        return 0.0 * v.dot(v)


_MASS = _VectorMass(dim=2)
N_COARSE = 4
_PATCHES = {"square": 1, "curved": 1, "ogrid": 5, "tjunction": 3}


def _layout(name, n, grading):
    """A layout of the multipatch tests, or the unit square (one affine patch)."""
    if name != "square":
        return T._layout(name, n, grading)
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        BlockStructuredMesh,
    )
    from scimba_jax.linear_approximation.quad.gauss_quad import (
        UnitSquareTensorized,
    )
    from scimba_jax.mapping.macro_mesh import MacroMesh
    from scimba_jax.mapping.quad_mappings import FunctionQuadMapping

    if "square" not in _SQUARE:
        _SQUARE["square"] = MacroMesh.from_segments(
            [FunctionQuadMapping(_identity, np.zeros(1))], []
        )
    g = T._symmetric_breaks(n, grading)
    return BlockStructuredMesh(
        _SQUARE["square"], None, UnitSquareTensorized(dim=2, order=7), breaks=[(g, g)]
    )


_SQUARE: dict = {}


def _identity(p, params):
    return p


class _Count(logging.Handler):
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
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)


def estimated_dofs(layout: str, p: int, n_fine: int) -> int:
    """About ``dim V1`` of a layout (two components of ``(n + p)^2`` per patch)."""
    return 2 * (n_fine + p) ** 2 * _PATCHES[layout]


_FORMS: dict = {}


def _form(kind, tau=1.0):
    """``curl curl + tau mass`` (``grad div + tau mass``); ``tau = 1`` the old form."""
    key = (kind, float(tau))
    if key not in _FORMS:
        _FORMS[key] = (
            T._l2_form(kind)
            if tau == 1.0
            else HodgeWeakForm(dim=2, kind=kind, alpha=1.0, tau=float(tau))
        )
    return _FORMS[key]


def _levels(n_fine: int) -> int:
    return int(np.log2(n_fine // N_COARSE)) + 1


def _stars(layout, kind, p, n_fine, grading, tau=1.0):
    hierarchy = build_hierarchy_structured(
        lambda m: SplineDeRham(_layout(layout, int(m[0]), grading), p).container(
            kind, _form(kind, tau)
        ),
        (n_fine, n_fine),
        _levels(n_fine),
    )
    smoother = Schwarz(
        patches=SplineSupportStars(),
        combine="multiplicative",
        local_solver="auto",
        sweep_colours="coupling",
    )
    return MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()


def mg_row(
    layout,
    kind,
    p,
    n_fine,
    grading,
    method,
    combine="multiplicative",
    smoother="jacobi",
    slip=True,
    tau=1.0,
    degree=None,
) -> dict:
    """One PCG solve: iterations, times, compiled programs, peak memory.

    Args:
        layout: ``"curved"``, ``"ogrid"`` or ``"tjunction"``.
        kind: ``"hcurl"`` or ``"hdiv"``.
        p: H1 degree.
        n_fine: Fine cells per patch direction.
        grading: Ratio of the symmetric grading (1: uniform).
        method: ``"asp"`` or ``"stars"``.
        combine: The ASP combination.
        smoother: The base of the ASP smoother (``"scaled-mass"``
            or ``"jacobi"``).
        slip: The ASP vector auxiliary space keeps the free boundary
            component (``False``: ``(H1_0)^2``).
        tau: Mass coefficient (``curl curl + tau mass``; an implicit step
            ``1 / dt``), the curl-curl coefficient being 1.
        degree: Chebyshev degree of the ASP's ``V1`` smoother (``None``: the
            factory's).

    Returns:
        The row.
    """
    _COUNTER.names.clear()
    start = time.perf_counter()
    seq = SplineDeRham(_layout(layout, n_fine, grading), p)
    container = seq.container(kind, _form(kind, tau))
    level = level_from_scheme(container)
    matvec = level.matvec
    free = np.ones(level.n_dofs)
    free[seq.boundary_dofs(kind)] = 0.0
    if method == "asp":
        apply = asp_module.spline_auxiliary_space(
            lambda m: _layout(layout, m, grading),
            p,
            kind,
            n_fine,
            _levels(n_fine),
            container,
            combine=combine,
            smoother=smoother,
            slip=slip,
            tau=tau,
            **({} if degree is None else {"chebyshev_degree": int(degree)}),
        ).build()
    else:
        apply = _stars(layout, kind, p, n_fine, grading, tau)
    b = xp.asarray(np.random.default_rng(8).normal(size=level.n_dofs) * free)
    setup = time.perf_counter() - start
    setup_compiles = len(_COUNTER.names)
    start = time.perf_counter()
    _, n_iter, _ = cg_lax(
        matvec, b, tol=1e-8 * float(xp.linalg.norm(b)), precond=apply, max_iter=1000
    )
    n_iter = int(n_iter)
    return {
        "its": n_iter,
        "n_dofs": int(level.n_dofs),
        "setup_s": setup,
        "solve_s": time.perf_counter() - start,
        "compiles_setup": setup_compiles,
        "compiles_total": len(_COUNTER.names),
        "peak_rss_mb": _peak_mb(),
    }


def _assembled(container):
    n = int(container.n_dofs)
    blocks = type(container).element_matrices(container, xp.zeros(n))
    v, r, c = type(container).coo_from_blocks(container, blocks)
    return sp.csr_matrix((np.asarray(v), (np.asarray(r), np.asarray(c))), shape=(n, n))


def kappa_row(layout, kind, p, n_fine, grading) -> dict:
    """Conditioning of the spline masses and of the patchwise Kronecker inverse.

    1D (the breaks of the layout's axes, ``n_fine`` cells): ``kappa`` of the
    B-spline and D-spline Gram matrices, of the diagonally normalised
    B-spline one, and ``max |M M^-1 - I|`` of the dense inverse. 2D (the whole
    layout, dense): ``kappa(M)``, ``kappa`` after Jacobi, and
    ``lambda_max / lambda_min`` of ``B_M M`` for the parametric Kronecker
    inverse and the scaled one ``D^-1 M_hat^-1 D^-1``.

    Args:
        layout: The layout.
        kind: The member.
        p: H1 degree.
        n_fine: Cells per patch direction.
        grading: Grading ratio.

    Returns:
        The row.
    """
    knots = splines.knots_from_breaks(T._symmetric_breaks(n_fine, grading), p, p - 1)
    bspline = asp_module.factor_mass_1d(knots, p, False)
    dspline = asp_module.factor_mass_1d(splines.reduced_knots(knots), p - 1, True)
    d = 1.0 / np.sqrt(np.diag(bspline))
    row = {
        "kappa_1d_bspline": np.linalg.cond(bspline),
        "kappa_1d_dspline": np.linalg.cond(dspline),
        "kappa_1d_normalised": np.linalg.cond(d[:, None] * bspline * d[None]),
        "inverse_residual_1d": np.abs(
            bspline @ np.linalg.inv(bspline) - np.eye(len(bspline))
        ).max(),
    }
    seq = SplineDeRham(_layout(layout, n_fine, grading), p)
    mass = _assembled(seq.container(kind, _MASS, essential=False)).toarray()
    row["kappa_mass"] = np.linalg.cond(mass)
    diag = 1.0 / np.sqrt(np.diag(mass))
    row["kappa_jacobi"] = np.linalg.cond(diag[:, None] * mass * diag[None])
    for scaled, key in ((False, "kappa_parametric"), (True, "kappa_scaled")):
        inverse = asp_module.SplineMassInverse(seq, kind, scaled=scaled, boundary=False)
        columns = np.stack(
            [np.asarray(inverse(xp.asarray(e))) for e in np.eye(mass.shape[0])], 1
        )
        values = np.linalg.eigvals(columns @ mass).real
        row[key] = values.max() / values.min()
    row["n_dofs"] = mass.shape[0]
    row["its"] = float("nan")
    return {k: float(v) for k, v in row.items()}


def hodge_row(layout, p, n_fine, grading, weight="one") -> dict:
    """PCG iterations of the broken weighted masses of every member (CONGA Hodge).

    Each solve is ``M_k^pw[w] x = b`` (random ``b``, relative ``1e-8``)
    preconditioned by the weight-adjusted patchwise Kronecker inverse
    (``spline_hodge.PatchMassInverse``); flat in ``h`` and ``p`` is the
    criterion. ``its`` is the largest of the four counts.

    Args:
        layout: The layout.
        p: H1 degree.
        n_fine: Cells per patch direction.
        grading: Grading ratio.
        weight: ``"one"`` or ``"radius"`` (``R = x + 2``: the axisymmetric
            measure of a domain shifted off the axis).

    Returns:
        The row.
    """
    from scimba_jax.linear_approximation.solvers import spline_hodge

    _COUNTER.names.clear()
    start = time.perf_counter()
    seq = SplineDeRham(_layout(layout, n_fine, grading), p)
    w = None if weight == "one" else _shifted_radius
    hodge = spline_hodge.SplineHodge(seq, w, tol=1e-8)
    setup = time.perf_counter() - start
    row = {"setup_s": setup, "compiles_setup": len(_COUNTER.names)}
    start = time.perf_counter()
    rng = np.random.default_rng(3)
    for kind in spline_hodge.MEMBERS:
        n = hodge.inverses[kind].n_global
        _, its = hodge.solve_mass(kind, xp.asarray(rng.normal(size=n)))
        row[f"its_{kind}"] = int(its)
    row["solve_s"] = time.perf_counter() - start
    row["its"] = max(row[f"its_{k}"] for k in spline_hodge.MEMBERS)
    row["compiles_total"] = len(_COUNTER.names)
    row["peak_rss_mb"] = _peak_mb()
    return row


def _shifted_radius(x):
    return (x[0] + 2.0)[None]


if __name__ == "__main__":
    # python spline_derham.py LAYOUT KIND P N_FINE [GRADING TAU DEGREE]: one asp row as
    # a JSON line (the rows of benchopt, one case per process under a memory guard)
    import json

    args = sys.argv[1:]
    case = dict(layout=args[0], kind=args[1], p=int(args[2]), n_fine=int(args[3]))
    case["grading"] = float(args[4]) if len(args) > 4 else 1.0
    case["tau"] = float(args[5]) if len(args) > 5 else 1.0
    degree = None if len(args) <= 6 or args[6] == "default" else int(args[6])
    out = mg_row(
        case["layout"],
        case["kind"],
        case["p"],
        case["n_fine"],
        case["grading"],
        "asp",
        smoother="scaled-mass",
        tau=case["tau"],
        degree=degree,
    )
    print(json.dumps(dict(case, degree=degree, **out)), flush=True)
