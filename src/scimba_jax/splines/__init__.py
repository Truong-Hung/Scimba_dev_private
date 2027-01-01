"""1D spline and Bernstein tools: the one place for knots, bases and their algebra.

Every spline in scimba is built from these pieces: the geometry
(``mapping/bsplines.py``: curves, surfaces, fitting, gluing, field mappings),
the finite-element bases (``linear_approximation/basis``: B-splines of
structured and non-uniform patches, the spline de Rham sequence,
Hermite-Bezier elements), the transfers, the cell maps and their
certification, the interpolation spaces and the particle shapes. The modules
there keep only what is specific to them (a curve, a patch, a DOF map).

========================  ==============================================
module                    content
========================  ==============================================
:mod:`.knots`             open / periodic / uniform knot vectors, breaks
                          with multiplicities, Greville abscissae, span
                          search, multiplicity, :class:`PiecewiseAffine`
:mod:`.bernstein`         Bernstein values (traced and host), derivative,
                          Bernstein-to-monomial, de Casteljau halves,
                          degree elevation, Chebyshev samples
:mod:`.evaluation`        B-spline values and derivatives: Cox-de Boor with
                          derivatives (one compiled kernel), dense host
                          rows, traced rows on traced knots
:mod:`.extraction`        Bezier extraction rows (B- and D-splines), the
                          D-spline normalisation
:mod:`.insertion`         Boehm insertion, Oslo insertion matrices,
                          restriction to a sub-interval
:mod:`.projections`       commuting interpolation / histopolation, uniform
                          interpolation operators, Gram matrices, the 1D
                          incidence, the periodic complex
:mod:`.cardinal`          centred cardinal B-splines (particle shapes)
========================  ==============================================

Host functions are ``numpy`` (structure, computed once, cached where it
pays); :func:`bernstein`, :func:`find_span`, :func:`local_basis`,
:func:`cox_de_boor_rows`, :func:`cell_rows` and :func:`cardinal_bspline` run
on ``scimba.xp`` (JAX or torch) and inside traces. The mathematics is in
``splines/doc_math``.
"""

from scimba_jax.splines.bernstein import (
    bernstein,
    bernstein_inverse,
    bernstein_rows,
    bernstein_terms,
    bernstein_to_monomial,
    chebyshev_points,
    de_casteljau_halves,
    degree_elevation_matrix,
)
from scimba_jax.splines.cardinal import cardinal_bspline
from scimba_jax.splines.evaluation import (
    basis_derivatives,
    basis_entries,
    basis_matrix,
    cell_rows,
    cox_de_boor_rows,
    design_rows,
    evaluate_spline,
    knot_pattern,
    local_basis,
)
from scimba_jax.splines.extraction import (
    bezier_rows,
    dspline_rows,
    dspline_scale,
    uniform_bezier_rows,
    uniform_dspline_rows,
)
from scimba_jax.splines.insertion import (
    bspline_prolong_1d,
    insert_knot,
    knot_insertion_matrix,
    restrict,
)
from scimba_jax.splines.knots import (
    KNOT_TOL,
    PiecewiseAffine,
    breakpoints,
    breaks_of,
    find_span,
    first_index,
    greville,
    join_knots,
    knots_from_breaks,
    multiplicity,
    n_functions,
    open_knots,
    periodic_knots,
    reduced_knots,
    uniform_first_index,
    uniform_knots,
    uniform_n_functions,
)
from scimba_jax.splines.projections import (
    PeriodicSplineComplex1D,
    SplineProjections1D,
    gauss_on_breaks,
    gram_matrix,
    incidence_1d,
    interpolation_1d,
    projections_1d,
)

__all__ = [
    "KNOT_TOL",
    "PiecewiseAffine",
    "PeriodicSplineComplex1D",
    "SplineProjections1D",
    "basis_derivatives",
    "basis_entries",
    "basis_matrix",
    "bernstein",
    "bernstein_inverse",
    "bernstein_rows",
    "bernstein_terms",
    "bernstein_to_monomial",
    "bezier_rows",
    "breakpoints",
    "breaks_of",
    "bspline_prolong_1d",
    "cardinal_bspline",
    "cell_rows",
    "chebyshev_points",
    "cox_de_boor_rows",
    "de_casteljau_halves",
    "degree_elevation_matrix",
    "design_rows",
    "dspline_rows",
    "dspline_scale",
    "evaluate_spline",
    "find_span",
    "first_index",
    "gauss_on_breaks",
    "gram_matrix",
    "greville",
    "incidence_1d",
    "insert_knot",
    "interpolation_1d",
    "join_knots",
    "knot_insertion_matrix",
    "knot_pattern",
    "knots_from_breaks",
    "local_basis",
    "multiplicity",
    "n_functions",
    "open_knots",
    "periodic_knots",
    "projections_1d",
    "reduced_knots",
    "restrict",
    "uniform_bezier_rows",
    "uniform_dspline_rows",
    "uniform_first_index",
    "uniform_knots",
    "uniform_n_functions",
]
