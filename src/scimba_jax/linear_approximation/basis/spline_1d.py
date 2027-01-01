"""The 1D layer of the spline de Rham sequence (moved to :mod:`scimba_jax.splines`).

Knots, D-splines, knot insertion and commuting projections now live in the
core spline package; this module keeps the names it used to define, for the
tests and notebooks that import ``basis.spline_1d``.
"""

from scimba_jax.splines.evaluation import evaluate_spline
from scimba_jax.splines.extraction import bezier_rows, dspline_rows, dspline_scale
from scimba_jax.splines.insertion import knot_insertion_matrix
from scimba_jax.splines.knots import (
    PiecewiseAffine,
    breaks_of,
    first_index,
    greville,
    knots_from_breaks,
    n_functions,
    reduced_knots,
)
from scimba_jax.splines.projections import (
    SplineProjections1D,
    incidence_1d,
    projections_1d,
)

__all__ = [
    "PiecewiseAffine",
    "SplineProjections1D",
    "bezier_rows",
    "breaks_of",
    "dspline_rows",
    "dspline_scale",
    "evaluate_spline",
    "first_index",
    "greville",
    "incidence_1d",
    "knot_insertion_matrix",
    "knots_from_breaks",
    "n_functions",
    "projections_1d",
    "reduced_knots",
]
