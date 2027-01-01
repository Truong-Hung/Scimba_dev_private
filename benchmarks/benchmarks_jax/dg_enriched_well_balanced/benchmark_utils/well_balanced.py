r"""Approximately well-balanced DG: bases enriched with a PINN prior.

Reproductions of Franck, Michel-Dansac, Navoret, "Approximately well-balanced
Discontinuous Galerkin methods using bases enriched with Physics-Informed
Neural Networks", arXiv:2310.14754. A PINN is trained once on the STEADY
equation over a box of physical parameters ``mu``; frozen at one ``mu``, it
enriches the per-cell DG basis (``enriched_basis.make_variables``), and the
scheme, started at the discrete steady state, is advanced in time. How far it
drifts away is the (lack of) well-balancedness: a plain polynomial basis
cannot represent a non-polynomial steady state, so its flux and source do
not cancel and the state moves; an enriched basis nearly contains it.

The rows
--------
``Dataset`` = the problem and the experiment:

* ``linear_advection``: ``u_t + u_x = a u + b u^2``, ``study`` = ``steady``
  (the drift at ``T = 0.5``) or ``convergence`` (the spatial order against an
  unsteady exact solution, 10 to 80 cells). See ``linear_advection.py``.
* ``shallow_water_1d``: flow over a Gaussian bump, ``constants`` =
  ``unit_gravity`` / ``earth_gravity`` (one former example each), ``experiment``
  = ``steady``, ``perturbed`` (a small pulse on ``h``) or ``parametric`` (50
  random bumps in one ``vmap``-ed program). See ``shallow_water_1d.py``.
* ``shallow_water_2d``: the rotating vortex over an axisymmetric bump,
  ``domain`` = ``square`` (Cartesian) / ``disk`` (curved unstructured quads),
  same experiments (``parametric``: 30 vortices, square only). See
  ``shallow_water_2d.py``.

``Solver`` = the discretisation:

* ``category``: ``no_prior`` (plain basis), ``with_prior_additive`` (the LAST
  mode replaced by the prior), ``with_prior_multiplicative`` (every mode
  times the prior), ``with_prior_mixed`` (multiplicative on ``h``, additive on
  ``Q``: the 2D files' choice, because ``qx``/``qy`` cross zero). Each problem
  runs the categories its former example compared; the others are skipped
  with the reason.
* ``prior_fit``: ``pinn`` (the trained network) or ``exact`` (the closed-form /
  Newton steady state in its place). With the exact prior the enriched basis
  spans the steady state and the scheme is EXACTLY well balanced: the oracle
  the PINN rows approach. The former linear-advection example ran it
  (``with_exact_prior_additive`` / ``_multiplicative``).
* ``basis``: the polynomial basis that is enriched, ``taylor`` or
  ``lagrange`` (the former ``1d_shallow_water_bases_and_integrators.py``'s
  fourth category, multiplicative Lagrange). 1D only.
* ``integrator``: ``rk4`` (explicit, CG mass solves) or ``dirk45`` (DIRK(4,5),
  BiCGStab stage solves, a step ten times larger snapped to ``T``), the
  former bases-and-integrators file's pair. 1D only: the 2D rows cap the
  Krylov solve at one iteration.
* ``order``: the polynomial degree, 1 or 2. The former examples ran degree 1,
  except ``earth_gravity`` (degree 2).

The value benchopt tracks is ``error``: the relative L2 error of the first
unknown (``u`` or ``h``) against the exact steady state at the final time --
the deviation from it for ``perturbed`` (pulse included), the mean over the
draws for ``parametric``, the error at the finest mesh against the unsteady
solution for ``convergence``. Next to it: ``error_init`` (the same at
``t = 0``: the projection error), ``error_q`` (the discharge, ``Q`` as one
vector in 2D), ``rate`` (convergence only), ``solve_time`` (projection +
time loop, compilation included; per draw for ``parametric``),
``prior_train_time`` (the offline cost of the network, 0 without one), the
DOF count, the step count and the number of draws. The paired gains the
former parametric studies printed (``no_prior`` error / category error) are
ratios of two rows.

The priors
----------
Training a prior is the expensive part and every row of a problem reads the
same one: it is trained once and cached on disk under ``__cache__/priors``
(``prior_cache.py``), keyed by everything it depends on, and loaded in the
solver's ``set_objective``, outside the timed ``run``. The training time is
stored with it and reported as ``prior_train_time``. The seed and the PRNG
sequence are the former examples' (``key(0)``), so the parametric draws
(taken from the key the training returns) are theirs too.

What the former examples recorded
---------------------------------
They printed their numbers without recording them, so there is no table to
carry over; their written conclusions:

* The additive enrichment replaces the LAST Taylor mode, never the constant
  one: a prior that is ~0 far from a bump (the 2D discharge) turned the
  constant mode's row singular and froze the DOFs of every far cell on the
  disk, and loosening the Krylov cap made that solve diverge.
* Multiplicative enrichment of a component whose prior crosses zero collapses
  that component's local basis (rank-deficient mass matrix): in 2D, a uniform
  multiplicative choice made the uncapped CG of each RK stage run ~40 s and
  drift by ~50 %. Hence ``with_prior_mixed``, and the 2D rows' Krylov cap of
  one warm-started iteration (no measurable difference against 64).
* The 2D prior predicts ``(h, u)`` and rebuilds ``Q = (x2, -x1) h u``: a
  stream-function prior (``Q = grad_perp psi``) forced a second derivative of
  the network through the basis gradient; removing it cut the prior's
  compile-time overhead roughly in half (runtime negligible either way).
* ``vmap`` over the draws, not a Python loop: the enriched basis closes over
  a per-draw prior, so no cache can share a compile across draws; one trace
  runs them all (draw 0 matched the eager solve bit for bit).

Measured 2026-09-25 (``make run_test``: PINN prior, Taylor, RK4, degree 1),
relative L2 distance to the steady state at ``t = 0`` (projection) and at
``T``:

=============================  =================  ==============================
category                       linear_advection   shallow_water_1d, unit_gravity
                               (u, T = 0.5)       (h; q at T; T = 1)
=============================  =================  ==============================
``no_prior``                   2.7e-05 / 4.0e-05  2.1e-04 / 2.1e-04; q 4.8e-04
``with_prior_additive``        1.6e-09 / 4.6e-09  1.0e-07 / 2.4e-07; q 3.0e-07
``with_prior_multiplicative``  1.5e-09 / 2.2e-09  7.1e-08 / 8.3e-08; q 2.0e-07
=============================  =================  ==============================

The enrichment gains four orders of magnitude on the linear advection and
three on the shallow water; the multiplicative enrichment drifts least in
both, which is why the kept examples run it. The priors trained in 3.4 s and
6.5 s; the solves (compilation included) took 4-5 s plain and 6 s enriched
on the linear advection, 9 s plain and 14-15 s enriched on the shallow
water. The kept examples ``1d_linear_advection.py`` and
``1d_shallow_water.py`` reproduce their row to the digits.

⚠ ``with_prior_additive`` on ``shallow_water_1d``: ``q``'s prior is the
constant ``q0``, so at degree 1 the additive enrichment replaces ``q``'s
linear mode by a second constant, and ``q`` is piecewise constant. The steady
``q`` is constant, so the steady rows do not see it; the ``perturbed`` rows,
whose ``q`` moves, are exposed to it (not measured).

Former examples: ``dg/enriched_approach/1d_shallow_water_bases_and_integrators.py``
and ``2d_shallow_water_disk.py`` (moved here entirely), and the comparisons of
``1d_linear_advection.py`` (categories, exact-prior oracle, spatial-order
check), ``1d_shallow_water.py`` (categories, 50-bump parametric study) and
``2d_shallow_water.py`` (categories, 30-vortex parametric study), kept as
examples reduced to their single enriched case.
"""

from __future__ import annotations

from benchmark_utils import common, linear_advection, shallow_water_1d, shallow_water_2d


def _setting(problem):
    return problem.get("setting")


def skip_reason(problem, category, prior_fit, basis, integrator, order):
    """Why a row is not run, or ``None``."""
    if prior_fit == "exact" and category == "no_prior":
        return "no prior to take from the exact solution: same row as prior_fit=pinn"
    equation, experiment = problem["equation"], problem["experiment"]
    if equation == "linear_advection":
        return linear_advection.skip_reason(
            experiment, category, prior_fit, basis, integrator, order
        )
    if equation == "shallow_water_1d":
        return shallow_water_1d.skip_reason(
            experiment, category, prior_fit, basis, integrator, order
        )
    return shallow_water_2d.skip_reason(
        _setting(problem), experiment, category, prior_fit, basis, integrator, order
    )


def prepare(problem, category, prior_fit):
    """The trained prior a row needs (``(None, 0.0)`` if none), untimed.

    The parametric rows always need it: their draws come from its key.
    """
    needs = problem["experiment"] == "parametric" or (
        category != "no_prior" and prior_fit == "pinn"
    )
    if not needs:
        return None, 0.0
    equation = problem["equation"]
    if equation == "linear_advection":
        return linear_advection.prior(None)
    if equation == "shallow_water_1d":
        return shallow_water_1d.prior(_setting(problem))
    return shallow_water_2d.prior(_setting(problem))


def run_row(problem, category, prior_fit, basis, integrator, order, pinn, train_time):
    """One row (see the module docstring for what it measures)."""
    equation, experiment = problem["equation"], problem["experiment"]
    if equation == "linear_advection":
        return linear_advection.run(
            experiment, category, prior_fit, basis, integrator, order, pinn, train_time
        )
    module = shallow_water_1d if equation == "shallow_water_1d" else shallow_water_2d
    return module.run(
        _setting(problem),
        experiment,
        category,
        prior_fit,
        basis,
        integrator,
        order,
        pinn,
        train_time,
    )


CATEGORIES = common.CATEGORIES
PRIOR_FITS = common.PRIOR_FITS
BASES = common.BASES
INTEGRATORS = tuple(common.INTEGRATORS)
