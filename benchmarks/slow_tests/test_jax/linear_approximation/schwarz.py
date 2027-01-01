"""Slow runs moved from tests/test_jax/linear_approximation/test_schwarz.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_schwarz import (
    _channel_rule,
    _helmholtz,
    _high_contrast_iterations,
    _high_contrast_scheme,
    _matvec,
    _poisson,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    Schwarz,
    Subdomains,
    complex_robin,
)


def bench_the_multiplicity_scaling_on_a_c1_pole():
    """Polar disk, C^1 pole, one subdomain per sector: the scaled additive
    Schwarz under Chebyshev has a smaller lambda_max (the pole's DOFs, in the
    three sectors, no longer count three times) and as few MG-CG iterations.
    Measured: lambda_max 3.30 -> 1.62, 7 -> 6 iterations at 4 cells."""
    from test_jax.linear_approximation import test_singular_points as sp

    from scimba_jax.linear_approximation.solvers import smoothers
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured

    hierarchy = build_hierarchy_structured(
        lambda c: sp._container(sp._DISK, c[0], "poisson", pole="c1"), (4,), 2
    )
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    found = {}
    for scaling in (None, "multiplicity"):
        inner = Schwarz(
            patches=Subdomains(overlap=1), combine="additive", scaling=scaling
        )
        mg = MG(
            hierarchy, smoothers.ChebyshevSmoother(lower_fraction=None, inner=inner)
        )
        _, its, _ = cg_lax(fine.matvec, b, tol=1e-10, precond=mg.build())
        found[scaling] = (float(mg._states[1].extra[1]), int(its))
    assert found["multiplicity"][0] < 0.7 * found[None][0], found
    assert found["multiplicity"][1] <= found[None][1], found


@pytest.mark.parametrize(
    "combine, transmission",
    [("restricted", None), ("multiplicative", -8.0)],
)
def bench_complex_inverses_give_the_real_operator(combine, transmission):
    """``local_solver="complex_inverse"`` on a complex problem in real form:
    the operator of the real inverses and its transpose, to rounding."""
    scheme = _helmholtz()
    matvec = _matvec(scheme)
    r = scimba.xp.asarray(
        np.random.default_rng(5).normal(size=scimba.xp.size(scheme._initial_dofs()))
    )
    robin = None if transmission is None else complex_robin(0.0, transmission)
    out = []
    for solver in ("inverse", "complex_inverse"):
        op = Schwarz(
            Subdomains(parts=(2, 2)),
            combine=combine,
            transmission=robin,
            local_solver=solver,
        ).freeze(scheme)
        built = op.build(scheme, None, operator=matvec)
        out.append((np.asarray(built(r)), np.asarray(built.transpose(r))))
    for got, want in zip(out[1], out[0]):
        np.testing.assert_allclose(got, want, atol=1e-10 * np.abs(want).max())


def bench_the_geometric_coarse_space_is_not_robust_to_high_contrast():
    """Channels of 1e6 across the interfaces. Measured (CG iterations):
    contrast 1 / 1e2 / 1e4 / 1e6, CG alone 60 / 285 / 979 / 1728, one level
    22 / 36 / 43 / 48, two levels (geometric) 16 / 25 / 28 / 28. The coarse
    space still helps, but the count grows by 75 %: what GenEO removes."""
    one = [_high_contrast_iterations(c, False) for c in (1.0, 1e6)]
    two = [_high_contrast_iterations(c, True) for c in (1.0, 1e6)]
    assert two[1] < one[1]
    assert two[1] > 1.4 * two[0]  # not robust: the bench GenEO needs


def bench_the_sweep_by_colour_groups_is_the_stacked_sweep(monkeypatch):
    """The multiplicative sweep on :class:`SweepGroups` (one array set per
    colour, local residuals from the operator's rows) equals the stacked sweep
    that applies the operator at every colour: forward and adjoint sweeps, the
    additive application and the preconditioner with its transpose, to
    rounding (solvers NOTES, "Sweep by colour groups")."""
    from scimba_jax.linear_approximation.solvers.schwarz import schwarz as sw
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    scheme = _poisson(16, order=2)
    dofs = scheme._initial_dofs().reshape(-1)
    matvec = level_from_scheme(scheme, dofs).matvec
    rng = np.random.default_rng(4)
    b = scimba.xp.asarray(rng.normal(size=scimba.xp.size(dofs)))
    u = scimba.xp.asarray(rng.normal(size=scimba.xp.size(dofs)))

    def outputs():
        smoother = Schwarz(patches=Subdomains(parts=(2, 2), overlap=1))
        state = smoother.setup(scheme, dofs, matvec=matvec)
        op = smoother.build(scheme, dofs, None, None, operator=matvec)
        values = [
            smoother.smooth(state, u, b, 2, matvec),
            smoother.post_smooth(state, u, b, 2, matvec),
            state.apply(b),
            op(b),
            op.transpose(u),
        ]
        return state, [np.asarray(v) for v in values]

    state, grouped = outputs()
    assert isinstance(state.data, sw.SweepGroups) and state.data.local
    monkeypatch.setattr(sw.Schwarz, "_groups_plan", lambda self, s, m: None)
    state, stacked = outputs()
    assert not isinstance(state.data, sw.SweepGroups)
    for got, reference in zip(grouped, stacked):
        assert np.abs(got - reference).max() < 1e-12 * np.abs(reference).max()


def bench_factors_and_blocks_of_a_krylov_loop_are_row_major():
    """The owned rows of the complex inverses (a numpy ``moveaxis``) and the
    blocks of a vector field (permuted by the assembly) are stored row-major:
    torch kept their strides, and every application copied the whole array
    (a third of an ORAS solve at k = 80). A JAX array always is."""
    scheme = _helmholtz()
    frozen = Schwarz(
        Subdomains(parts=(2, 2)),
        combine="restricted",
        transmission=complex_robin(0.0, -8.0),
        local_solver="complex_inverse",
    ).freeze(scheme)
    _, operator = type(scheme)._linearize_scheme(scheme, scheme._initial_dofs())
    leaves = scimba.tree_util.tree_leaves((frozen.state, operator.blocks))
    assert all(getattr(leaf, "is_contiguous", lambda: True)() for leaf in leaves)


def bench_optimised_restricted_schwarz_beats_ras_as_an_iteration():
    """Stationary ``u += M^-1 (b - A u)`` on 32 x 32, 4 x 4 subdomains,
    overlap 1. Measured to 1e-8: RAS 129 sweeps, ORAS (p = 10) 60; 8 x 8
    subdomains 238 / 108; overlap 2: 86 / 49 and 158 / 90. p = 0 (Neumann)
    diverges (floating subdomains). Under BiCGStab the gain is small, 10 / 8."""
    scheme = _poisson(32, rough=True)
    matvec = _matvec(scheme)
    dofs = scheme._initial_dofs().reshape(-1)
    b = scimba.xp.asarray(np.random.default_rng(3).normal(size=scimba.xp.size(dofs)))
    sweeps = []
    for p in (None, 10.0):
        smoother = Schwarz(
            patches=Subdomains(parts=(4, 4), overlap=1),
            combine="restricted",
            transmission=p,
        )
        state = smoother.setup(scheme, dofs, matvec=matvec)
        _, n_iter, norm = smoother.solve(state, b, matvec, tol=1e-8, max_iter=300)
        assert float(norm) < 1e-8
        sweeps.append(n_iter)
    assert sweeps[1] < 0.6 * sweeps[0]


def bench_geneo_is_robust_to_the_contrast(_channel_rule):
    """Two levels with GenEO (tau = 0.5, up to 12 vectors per subdomain), CG
    iterations: contrast 1 / 1e2 / 1e4 / 1e6, measured 18 / 18 / 18 / 21
    (nev = 10 without tau: 12 / 15 / 15 / 17), against 16 / 25 / 28 / 28 with
    the geometric coarse space."""
    from scimba_jax.linear_approximation.solvers.schwarz import GenEOCoarse

    counts = []
    for contrast in (1.0, 1e6):
        preconditioner = Schwarz(
            patches=_channel_rule,
            combine="additive",
            coarse=GenEOCoarse(_channel_rule, nev=12, tau=0.5),
        )
        solver = LinearKrylov(
            tol=1e-8, preconditioner=preconditioner, max_iter_linear=500
        )
        _, report = EllipticFEscheme.solve(
            _high_contrast_scheme(contrast), solver=solver, return_report=True
        )
        assert bool(report.converged)
        counts.append(int(report.n_linear))
    assert counts[1] < 1.3 * counts[0]
    assert counts[1] < 25  # the geometric coarse space needs 28
