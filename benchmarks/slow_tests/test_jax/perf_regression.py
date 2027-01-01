"""Slow runs moved from tests/test_jax/test_perf_regression.py (each took more than 10 s)."""

from test_jax.test_perf_regression import _check, _counting, _strip_hierarchy


def bench_the_programs_do_not_depend_on_the_refinement():
    """The same compilations for one refinement and the next (C^1, two shapes).

    Four cubic B-spline patches of two shapes glued C^1 (generic builder),
    two levels, Chebyshev over additive Schwarz, MG-CG. The set-up's and the
    solve's programs have fixed shapes or one per level (perf pass 4, user
    rule: the compile count does not grow with the cells). Measured
    2026-11-07: 70 set-up programs and 1 solve at both refinements (158 and 1
    before the pass: eager set-up ops, per-structure probes).
    """
    from scimba_jax.linear_approximation.solvers import smoothers
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains

    counts = []
    for top in (2, 4):
        with _counting() as counter:
            counter.phase = "setup"
            hierarchy = _strip_hierarchy(top)
            smoother = smoothers.ChebyshevSmoother(
                lower_fraction=None,
                inner=Schwarz(patches=Subdomains(overlap=1), combine="additive"),
            )
            mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
            solver = LinearKrylov(
                tol=1e-10, cg_solver="lax", preconditioner=mg, max_iter_linear=200
            )
            counter.phase = "solve"
            hierarchy.finest.scheme.solve(solver=solver)
        counts.append(dict(counter.counts))
    print(f"refinement guard: {counts}")
    _check("refinement guard", counter, {"setup": 75, "solve": 2})
    for phase in ("setup", "solve"):
        assert abs(counts[1][phase] - counts[0][phase]) <= 1, (
            f"phase {phase!r}: {counts[0][phase]} then {counts[1][phase]} programs "
            "when the cells double (a program per shape: pad to a fixed chunk, "
            "or batch on the host)"
        )
