"""Performance guards: machine-independent quantities of a few reference set-ups.

Wall times depend on the machine; the NUMBER of XLA compilations and the
multigrid iteration counts do not. A cold run's time is mostly compilation
(``CLAUDE.md``, "Compilation: mesurer avant de supposer"), so a program that
starts compiling per patch, per level or per call shows here first, as does
a smoother or a transfer that converges worse. Thresholds are the counts
measured on 2026-11-02 (branch perf/cold-compile) with a small margin; a
failure names the set-up and the phase. If a change raises a count on
purpose, update the threshold in the same commit and say why.

Wall times are tracked by ``benchmarks/perf_tracking/track.py`` (README
there).
"""

import collections
import contextlib
import logging
import pathlib
import sys

import jax
import numpy as np
import pytest

import scimba

xp = scimba.xp

_BENCH = pathlib.Path(__file__).resolve().parents[2] / "benchmarks" / "benchmarks_jax"


class _CompileCounter(logging.Filter):
    """Counts ``Compiling`` events of JAX's pxla logger, per phase."""

    def __init__(self):
        super().__init__()
        self.phase = "start"
        self.counts = collections.Counter()

    def filter(self, record):
        if "Compiling" in record.getMessage():
            self.counts[self.phase] += 1
        return False


@contextlib.contextmanager
def _counting():
    """Every compilation inside the block counted, from empty in-memory caches."""
    counter = _CompileCounter()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    saved = jax.config.jax_log_compiles
    scimba.clear_caches()
    jax.config.update("jax_log_compiles", True)
    logger.addFilter(counter)
    try:
        yield counter
    finally:
        logger.removeFilter(counter)
        jax.config.update("jax_log_compiles", saved)


def _check(name, counter, limits):
    print(f"{name}: compilations {dict(counter.counts)}")  # read with -s
    for phase, limit in limits.items():
        got = counter.counts[phase]
        assert got <= limit, (
            f"{name}, phase {phase!r}: {got} compilations, at most {limit} expected "
            "(a program compiled per patch, level or call?). Measure the sites "
            "with a logging filter on jax._src.interpreters.pxla (CLAUDE.md)."
        )


# ── 1. The multi-patch disk (geometries_2d row 4: Nitsche patches, MG) ──────


def test_multi_patch_disk_compiles_and_iterations():
    """Five Nitsche patches, Q2, 1 445 DOFs, mg-jacobi on 3 levels.

    Measured 2026-11-02: set-up 79 compilations, solves 3, 29 iterations
    (34 with the Nitsche length ``min |K| / |F|`` of 2026-09-25, which took
    the 105 125-DOF disk from 31 to 38 iterations: dg NOTES).
    """
    sys.path.insert(0, str(_BENCH / "geometries_2d"))
    try:
        from benchmark_utils import geometries
    finally:
        sys.path.pop(0)
    _, build = geometries.CASES[3]
    original = geometries._preconditioner
    with _counting() as counter:

        def preconditioner(*args, **kwargs):
            counter.phase = "setup"
            try:
                return original(*args, **kwargs)
            finally:
                counter.phase = "solves"

        geometries._preconditioner = preconditioner
        try:
            result = geometries.measure(build, 8, "fem", 2, "mg-jacobi", n_levels=3)
        finally:
            geometries._preconditioner = original
    print(f"multi-patch disk: {result['n_iter']} iterations")
    assert result["n_iter"] <= 30, f"multi-patch disk: {result['n_iter']} iterations"
    _check("multi-patch disk", counter, {"setup": 88, "solves": 5})


# ── 2. A C^1 container with a pole (polar disk, HB, MG) ─────────────────────


def test_c1_pole_container_compiles_and_iterations():
    """Three polar sectors, C^1 pole, 2 then 4 cells per side, MG-CG.

    Measured 2026-11-02: set-up 129 compilations, solve 3, 14 iterations.
    """
    from scimba_jax.linear_approximation.solvers import smoothers
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
    from test_jax.linear_approximation import test_singular_points as sp

    sp._EXTRACTIONS.clear()
    with _counting() as counter:
        counter.phase = "setup"
        hierarchy = build_hierarchy_structured(
            lambda n: sp._container(sp._DISK, n[0], "poisson", pole="c1"), (4,), 2
        )
        fine = hierarchy.finest
        smoother = smoothers.DampedJacobiSmoother(omega=2.0 / 3.0)
        precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
        b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
        counter.phase = "solve"
        _, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=precond)
        n_iter = int(n_iter)
    print(f"C^1 pole container: {n_iter} iterations")
    assert n_iter <= 15, f"C^1 pole container: {n_iter} iterations"
    _check("C^1 pole container", counter, {"setup": 140, "solve": 5})


# ── 3. A time step (CG-FEM, Pareschi-Russo, on a two-patch container) ───────


def test_time_steps_compile_once():
    """Three implicit steps, then three more: the second loop compiles nothing.

    Measured 2026-11-02: set-up 62 compilations, first loop 3, second 0.
    """
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEschemeContainer,
    )
    from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
    from scimba_jax.time_discrete.butcher_tableau import build_pareschi_russo_tableau
    from test_jax.linear_approximation import test_time_discrete_fe_container as td

    with _counting() as counter:
        counter.phase = "setup"
        scheme = TimeDiscreteFEschemeContainer(
            td._FORM,
            td._lagrange_container(),
            build_pareschi_russo_tableau(),
            0.01,
            solver=NewtonKrylov(tol=1e-13),
            dirichlet_factory=td._datum,
        )
        start = scheme.initialize(td._u0)
        counter.phase = "first loop"
        end, _ = scheme.solve(start, 0.0, 3, no_tqdm=True)
        counter.phase = "second loop"
        scheme.solve(end, 0.03, 3, no_tqdm=True)
    _check(
        "time steps",
        counter,
        {"setup": 68, "first loop": 5, "second loop": 0},
    )


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-q", "-s"])


# ── 4. Many one-cell patches (Hermite-Bezier elements): size of the program ──


def _grid_container(n):
    """``n x n`` Hermite-Bezier elements of the unit square, Dirichlet on the sides."""
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "linear_approximation"))
    try:
        import test_hermite_bezier_blocks as hb
    finally:
        sys.path.pop(0)
    from scimba_jax.mapping.macro_mesh import MacroMesh

    points = np.array([[i / n, j / n] for i in range(n + 1) for j in range(n + 1)])
    cells = np.array(
        [
            [i * (n + 1) + j, (i + 1) * (n + 1) + j, i * (n + 1) + j + 1]
            + [(i + 1) * (n + 1) + j + 1]
            for i in range(n)
            for j in range(n)
        ]
    )
    macro = MacroMesh.from_lagrange(points, cells, 1)
    return hb._container(macro, 1, hb._cubic, hb._cubic_source)


def test_the_solve_program_does_not_grow_with_the_number_of_patches():
    """Leaves and operations of the compiled solve stay those of one group.

    Measured 2026-11-04: at 3096 JET elements the solve was 46k arguments and
    84k ``broadcast_in_dim`` (230 MB of StableHLO, 6 GB to compile); the patches
    cross the trace stacked by group (``GroupedSchemes``, ``StackedArrays``),
    the Dirichlet partners are a table per multiplicity, and one-cell patches
    carry no reference products.
    """
    from scimba_jax.linear_approximation.solvers.newton import (
        LinearKrylov,
    )

    small, large = _grid_container(6), _grid_container(8)
    leaves = [len(scimba.tree_util.tree_leaves(c)) for c in (small, large)]
    assert leaves[0] == leaves[1], leaves

    def text(container):
        solver = LinearKrylov(tol=1e-10, cg_solver="lax", max_iter_linear=50)
        cls = type(container)
        from scimba_jax.linear_approximation.solvers.base import (
            solve_with_implicit_diff,
        )

        def f(sch, d):
            return solve_with_implicit_diff(
                solver,
                cls._make_assembly_fn(),
                None,
                cls._make_jvp_base_fn(),
                cls._make_linearize_fn(),
                sch,
                d,
                None,
            )

        return scimba.jit(f).lower(container, container._initial_dofs()).as_text()

    sizes = [text(c).count("broadcast_in_dim") for c in (small, large)]
    assert sizes[1] <= sizes[0] + 20, sizes  # not per patch


# ── 5. A C^1 B-spline container solved through MG (weighted E) ──────────────


def test_a_weighted_container_solve_compiles_once_and_its_transfers_are_assembled():
    """Four C^1 annulus sectors, cubic B-splines, 3 levels, ``container.solve``.

    The transfers through the weighted ``E`` are one sparse matrix each
    (``ConformingPatchTransfer.global_values``), and the first solve is one
    program: storing the solution in the patches is a host product
    (``ExtractionOperator.apply``), not ten eager programs per patch size.
    Measured 2026-11-05: first solve 2 compilations (47 with neither of the
    two), 23 iterations.
    """
    from scimba_jax.linear_approximation.solvers import smoothers
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
    from test_jax.linear_approximation import test_solvers_through_extraction as ex

    with _counting() as counter:
        counter.phase = "setup"
        hierarchy = build_hierarchy_structured(
            lambda n: ex._container("bs", n[0]), (8,), 3, coarse_blocks="galerkin"
        )
        assert all(t.global_values is not None for t in hierarchy.transfers)
        mg = MG(hierarchy, smoothers.DampedJacobiSmoother(omega=2.0 / 3.0))
        solver = LinearKrylov(
            tol=1e-10, cg_solver="lax", preconditioner=mg, max_iter_linear=500
        )
        counter.phase = "solve"
        _, report = hierarchy.finest.scheme.solve(solver=solver, return_report=True)
    n_iter = int(report.n_linear)
    print(f"weighted container: {n_iter} iterations")
    assert n_iter <= 30, f"weighted container: {n_iter} iterations"
    _check("weighted container", counter, {"solve": 3})


# ── 6. Programs independent of the refinement (multi-structure C^1 container) ─


def _strip_hierarchy(top):
    """Two levels of the four-patch C^1 strip, ``top`` times its cells at the finest."""
    from scimba_jax.linear_approximation.basis.continuity import (
        VariablesPatchSpace,
        block_interfaces,
        continuity_extraction,
    )
    from scimba_jax.linear_approximation.galerkin.fem import (
        conforming_block_fe_scheme as conforming,
    )
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        BlockStructuredMesh,
        physical_boundary_sides,
    )
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
    from test_jax.linear_approximation import test_shared_stable_probe as sp

    macro = sp.strip_macro()
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: 1.0 + x[..., :1]))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(lambda x: x[..., :1] * x[..., 1:]))

    def level(n):
        k = n[0]
        cells = [(2 * k, 2 * k), (2 * k, 2 * k), (3 * k, 2 * k), (3 * k, 2 * k)]
        block = BlockStructuredMesh(macro, cells, UnitSquareTensorized(2, 4))
        schemes = [
            EllipticFEscheme(
                model,
                sp._space(mesh),
                boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            )
            for p, mesh in enumerate(block.meshes)
        ]
        extraction, _ = continuity_extraction(
            [VariablesPatchSpace(s.variables) for s in schemes],
            block_interfaces(block, 1),
            priority=conforming.dirichlet_priority(schemes),
        )
        return conforming.ConformingBlockStructuredFEscheme(
            block, schemes, extraction=extraction
        )

    return build_hierarchy_structured(level, (top,), 2, coarse_blocks="galerkin")
