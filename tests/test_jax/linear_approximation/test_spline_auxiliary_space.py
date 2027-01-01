"""The auxiliary space (Hiptmair-Xu) preconditioner of spline H(curl) / H(div).

Small, exact checks only (the iteration counts against the cell size are in
the ``spline_derham_preconditioners`` benchopt family):

* ``Pi`` reproduces the commuting projection of a field whose pull-back lies
  in ``V1`` (a constant field on bilinear patches), and ``Pi^T`` is its
  transpose;
* the patchwise Kronecker mass inverse is the exact inverse on an affine
  patch, and symmetric positive on a curved multipatch layout;
* the preconditioner is symmetric, and PCG converges within a bound on a
  two-level layout, for H(curl) and H(div).
"""

import contextlib
import logging

import jax
import numpy as np
import pytest
import scipy.sparse as sp

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
    SplineMassInverse,
    SplineVectorInterpolation,
    auxiliary_cycles,
    slip_frames,
    spline_auxiliary_space,
)
from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace
from scimba_jax.mapping.macro_mesh import MacroMesh, Segment, macro_mesh_star_polygon
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.mapping.reparametrised import graded_breaks
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm

xp = scimba.xp


class _VectorMass(AbstractWeakForm):
    """``(u, v)`` of a vector field (``MassWeakForm`` multiplies componentwise)."""

    def bilinear_form(self, u, v):
        return u.dot(v)

    def linear_form(self, v):
        return 0.0 * v.dot(v)


_MASS = _VectorMass(dim=2)


def _affine(p, params):
    return params[0:2] + p[0] * params[2:4] + p[1] * params[4:6]


def _curved(p, params):
    return xp.stack(
        [p[0] + 0.2 * p[1] * p[1] + 0.3 * p[0] * p[1], p[1] + 0.1 * xp.sin(3 * p[0])]
    )


def _one_patch(function, params, n, grading=1.0):
    macro = MacroMesh.from_segments([FunctionQuadMapping(function, params)], [])
    g = np.linspace(0.0, 1.0, n + 1) if grading == 1.0 else graded_breaks(n, grading)
    return BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=7), breaks=[(g, g)]
    )


def _star(n):
    g = np.linspace(0.0, 1.0, n + 1)
    macro = macro_mesh_star_polygon(5).as_segments()
    return BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=7), breaks=[(g, g)] * 5
    )


def _assembled(container):
    n = int(container.n_dofs)
    blocks = type(container).element_matrices(container, xp.zeros(n))
    v, r, c = type(container).coo_from_blocks(container, blocks)
    return sp.csr_matrix((np.asarray(v), (np.asarray(r), np.asarray(c))), shape=(n, n))


@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def test_the_interpolation_reproduces_the_commuting_projection(kind):
    """A constant field on bilinear patches pulls back into ``V1``: ``Pi`` is exact.

    Measured: 3e-15 (H(curl)) and 4e-15 (H(div)) on the valence-5 star, p = 2.
    """
    seq = SplineDeRham(_star(2), 2)
    pi = SplineVectorInterpolation(seq, kind, boundary=False)
    field = np.array([1.0, -2.0])
    z = np.tile(field, (seq.n_global("h1"), 1))  # a constant is its own Pi_0
    expected = seq.projection(kind, lambda x: np.tile(field, (x.shape[0], 1)))
    got = np.asarray(pi @ xp.asarray(z))
    assert np.abs(got - expected).max() < 1e-11 * np.abs(expected).max()
    rng = np.random.default_rng(0)
    r = rng.normal(size=seq.n_global(kind))
    w = rng.normal(size=z.shape)
    left = float(np.asarray(pi @ xp.asarray(w)) @ r)
    right = float(np.sum(w * np.asarray(pi.rmatvec(xp.asarray(r)))))
    assert abs(left - right) < 1e-12 * abs(left)


@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def test_the_mass_inverse_is_exact_on_an_affine_patch(kind):
    """``J`` constant and diagonal: ``M = D M_hat D`` exactly (measured 2e-15)."""
    seq = SplineDeRham(_one_patch(_affine, np.r_[0, 0, 2.0, 0, 0, 0.5], 3, 3.0), 3)
    mass = _assembled(seq.container(kind, _MASS, essential=False))
    inverse = SplineMassInverse(seq, kind, boundary=False)
    x = np.random.default_rng(1).normal(size=mass.shape[0])
    back = np.asarray(inverse(xp.asarray(mass @ x)))
    assert np.abs(back - x).max() < 1e-10 * np.abs(x).max()


def test_the_mass_inverse_is_symmetric_positive_on_a_curved_patch():
    """The spectrum of ``B_M M`` is positive and bounded (measured in [0.45, 1.6])."""
    seq = SplineDeRham(_one_patch(_curved, np.zeros(1), 3, 4.0), 2)
    mass = _assembled(seq.container("hcurl", _MASS, essential=False))
    inverse = SplineMassInverse(seq, "hcurl", boundary=False)
    eye = np.eye(mass.shape[0])
    b = np.stack([np.asarray(inverse(xp.asarray(e))) for e in eye], 1)
    assert np.abs(b - b.T).max() < 1e-12 * np.abs(b).max()
    values = np.linalg.eigvals(b @ mass.toarray()).real
    assert values.min() > 0.2 and values.max() < 3.0, (values.min(), values.max())


_FORMS = {
    "hcurl": HcurlWeakForm(dim=2, f=lambda x: xp.zeros(2)),
    "hdiv": HdivWeakForm(dim=2, f=lambda x: xp.zeros(2)),
}


@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def test_the_slip_frames_free_one_direction_and_hold_the_corners(kind):
    """Corners 0; other boundary DOFs ``d d^T``, ``d`` normal (H(curl)) or tangent.

    One curved patch: its 4 corners; the valence-5 star: the 5 vertices of the
    pentagon (the patch junctions on its straight sides are not corners).
    """
    for mesh, corners in ((_one_patch(_curved, np.zeros(1), 3), 4), (_star(2), 5)):
        seq = SplineDeRham(mesh, 2)
        frames = slip_frames(seq, kind)
        boundary = np.zeros(seq.n_global("h1"), bool)
        boundary[seq.boundary_dofs("h1")] = True
        held = np.abs(frames).sum(axis=(1, 2)) == 0.0
        assert held.sum() == corners and np.all(boundary[held])
        assert np.allclose(frames[~boundary], np.eye(2))
        kept = boundary & ~held
        assert np.allclose(frames[kept] @ frames[kept], frames[kept])  # projectors
        assert np.allclose(np.trace(frames[kept], axis1=1, axis2=2), 1.0)  # rank 1
    # the unit square: DOF (0, 1) (C order) sits on the side x = 0
    seq = SplineDeRham(_one_patch(_affine, np.r_[0, 0, 1.0, 0, 0, 1.0], 3), 2)
    frames = slip_frames(seq, kind)
    free = np.array([1.0, 0.0]) if kind == "hcurl" else np.array([0.0, 1.0])
    assert np.allclose(frames[1], np.outer(free, free))


@contextlib.contextmanager
def _compiles():
    """Count the programs JAX compiles inside the block (``jax_log_compiles``)."""
    names = []

    class _Handler(logging.Handler):
        def emit(self, record):
            if "Compiling" in record.getMessage():
                names.append(record.getMessage())

    handler, logger = _Handler(), logging.getLogger("jax")
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(handler)
    try:
        yield names
    finally:
        logger.removeHandler(handler)
        jax.config.update("jax_log_compiles", previous)


def _field_t_junction(cells, graded=True):
    """The affine T-junction with B-spline field maps of ``cells`` knot spans each.

    Unequal ``cells`` give patch maps of unequal array shapes, as the patches
    of a flux-aligned mesh (one ``FieldPatchMapping`` per fitted surface).
    """

    def field(params, k):
        g = np.linspace(0.0, 1.0, k + 1)
        u, v = np.meshgrid(g, g, indexing="ij")
        corner = np.asarray(params[0:2])
        points = corner + u[..., None] * params[2:4] + v[..., None] * params[4:6]
        return FieldPatchMapping(FieldSpace.uniform("bspline", (1, 1), (k, k)), points)

    maps = [
        field(np.r_[0, 0, 0.5, 0, 0, 1], cells[0]),
        field(np.r_[1.0, 0.0, 0, 0.5, -0.5, 0], cells[1]),
        field(np.r_[0.5, 0.5, 0.5, 0, 0, 0.5], cells[2]),
    ]
    segments = [
        Segment(0, 1, (0, 1), 1, 2, (0, 1), False),
        Segment(0, 1, (1, 2), 2, 3, (0, 1), False),
        Segment(1, 1, (0, 1), 2, 0, (0, 1), True),
    ]
    unit = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    macro = MacroMesh.from_segments(
        maps, segments, [(np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0])), unit, unit]
    )

    def layout(n):
        g = np.linspace(0.0, 1.0, n + 1)
        if graded:  # every patch map reparametrised
            half = 0.5 * graded_breaks(n // 2, 2.0)
            g = np.r_[half, 1.0 - half[::-1][1:]]
        breaks = [(g, np.r_[0.5 * g, 0.5 + 0.5 * g[1:]]), (g, g), (g, g)]
        return BlockStructuredMesh(
            macro, None, UnitSquareTensorized(dim=2, order=5), breaks=breaks
        )

    return layout


def test_the_set_up_compiles_as_many_programs_whatever_the_patch_shapes():
    """Patch maps of 2 / 2 / 2, then 2 / 3 / 5 knot spans (p = 2, fine 4, 2 levels).

    Every reading of the patch maps at set-up (the container's cell geometry,
    the frames, ``Pi`` and the mass inverse) goes through padded field maps:
    after the equal shapes, the unequal ones compile no map program again
    (measured 0; before, the map programs again for every new patch shape
    and point bucket, which on the 14 patches of JET was 99 s of the H(curl)
    container's set-up). The
    other new programs are the container's patch groups (shape-dependent by
    design).
    """
    found = {}
    for cells in ((2, 2, 2), (2, 3, 5)):
        layout = _field_t_junction(cells)
        with _compiles() as names:
            container = SplineDeRham(layout(4), 2).container("hcurl", _FORMS["hcurl"])
            cycles = auxiliary_cycles(layout, 2, 4, 2)
            spline_auxiliary_space(layout, 2, "hcurl", 4, 2, container, cycles=cycles)
        found[cells] = [n for n in names if "jit(_jets)" in n or "_jacobian_at" in n]
    assert found[(2, 2, 2)] and not found[(2, 3, 5)], found


def _h1_strips_solve(layout, n):
    """Set-up and solve of the spline H1 multigrid (strips), fine ``n``, 2 levels."""
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import CellStrips, Schwarz
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    form = LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1))
    held = {}

    def make(m):
        m = int(m[0])
        if m not in held:
            held[m] = SplineDeRham(layout(m), 2).container("h1", form)
        return held[m]

    hierarchy = build_hierarchy_structured(make, (n, n), 2, coarse_blocks="galerkin")
    smoother = Schwarz(patches=CellStrips(), combine="multiplicative")
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    held[n].solve_linear(tol=1e-10, cg_solver="lax", preconditioner=mg)


def _asp_set_up(layout, n):
    """Set-up of the H(curl) ASP, fine ``n``, 2 levels."""
    container = SplineDeRham(layout(n), 2).container("hcurl", _FORMS["hcurl"])
    spline_auxiliary_space(layout, 2, "hcurl", n, 2, container).build()


@pytest.mark.parametrize("run", [_h1_strips_solve, _asp_set_up])
def test_the_set_up_and_solve_compile_as_many_programs_at_two_refinements(run):
    """H1 multigrid (strips, set-up and solve) or ASP set-up, fine 4 then 8 (2 levels).

    Cold compile caches for each (after one run at fine 2 for the process's
    one-time programs). The set-up kernels evaluate their batches in chunks
    of ``MAXIMUM`` points (``padded_call``, the smallest bucket): every batch
    has one shape and both refinements compile the same programs. Per extra
    level: the Galerkin projection (1) and, in the ASP's Chebyshev cycles,
    the power iterations (2) (``notes/spline_auxiliary_space.md``). The ASP
    runs on one curved patch (its T-junction: the benchmark of the same
    name), the H1 multigrid across a T-junction.
    """
    if run is _asp_set_up:

        def layout(n):
            return _one_patch(_curved, np.zeros(1), n)

    else:
        layout = _field_t_junction((2, 3, 5), graded=False)
    run(layout, 2)
    counts = {}
    for n in (4, 8):
        jax.clear_caches()
        with _compiles() as names:
            run(layout, n)
        counts[n] = len(names)
    assert counts[4] == counts[8] > 0, counts


def test_the_set_up_compiles_as_many_programs_whatever_the_levels():
    """Cold set-up, 2 against 3 levels (fine 8 cells, curved patch, p = 2).

    The preconditioner's own set-up (frames, ``Pi``, mass inverse, slip cycle,
    bounds): the same programs (measured 8 / 8). The whole set-up, H1
    hierarchies included: measured 39 / 44, one level adds 5 programs of the
    H1 infrastructure (the stored geometry of the patch meshes 2, the
    Galerkin projection 1, the power iteration of the Chebyshev smoother of
    each hierarchy 2); bounded at 6 per level.
    """

    def layout(n):
        return _one_patch(_curved, np.zeros(1), n)

    seq = SplineDeRham(layout(8), 2)
    container = seq.container("hcurl", _FORMS["hcurl"])
    own, whole = {}, {}
    for levels in (2, 3):
        cycles = auxiliary_cycles(layout, 2, 8, levels)
        jax.clear_caches()
        with _compiles() as names:
            spline_auxiliary_space(
                layout, 2, "hcurl", 8, levels, container, cycles=cycles
            )
        own[levels] = len(names)
        jax.clear_caches()
        with _compiles() as names:
            spline_auxiliary_space(layout, 2, "hcurl", 8, levels, container)
        whole[levels] = len(names)
    assert own[2] == own[3], own
    assert whole[3] - whole[2] <= 6, whole


@pytest.mark.parametrize("finest_only", [True, False])
def test_a_set_up_cycle_on_its_levels_matrices_is_the_same_cycle(finest_only):
    """``MG.with_matrix_levels``: the levels as sparse matrices (the
    containers' tables released), the constrained DOFs kept; one cycle equals
    the scheme cycle to rounding (measured 1e-15 relative)."""
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.linear_approximation.transfer.sparse import MatrixLevel
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    layout = _field_t_junction((2, 2, 2), graded=False)
    form = LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1))
    hierarchy = build_hierarchy_structured(
        lambda m: SplineDeRham(layout(int(m[0])), 2).container("h1", form),
        (4, 4),
        2,
        coarse_blocks="galerkin",
    )
    mg = MG(hierarchy, DampedJacobiSmoother(omega=0.6))
    matrices = mg.with_matrix_levels(finest_only)
    levels = matrices.hierarchy.levels
    assert isinstance(levels[-1], MatrixLevel)
    assert isinstance(levels[0], MatrixLevel) != finest_only
    held = hierarchy.finest.constrained
    assert held is not None and np.array_equal(levels[-1].constrained, held)
    r = xp.asarray(np.random.default_rng(0).normal(size=hierarchy.finest.n_dofs))
    one, two = np.asarray(mg.build()(r)), np.asarray(matrices.build()(r))
    assert np.abs(one - two).max() < 1e-12 * np.abs(one).max()


# -- nested segments (notes/spline_segments_nested_c1_plan.md, S3) ---------------------


def _nested_t_junction(macro):
    """``n -> [(g_n, g_2n), (g_2n, g_2n), (g_n, g_n)]``: B finer than A and C
    along its two segments (two nested segments meeting at the T-point)."""

    def layout(n):
        g, g2 = np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, 2 * n + 1)
        return BlockStructuredMesh(
            macro,
            None,
            UnitSquareTensorized(dim=2, order=6),
            breaks=[(g, g2), (g2, g2), (g, g)],
        )

    return layout


@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def test_on_a_nested_segment_pi_reads_the_fine_trace_through_the_insertion(kind):
    """A linear field on the affine T-junction (B refined along its segments):
    ``Pi`` reproduces the commuting projection (measured 8e-16 to 1.5e-15,
    p = 2, 3), its transpose is ``Pi^T``. With the fine H1 trace DOFs left out
    of the sources (``z = 0`` there) the error was 0.17 to 0.40."""
    from test_jax.linear_approximation.test_spline_hodge import _t_junction_affine

    seq = SplineDeRham(_nested_t_junction(_t_junction_affine().macro)(2), 2)
    assert seq.extraction["h1"].rows is not None  # weighted rows: nested
    pi = SplineVectorInterpolation(seq, kind, boundary=False)

    def field(x):
        return np.stack(
            [1.0 + 0.3 * x[:, 0] - 0.7 * x[:, 1], -2.0 + 0.5 * x[:, 0] + 0.2 * x[:, 1]],
            1,
        )

    z = np.stack(
        [seq.projection("h1", lambda x, c=c: field(x)[:, c : c + 1]) for c in range(2)],
        1,
    )
    expected = seq.projection(kind, field)
    got = np.asarray(pi @ xp.asarray(z))
    assert np.abs(got - expected).max() < 1e-12 * np.abs(expected).max()
    rng = np.random.default_rng(0)
    r = rng.normal(size=seq.n_global(kind))
    w = rng.normal(size=z.shape)
    left = float(np.asarray(pi @ xp.asarray(w)) @ r)
    right = float(np.sum(w * np.asarray(pi.rmatvec(xp.asarray(r)))))
    assert abs(left - right) < 1e-12 * abs(left)


def test_on_a_nested_segment_the_mass_inverse_stays_bounded():
    """The fine side's weighted trace DOFs are left out of the patch blocks:
    ``kappa(B M)`` of the H(curl) mass inverse on the warped nested
    T-junction, p = 2, n = 2 / 4 / 8: 2.93 / 2.94 / 2.96 (matching mesh
    2.09 / 2.09 / 2.13; H1 4.81 / 4.64 / 4.59 against 1.83 / 1.67 / 1.65;
    p = 3 H(curl) 3.37 / 3.29 / 3.30 against 2.47 / 2.33 / 2.34): bounded in
    ``h``, a constant about 1.4x (vector) and 3x (H1) the matching one."""
    from test_jax.linear_approximation.test_spline_derham_multipatch import _macro

    layout = _nested_t_junction(_macro("tjunction"))
    kappas = []
    for n in (2, 4):
        seq = SplineDeRham(layout(n), 2)
        mass = _assembled(seq.container("hcurl", _MASS, essential=False)).toarray()
        inverse = SplineMassInverse(seq, "hcurl", boundary=False)
        eye = np.eye(mass.shape[0])
        b = np.stack([np.asarray(inverse(xp.asarray(e))) for e in eye], 1)
        assert np.abs(b - b.T).max() < 1e-12 * np.abs(b).max()
        values = np.linalg.eigvals(b @ mass).real
        assert values.min() > 0.5
        kappas.append(values.max() / values.min())
    assert max(kappas) < 3.5 and abs(kappas[1] - kappas[0]) < 0.1, kappas


def test_on_a_nested_segment_the_auxiliary_space_counts_are_the_matching_ones():
    """PCG (1e-8) of ``curl curl + 1`` on the warped T-junction, p = 2, n = 4
    (2 levels): 7 iterations, as the matching mesh (7). Bounded here at 10;
    the flatness in ``h`` (n = 4 / 8 / 16, H(div), p = 3): the benchmark of
    the same name."""
    from test_jax.linear_approximation.test_spline_derham_multipatch import _macro

    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    layout = _nested_t_junction(_macro("tjunction"))
    n, levels = 4, 2
    seq = SplineDeRham(layout(n), 2)
    container = seq.container("hcurl", _FORMS["hcurl"])
    level = level_from_scheme(container)
    apply = spline_auxiliary_space(layout, 2, "hcurl", n, levels, container).build()
    free = np.ones(level.n_dofs)
    free[seq.boundary_dofs("hcurl")] = 0.0
    b = xp.asarray(np.random.default_rng(4).normal(size=level.n_dofs) * free)
    _, its, _ = cg_lax(
        level.matvec, b, tol=1e-8 * float(xp.linalg.norm(b)), precond=apply
    )
    assert 0 < int(its) <= 10, int(its)
