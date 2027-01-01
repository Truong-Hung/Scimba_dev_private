"""The generic C^1 builder's weights under a traced geometry (plan Q5).

``traced_continuity_extraction`` keeps the reference build's structure
(clusters, masters, pattern) and recomputes the weights from the traced
jets of the patch maps (``W = -C_S^-1 C_M`` per cluster). Geometries: an
annulus in two sectors whose cut angles move (the change of parameter
across the interface is affine, its ratio changes with the widths), and a
2 x 2 grid cut from one warp whose breaks move (a vertex in four patches).
Checked: the traced ``E`` equals the numpy builder's at the reference and
at a perturbed geometry (same masters); the glued functions are C^1 there;
a geometry that breaks the gluing class, or the sides' matching, fails the
guard and gives NaN weights, member by member under ``vmap``; the
derivative of a functional of the solve against central differences; a
batch of two geometries is one program (CLAUDE.md batch rule).
"""

import logging

import numpy as np
import pytest
from test_jax.linear_approximation.test_continuity_g1 import (
    _side,
    _space,
    _two_patches,
    _warped,
)

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    _match_points,
    _physical_jets,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.traced_continuity import (
    assert_valid,
    replace_leaves,
    traced_continuity_extraction,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_annulus_sectors
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

jax_only = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="derivatives and batches of the solve: JAX"
)

ANGLES = np.array([0.2, 0.9, 2.1])  # two sectors, 40 and 69 degrees
BREAKS = np.array([0.45, 0.55])  # the grid's interior breaks in x and y


def _annulus(t):
    """The two sectors with the cuts moved by ``t`` (middle cut, last cut)."""
    t = np.asarray(t, dtype=float)
    return macro_mesh_annulus_sectors(1.0, 2.0, ANGLES + np.array([0.0, t[0], t[1]]))


def _annulus_maps(macro, t):
    """The sector maps at ``t`` (traceable), the reference's structure."""
    angles = xp.asarray(ANGLES) + xp.concatenate([xp.zeros((1,)), t])
    return [
        FunctionQuadMapping(
            m.function,
            xp.concatenate([xp.asarray([1.0, 2.0]), angles[k : k + 2]]),
        )
        for k, m in enumerate(macro.mappings)
    ]


def _boxes(t, lib):
    bx = lib.stack([0.0 * t[0], BREAKS[0] + t[0], 1.0 + 0.0 * t[0]])
    by = lib.stack([0.0 * t[1], BREAKS[1] + t[1], 1.0 + 0.0 * t[1]])
    return [
        lib.stack([bx[i], bx[i + 1], by[j], by[j + 1]]) for i in (0, 1) for j in (0, 1)
    ]


def _grid(t):
    """2 x 2 patches of one warp (``_warped``), the breaks moved by ``t``."""
    t = np.asarray(t, dtype=float)
    bx = [0.0, BREAKS[0] + t[0], 1.0]
    by = [0.0, BREAKS[1] + t[1], 1.0]
    nodes = np.array(
        [
            np.asarray(_warped(xp.zeros(2), xp.asarray([a, a, b, b])))
            for a in bx
            for b in by
        ]
    )
    cells = np.array([[v, v + 1, v + 3, v + 4] for v in (0, 1, 3, 4)])
    maps = [FunctionQuadMapping(_warped, box) for box in _boxes(t, np)]
    return MacroMesh(nodes, cells, 1, maps, ["warped"] * 4)


def _grid_maps(macro, t):
    return [FunctionQuadMapping(_warped, box) for box in _boxes(t, xp)]


GEOMETRIES = {"annulus": (_annulus, _annulus_maps), "grid": (_grid, _grid_maps)}

# (geometry, space, cells per patch side, max_cluster): the B-spline case is
# cut by the nested dissection (three clusters, a separator).
CASES = [("annulus", "hb1", 1, 48), ("annulus", "bs", 3, 8), ("grid", "hb1", 1, 48)]


def _patches(macro, kind, n, storage=False):
    block = BlockStructuredMesh(
        macro, n, UnitSquareTensorized(dim=2, order=4), storage=storage
    )
    spaces = [_space(mesh, kind) for mesh in block.meshes]
    return block, spaces, [VariablesPatchSpace(v) for v in spaces]


def _gradient_jumps(patches, interfaces, extraction, n_points=40, seed=0):
    """Largest relative jump of the physical gradient of a random glued field."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((extraction.n_global, 1))
    parts = [np.asarray(c)[:, 0] for c in extraction.apply(xp.asarray(g))]
    out = 0.0
    for spec in interfaces:
        a, b = patches[spec.patch_a], patches[spec.patch_b]
        y_a = _side(spec.side_a, rng.random(n_points))
        x_a, _, _ = a.map_jets(y_a)
        y_b = _match_points(b, spec.side_b, x_a)
        jets = []
        for patch, part, y in (
            (a, parts[spec.patch_a], y_a),
            (b, parts[spec.patch_b], y_b),
        ):
            cols, values = patch.basis_jets(y, 1)
            _, jac, hess = patch.map_jets(y)
            phys = _physical_jets(values, jac, hess, 2, 1)
            jets.append(np.einsum("mrw,mw->mr", phys, part[cols])[:, 1:])
        out = max(out, np.abs(jets[0] - jets[1]).max() / np.abs(jets[0]).max())
    return out


@pytest.fixture(scope="module", params=CASES, ids=lambda c: "-".join(map(str, c)))
def built(request):
    geometry, kind, n, max_cluster = request.param
    make, maps_of = GEOMETRIES[geometry]
    macro = make(np.zeros(2))
    block, _, patches = _patches(macro, kind, n)
    interfaces = block_interfaces(block, 1)
    traced, report = traced_continuity_extraction(
        patches, interfaces, max_cluster=max_cluster
    )
    return {
        "case": request.param,
        "macro": macro,
        "patches": patches,
        "interfaces": interfaces,
        "traced": traced,
        "report": report,
        "maps_of": maps_of,
        "make": make,
    }


def _maps_at(built, t):
    new = built["maps_of"](built["macro"], xp.asarray(t, dtype=float))
    traced = built["traced"]
    return [
        replace_leaves(a, built["macro"].mappings, new) for a in traced.reference_maps
    ]


def test_the_traced_e_is_the_builders_at_the_reference_and_after_a_move(built):
    """At ``t = 0`` and at a moved geometry (built again by the numpy builder,
    same masters): measured gaps 3e-15 to 8e-15, weights that moved by 0.6."""
    geometry, kind, n, max_cluster = built["case"]
    traced, patches = built["traced"], built["patches"]
    reference, _ = continuity_extraction(
        patches, built["interfaces"], max_cluster=max_cluster
    )
    assert abs(traced.extraction.matrix() - reference.matrix()).max() < 1e-12
    e0, guard = traced(_maps_at(built, np.zeros(2)))
    assert bool(guard["valid"])
    assert abs(e0.matrix() - reference.matrix()).max() < 1e-12
    if max_cluster < 48:
        assert len(built["report"].leaves) > 1  # the dissection was exercised
    t = np.array([0.15, -0.1]) if geometry == "annulus" else np.array([0.1, -0.08])
    _, _, moved = _patches(built["make"](t), kind, n)
    rebuilt, _ = continuity_extraction(
        moved, built["interfaces"], max_cluster=max_cluster
    )
    assert np.array_equal(rebuilt.masters.array, reference.masters.array)
    e1, guard = traced(_maps_at(built, t))
    assert_valid(guard)
    assert abs(rebuilt.matrix() - reference.matrix()).max() > 1e-2  # E did move
    assert abs(e1.matrix() - rebuilt.matrix()).max() < 1e-12
    # C^1 at the moved geometry, read through the moved patches' own jets
    jump = _gradient_jumps(moved, built["interfaces"], e1)
    assert jump < 1e-12, jump


@pytest.fixture(scope="module")
def pair():
    macro = _two_patches(glued=True)
    block, _, patches = _patches(macro, "hb1", 2)
    traced, _ = traced_continuity_extraction(patches, block_interfaces(block, 1))
    right = macro.mappings[1]
    rng = np.random.default_rng(3)
    kink = np.zeros(right.coefficients.shape)
    kink[1, 1:-1] = rng.uniform(-1.0, 1.0, kink[1, 1:-1].shape)
    shift = np.zeros(right.coefficients.shape)
    shift[..., 1] = 1.0

    def maps(t, s):
        coefficients = right.coefficients + t * xp.asarray(kink) + s * xp.asarray(shift)
        new = replace_leaves(right, right.coefficients, coefficients)
        return [
            replace_leaves(a, list(macro.mappings), [macro.mappings[0], new])
            for a in traced.reference_maps
        ]

    return traced, maps


def test_a_geometry_outside_the_references_class_fails_the_guard(pair):
    """A kink (0.05 on the second row) or sides that no longer meet (1e-4):
    the guard fails, the weights are NaN; the reference passes."""
    traced, maps = pair
    _, guard = traced(maps(0.0, 0.0))
    assert_valid(guard)
    e, guard = traced(maps(0.05, 0.0))
    assert not bool(guard["valid"]) and float(guard["residual"]) > 1e-6
    assert np.all(np.isnan(np.asarray(e.weights[0])[: e.n_weighted[0]]))
    with pytest.raises(ValueError, match="new reference"):
        assert_valid(guard)
    _, guard = traced(maps(0.0, 1e-4))
    assert not bool(guard["valid"]) and float(guard["matching"]) > 1e-6


@jax_only
def test_the_guard_is_per_member_of_a_batch(pair):
    traced, maps = pair

    def weights(t):
        e, guard = traced(maps(t, 0.0))
        return e.weights[0], guard["valid"]

    w, valid = scimba.jit(scimba.vmap(weights))(xp.asarray([0.0, 0.05]))
    assert bool(valid[0]) and not bool(valid[1])
    assert np.all(np.isfinite(np.asarray(w[0])))
    assert np.all(np.isnan(np.asarray(w[1])))


# ── Through the solve: derivative and batch ────────────────────────────────


def _zero(x):
    return 0.0 * x[..., 0:1]


def _source(x):
    return 1.0 + x[..., 0:1] * x[..., 1:2]


@pytest.fixture(scope="module")
def problem():
    """The two sectors, bicubic HB glued C^1, Dirichlet on the whole boundary."""
    macro = _annulus(np.zeros(2))
    block, spaces, patches = _patches(macro, "hb1", 1)
    traced, _ = traced_continuity_extraction(patches, block_interfaces(block, 1))
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(_zero))
    schemes = [
        EllipticFEscheme(
            model,
            v,
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            assembly="general",
        )
        for p, v in enumerate(spaces)
    ]
    container = ConformingBlockStructuredFEscheme(
        block, schemes, extraction=traced.extraction
    )
    return {"macro": macro, "traced": traced, "container": container}


def _functional(problem, t):
    macro, traced = problem["macro"], problem["traced"]
    new = _annulus_maps(macro, t)
    maps = [replace_leaves(a, macro.mappings, new) for a in traced.reference_maps]
    extraction, _ = traced(maps)
    scheme = problem["container"].with_geometry(extraction=extraction, mappings=new)
    dofs, _ = type(scheme).solve_pure(scheme, solver=LinearSolve())
    return 0.5 * xp.sum(dofs * dofs)


def _compilations(fn):
    messages = []

    class Record(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("jax")
    handler, level = Record(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            out = fn()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return out, sum(m.startswith("Compiling") for m in messages)


@jax_only
def test_two_geometries_batch_like_the_loop(problem):
    batched = scimba.jit(scimba.vmap(lambda t: _functional(problem, t)))
    ts = xp.asarray([[0.0, 0.0], [0.2, -0.15]])
    out = np.asarray(batched(ts))
    single = scimba.jit(lambda t: _functional(problem, t))
    loop = np.asarray([float(single(t)) for t in ts])
    np.testing.assert_allclose(out, loop, rtol=1e-11)
    assert abs(out[0] - out[1]) > 1e-3 * abs(out[0])
    _, count = _compilations(
        lambda: scimba.block_until_ready(
            batched(xp.asarray([[0.1, 0.1], [-0.1, 0.05]]))
        )
    )
    assert count == 0, count
