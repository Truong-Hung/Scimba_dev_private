"""Traced weights of ``E`` at singular points (plan Q5 on top of S9).

``traced_continuity_extraction(..., points=...)`` takes the point
conditions of ``block_continuity``: an extraordinary vertex glued ``C^0``
(the interfaces through it, decision Q3) or with the exact ``C^1`` space,
and a pole ``C^0`` or ``C^1`` (the radial derivatives projected on the
complement of the traced ``d_n F``). Geometries: a pentagon and a triangle
cut around an off-centre vertex (bilinear patches, the vertex moved), and
a disk in three polar sectors (isoparametric HB maps, the cut angles
moved by blending the coefficients of two disks). Checked: the traced
``E`` equals the numpy builder's at the reference and at a moved geometry
(same masters); the glued functions are ``C^1`` across the interfaces and
at the pole there; the guard refuses a reference whose pattern is too
small (a symmetric disk) and a pole that no longer collapses; the
derivative of a functional of a solve on the disk against central
differences; a batch of two geometries is one program.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    _physical_jets,
)
from scimba_jax.linear_approximation.basis.singular_points import (
    block_continuity,
    block_singular_points,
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
    macro_face_name,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.macro_mesh import (
    macro_mesh_polar_disk,
    macro_mesh_star_polygon,
)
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

CENTER = np.array([0.07, -0.04])
MOVE = np.array([0.05, 0.03])  # the vertex's move
TURN = np.linspace(0.0, 2.0 * np.pi, 4)
# The disk's reference is NOT symmetric: with three equal sectors some
# entries of E vanish by symmetry and the reference pattern lacks them.
ANGLES = TURN + np.array([0.0, 0.1, -0.05, 0.0])
ANGLES_A = TURN + np.array([0.0, 0.25, -0.15, 0.0])


def _build(macro, n, storage=False, **modes):
    block = BlockStructuredMesh(
        macro, n, UnitSquareTensorized(dim=2, order=4), storage=storage
    )
    spaces = [g1._space(mesh, "hb1") for mesh in block.meshes]
    patches = [VariablesPatchSpace(v) for v in spaces]
    interfaces, points = block_continuity(block, 1, **modes)
    return block, spaces, patches, interfaces, points


def _star_maps(macro, center):
    """The bilinear patches with the interior vertex moved to ``center``."""
    out = []
    for m in macro.mappings:
        corners = m.corners
        at_vertex = np.abs(np.asarray(corners) - CENTER).max(axis=1) < 1e-12
        mask = xp.asarray(at_vertex.astype(float))[:, None]
        moved = corners + mask * (center[None, :] - corners)
        out.append(replace_leaves(m, m.corners, moved))
    return out


def _polar_coefficients(a0, a1, radius=1.0):
    """The HB (order 1, 1 x 2 cells) interpolant of the polar sector, traceable.

    Coefficient ``(2 v_0 + q_0, 2 v_1 + q_1)`` is ``d^q F`` at the vertex
    ``(v_0, v_1 / 2)`` of ``F = radius y_0 (cos t, sin t)``, ``t = a0 + w y_1``.
    """
    w = a1 - a0
    rows = []
    for v0 in (0.0, 1.0):
        for q0 in (0, 1):
            radial = radius * (v0 if q0 == 0 else 1.0)
            cols = []
            for v1 in (0.0, 0.5, 1.0):
                t = a0 + w * v1
                cols.append(radial * xp.stack([xp.cos(t), xp.sin(t)]))
                cols.append(radial * w * xp.stack([-xp.sin(t), xp.cos(t)]))
            rows.append(xp.stack(cols))
    return xp.stack(rows)  # (4, 6, 2)


def _disk_maps(macro, angles):
    """The sectors of the disk cut at ``angles`` (traceable), one structure."""
    return [
        replace_leaves(m, m.coefficients, _polar_coefficients(angles[k], angles[k + 1]))
        for k, m in enumerate(macro.mappings)
    ]


def _blend_maps(macro, other, t):
    """The sectors' coefficients ``C0 + t (C1 - C0)``: another gluing class."""
    return [
        replace_leaves(
            m,
            m.coefficients,
            m.coefficients + t * (xp.asarray(o.coefficients) - m.coefficients),
        )
        for m, o in zip(macro.mappings, other.mappings)
    ]


def _at(traced, macro, new):
    return [replace_leaves(a, list(macro.mappings), new) for a in traced.reference_maps]


def _pole_spread(patches, extraction, r=1e-4, seed=0):
    """Spread of the physical gradient of a random field on the circle ``r``."""
    g = np.random.default_rng(seed).standard_normal(extraction.n_global)
    field = extraction.matrix() @ g
    offsets = np.concatenate([[0], np.cumsum([p.n_dofs for p in patches])])
    s = np.linspace(0.0, 1.0, 9)
    grads = []
    for p, patch in enumerate(patches):
        y = np.stack([np.full_like(s, r), s], 1)
        cols, values = patch.basis_jets(y, 1)
        _, jac, hess = patch.map_jets(y)
        phys = _physical_jets(values, jac, hess, 2, 1)
        grads.append(np.einsum("mrw,mw->mr", phys, field[offsets[p] + cols])[:, 1:])
    grads = np.vstack(grads)
    return np.ptp(grads, axis=0).max() / np.abs(grads).max()


CASES = [("star", 5, "c0"), ("star", 5, "c1"), ("star", 3, "c1")]
CASES += [("disk", 2, "c0"), ("disk", 2, "c1")]


def test_the_guard_refuses_a_too_small_pattern_and_an_open_pole():
    """Symmetric disk as reference (three equal sectors): two entries of E
    vanish by symmetry; at the moved disk they are needed, the residual is
    1.8e-3 and the weights NaN; the structural pattern passes (residual
    2e-15). Halfway between two disks (coefficients blended), the sector
    interfaces leave the trivial gluing class (a constant tangential term):
    residual 3e-3, refused. A pole side opened by 1e-3: refused."""
    macro = macro_mesh_polar_disk(1.0)
    _, _, patches, interfaces, points = _build(macro, 2, pole="c1")
    new = _disk_maps(macro, xp.asarray(ANGLES_A))
    traced, _ = traced_continuity_extraction(patches, interfaces, points=points)
    e, guard = traced(_at(traced, macro, new))
    assert not bool(guard["valid"]) and float(guard["residual"]) > 1e-6
    assert np.all(np.isnan(np.asarray(e.weights[0])[: e.n_weighted[0]]))
    structural, _ = traced_continuity_extraction(
        patches, interfaces, points=points, pattern="structural"
    )
    _, guard = structural(_at(structural, macro, new))
    assert_valid(guard)
    reference = macro_mesh_polar_disk(1.0, angles=ANGLES)
    _, _, patches, interfaces, points = _build(reference, 2, pole="c1")
    traced_ref, _ = traced_continuity_extraction(patches, interfaces, points=points)
    other = macro_mesh_polar_disk(1.0, angles=ANGLES_A)
    for t, valid in ((1.0, True), (0.3, False)):
        blend = _blend_maps(reference, other, t)
        _, guard = traced_ref(_at(traced_ref, reference, blend))
        assert bool(guard["valid"]) == valid, (t, guard)
    # Open the pole: move the first sector's coefficients near its
    # collapsed side (the pole's value) only.
    first = macro.mappings[0]
    shift = np.zeros(first.coefficients.shape)
    shift[0, 2:, 0] = 1e-3
    opened = replace_leaves(first, first.coefficients, first.coefficients + shift)
    maps = _at(traced, macro, [opened] + list(macro.mappings[1:]))
    _, guard = traced(maps)
    assert not bool(guard["valid"]) and float(guard["matching"]) > 1e-5


def test_vertex_c2_is_refused():
    macro = macro_mesh_star_polygon(5, center=CENTER)
    _, _, patches, interfaces, points = _build(macro, 1, vertex="c2")
    with pytest.raises(NotImplementedError, match="C\\^0 and C\\^1 only"):
        traced_continuity_extraction(patches, interfaces, points=points)


# ── Through a solve on the disk: derivative and batch ─────────────────────


def _zero(x):
    return 0.0 * x[..., 0:1]


def _source(x):
    return 1.0 + x[..., 0:1] * x[..., 1:2]


@pytest.fixture(scope="module")
def disk_problem():
    """C^1 pole, 2 x 2 cells per sector, homogeneous Dirichlet on the circle."""
    macro = macro_mesh_polar_disk(1.0, angles=ANGLES)
    block, spaces, patches, interfaces, points = _build(macro, 2, pole="c1")
    traced, _ = traced_continuity_extraction(patches, interfaces, points=points)
    found = block_singular_points(block)
    names = {(0, 0): 3, (0, 1): 1, (1, 0): 0, (1, 1): 2}
    collapsed = {
        (p, macro_face_name(2, names[s])) for _, sides in found.poles for p, s in sides
    }
    sides = [
        [s for s in physical_boundary_sides(macro, p) if (p, s) not in collapsed]
        for p in range(macro.n_cells)
    ]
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
    angles = xp.asarray(ANGLES) + xp.concatenate([xp.zeros((1,)), t, xp.zeros((1,))])
    new = _disk_maps(macro, angles)
    extraction, _ = traced(_at(traced, macro, new))
    scheme = problem["container"].with_geometry(extraction=extraction, mappings=new)
    dofs, _ = type(scheme).solve_pure(scheme, solver=LinearSolve())
    return 0.5 * xp.sum(dofs * dofs)
