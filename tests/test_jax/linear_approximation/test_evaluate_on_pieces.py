"""Evaluating a container field: per piece at logical points, and in chunks.

``evaluate_on_pieces`` reads every patch at given reference points with no
point location (``vmap`` over the stacked patches of a group); the global
``evaluate`` goes through the block locator, ``chunk`` points at a time. Both
must give the same field, on a C^0 Lagrange container and on a C^1 spline one
(with extraction), and the chunked path must hold a chunk's intermediates only.
"""

import jax
import numpy as np
import pytest
from test_jax.linear_approximation import test_solvers_through_extraction as ext

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.point_location import (
    budget_chunk,
    chunked_vmap,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp
ORDER = 2
QUAD = UnitSquareTensorized(dim=2, order=2 * ORDER + 2)


def _lagrange_grid(n_side=3, cells=3):
    """The unit square cut in ``n_side^2`` patches, nodal Q2 glued C^0."""
    g = np.linspace(0.0, 1.0, n_side + 1)
    pts = np.array([[x, y] for y in g for x in g])
    ids = np.array(
        [
            [j * (n_side + 1) + i, (j + 1) * (n_side + 1) + i, j * (n_side + 1) + i + 1]
            + [(j + 1) * (n_side + 1) + i + 1]
            for j in range(n_side)
            for i in range(n_side)
        ]
    )
    block = BlockStructuredMesh(MacroMesh.from_lagrange(pts, ids, 1), cells, QUAD)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: xp.array([1.0])))

    schemes = [EllipticFEscheme(model, lagrange_space(m, ORDER)) for m in block.meshes]
    return ConformingBlockStructuredFEscheme(block, schemes)


@pytest.fixture(scope="module", params=["lagrange_c0", "spline_c1"])
def container(request):
    if request.param == "lagrange_c0":
        c = _lagrange_grid()
    else:
        c = ext._container("bs", 2)
    c.store(xp.asarray(np.random.default_rng(1).normal(size=c.n_dofs)))
    return c


def _interior(n, seed=0):
    # away from the patch sides, where a located point could pick either patch
    return xp.asarray(0.02 + 0.96 * np.random.default_rng(seed).random((n, 2)))


def test_physical_points_are_the_patch_maps(container):
    xi = _interior(25, seed=3)
    v = container.variables
    x, u = scimba.jit(lambda y: v.evaluate_on_pieces(y))(xi)
    for patch, scheme in enumerate(container.schemes):
        expected = scheme.variables.mesh.mapping.local_mapping(xi)
        np.testing.assert_allclose(np.asarray(x[patch]), np.asarray(expected))
    only = scimba.jit(lambda y: v.evaluate_on_pieces(y, return_points=False))(xi)
    np.testing.assert_allclose(np.asarray(only), np.asarray(u))


def test_cell_sample_points_cover_every_cell(container):
    sets = container.variables.cell_sample_points(3)
    for patch, points in enumerate(sets):
        n_cells = np.asarray(container.schemes[patch].variables.mesh.n_cells_static)
        assert points.shape == (3**2 * int(np.prod(n_cells)), 2)
        cells = np.floor(np.asarray(points) * n_cells).astype(int)
        assert len({tuple(c) for c in cells}) == int(np.prod(n_cells))
    v = container.variables
    x, u = scimba.jit(lambda s: v.evaluate_on_pieces(s))(sets)
    flat = np.concatenate([np.asarray(p) for p in x])
    reference = np.asarray(scimba.jit(v.evaluate)(xp.asarray(flat)))
    np.testing.assert_allclose(
        np.concatenate([np.asarray(v) for v in u]), reference, atol=1e-10
    )


def test_piece_chunks_do_not_change_the_values(container):
    xi = _interior(17, seed=5)
    v = container.variables
    full = scimba.jit(lambda y: v.evaluate_on_pieces(y))(xi)
    for chunk in (2,):
        part = scimba.jit(lambda y: v.evaluate_on_pieces(y, piece_chunk=chunk))(xi)
        np.testing.assert_allclose(np.asarray(part[0]), np.asarray(full[0]))
        np.testing.assert_allclose(np.asarray(part[1]), np.asarray(full[1]))


def test_per_piece_is_jittable_and_vmappable(container):
    variables = container.variables
    xi = _interior(9, seed=7)
    eager = variables.evaluate_on_pieces(xi)  # the one eager reference
    jitted = scimba.jit(lambda y: variables.evaluate_on_pieces(y))(xi)
    np.testing.assert_allclose(np.asarray(jitted[1]), np.asarray(eager[1]), atol=1e-13)
    sets = xp.stack([_interior(9, seed=s) for s in (8, 9)])
    eager_second = scimba.jit(lambda y: variables.evaluate_on_pieces(y))(sets[1])
    batch = scimba.vmap(lambda y: variables.evaluate_on_pieces(y)[1])(sets)
    assert batch.shape == (2, len(container.schemes), 9, 1)
    np.testing.assert_allclose(
        np.asarray(batch[1]),
        np.asarray(eager_second[1]),
        atol=1e-13,
    )


def _largest_intermediate(jaxpr) -> int:
    """The most elements any equation of a jaxpr (sub-jaxprs included) produces."""
    biggest = 0
    for eqn in jaxpr.eqns:
        for var in eqn.outvars:
            shape = getattr(var.aval, "shape", ())
            biggest = max(biggest, int(np.prod(shape, dtype=np.int64)))
        for value in eqn.params.values():
            subs = value if isinstance(value, (list, tuple)) else [value]
            for sub in subs:
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    biggest = max(biggest, _largest_intermediate(inner))
    return biggest


@pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="JAX only: inspects the jaxpr"
)
def test_the_global_evaluate_holds_one_chunk_of_intermediates():
    c = ext._container("bs", 4)
    c.store(xp.asarray(np.random.default_rng(1).normal(size=c.n_dofs)))
    n = 4000
    points = xp.asarray(np.random.default_rng(0).random((n, 2)) + 1.0)

    def biggest(chunk):
        jaxpr = jax.make_jaxpr(lambda y: c.variables.evaluate(y, chunk=chunk))(points)
        return _largest_intermediate(jaxpr.jaxpr)

    whole, chunked = biggest(n), biggest(64)
    # the whole batch copies the patch data once per point; a chunk, 64 times
    assert chunked * 5 < whole, (chunked, whole)


def test_the_automatic_chunk_follows_the_memory_budget():
    assert budget_chunk(10**9) == 64
    assert budget_chunk(1) == 65536
    assert budget_chunk(10**4) < budget_chunk(10**3)
    out = chunked_vmap(lambda y: y * 2.0, xp.arange(10.0), 3)
    np.testing.assert_allclose(np.asarray(out), 2.0 * np.arange(10.0))


def test_the_global_evaluate_is_differentiable_in_the_point(container):
    """``variables.evaluate`` locates under ``stop_gradient`` then reads the
    cell at ``local_inverse_expansion`` of the preimage: its gradient in the
    point is the field's (a velocity ``grad phi`` on a multi-patch container
    used to be zero). Checked against centred differences on both kinds."""
    variables = container.variables
    # inside the domain: logical points of patch 0 through its map
    mapping = container.schemes[0].variables.mesh.mapping
    points = mapping.local_mapping(_interior(6, seed=7))

    def value(x):
        return variables.evaluate(x[None, :])[0, 0]

    grads = np.asarray(scimba.vmap(scimba.grad(value))(points))
    h = 1e-6
    for i in range(2):
        step = scimba.at(xp.zeros(2))[i].set(h)
        fd = (
            np.asarray(variables.evaluate(points + step))[:, 0]
            - np.asarray(variables.evaluate(points - step))[:, 0]
        ) / (2 * h)
        np.testing.assert_allclose(grads[:, i], fd, rtol=0, atol=1e-6)


def test_a_located_evaluation_is_the_evaluation(container):
    """``evaluate_located(locate_points(x))``: the location done once, the same
    values as ``evaluate(x)``."""
    variables = container.variables
    mapping = container.schemes[0].variables.mesh.mapping
    points = mapping.local_mapping(_interior(40, seed=11))
    located = variables.locate_points(points)
    np.testing.assert_allclose(
        np.asarray(variables.evaluate_located(located)),
        np.asarray(variables.evaluate(points)),
        rtol=0,
        atol=1e-12,
    )
    # the fixed sparse matrix of the same points: one gather and one sum
    plan = variables.readout_plan(located)
    assert plan[0] is not None  # Lagrange and splines: a gather of the cells
    np.testing.assert_allclose(
        np.asarray(variables.evaluate_plan(plan)),
        np.asarray(variables.evaluate(points)),
        rtol=0,
        atol=1e-12,
    )
