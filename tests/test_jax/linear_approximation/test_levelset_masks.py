"""Level-set classification of fixed shape.

What has to hold, and why each one is here:

* it must AGREE with the existing classifier -- otherwise it is a different
  method, not a traceable version of the same one;
* it must survive ``vmap`` and give DIFFERENT answers for different level sets.
  ⚠ That second half is the test that was missing in the Geo-FNO work and cost
  a day: a batch that runs but is degenerate looks exactly like a batch that
  works;
* the smooth weight must have a non-zero gradient where the hard mask has none.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes import levelset_masks as masks
from scimba_jax.linear_approximation.meshes.levelset_classifier import (
    LevelSetClassifier,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.utils.scimba_pytree import ScimbaPytree

N_CELLS = 16


class Ellipse(ScimbaPytree):
    """``sum(((x - c)/ab)^2) - 1``: a level set carried by a LEAF.

    ⚠ Quadratic rather than ``sqrt(...) - 1``, which has the same zero set and
    the same classification (checked) but an infinite derivative at its centre.
    Measured: with a square root and a centre falling on a mesh vertex -- which
    a round centre usually does -- the gradient is ``nan``.

    ⚠ And carried as a ``scimba.xp`` leaf rather than captured in a closure: measured
    on a 32x32 mesh, a fresh lambda per parameter recompiles at 0.25 s a piece
    against 0.020 s for a stable object.

    Args:
        mu: ``(4,)`` -- centre x, centre y, half-axis x, half-axis y.
    """

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu, dtype=float)

    def __call__(self, x):
        """The level set at one point.

        Args:
            x: a point, ``(2,)``.

        Returns:
            a scalar, negative inside.
        """
        centre, axes = self.mu[:2], self.mu[2:]
        return scimba.xp.sum(((x - centre) / axes) ** 2) - 1.0


@pytest.fixture
def mesh():
    """A Cartesian mesh of the unit square.

    Returns:
        The mesh.
    """
    return Mesh(
        dim=2,
        n_cells=(N_CELLS, N_CELLS),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def circle(radius):
    """A circle of that radius about the centre of the square.

    Args:
        radius: the radius.

    Returns:
        the level set.
    """

    def phi(x):
        return scimba.xp.sqrt((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) - radius

    return phi


@pytest.mark.parametrize("radius", [0.2, 0.3, 0.4])
def test_masks_agree_with_the_classifier(mesh, radius):
    """The same selections as ``LevelSetClassifier``, to the index.

    Tags, active cells, ghost faces and boundary faces -- the four things the
    phiFEM scheme consumes.
    """
    phi = circle(radius)
    reference = LevelSetClassifier(mesh, phi)
    vertices = masks.cell_vertices(mesh)
    tags = masks.cell_tags(phi, vertices)
    neighbours = masks.face_tags_from_cells(mesh, tags)

    assert scimba.xp.array_equal(scimba.xp.asarray(reference.cell_tags), tags)

    active = np.flatnonzero(np.asarray(masks.active_mask(tags)) > 0)
    expected = np.sort(np.concatenate([reference.interior_cells, reference.cut_cells]))
    assert np.array_equal(active, expected)

    ghost = np.flatnonzero(np.asarray(masks.ghost_face_mask(neighbours)) > 0)
    expected_ghost = np.sort(
        np.concatenate([reference.cut_faces, reference.interior_adj_cut_faces])
    )
    assert np.array_equal(ghost, expected_ghost)

    boundary = np.flatnonzero(np.asarray(masks.boundary_face_mask(neighbours)) > 0)
    assert np.array_equal(boundary, np.asarray(reference.exterior_adj_cut_faces))


def test_a_batch_of_level_sets_is_not_degenerate(mesh):
    """Different geometries give DIFFERENT selections, under ``vmap``.

    ⚠ The test that was missing elsewhere and cost a day. A batch that merely
    RUNS proves nothing: if every member reads the same geometry, the shapes are
    right, nothing raises, and everything downstream is quietly wrong.
    """
    vertices = masks.cell_vertices(mesh)

    def selection(mu):
        return masks.active_mask(masks.cell_tags(Ellipse(mu), vertices))

    mus = scimba.xp.array(
        [
            [0.5, 0.5, 0.20, 0.20],
            [0.5, 0.5, 0.35, 0.35],
            [0.4, 0.6, 0.25, 0.30],
        ]
    )
    batched = scimba.jit(scimba.vmap(selection))(mus)

    assert batched.shape == (3, mesh.n_cells_total)
    # The SHAPE is fixed while the CONTENT is not -- which is the whole point.
    counts = batched.sum(axis=1)
    assert len(set(int(c) for c in counts)) == 3, f"degenerate batch: {counts}"
    # ... and each member matches what it gives on its own.
    for index, mu in enumerate(mus):
        assert scimba.xp.array_equal(batched[index], selection(mu))


def test_the_hard_mask_has_no_gradient_and_the_smooth_one_has(mesh):
    """Vectorising is not enough to make a level set learnable.

    ⚠ A threshold is a STEP function of the level set: its derivative is zero
    almost everywhere. Nothing raises -- the gradient exists and is useless,
    which is why this is pinned rather than left to be rediscovered.
    """
    vertices = masks.cell_vertices(mesh)
    mu = scimba.xp.array([0.5, 0.5, 0.30, 0.30])

    def hard_area(parameters):
        return masks.active_mask(masks.cell_tags(Ellipse(parameters), vertices)).sum()

    def smooth_area(parameters):
        return masks.smooth_active_weight(Ellipse(parameters), vertices, 0.05).sum()

    assert float(scimba.xp.abs(scimba.grad(hard_area)(mu)).max()) == 0.0
    smooth = scimba.grad(smooth_area)(mu)
    assert scimba.xp.isfinite(smooth).all()
    # Growing either half-axis grows the domain: the sign is not an accident.
    assert float(smooth[2]) > 0.0 and float(smooth[3]) > 0.0


def test_smooth_weight_brackets_the_hard_mask(mesh):
    """The smooth weight is a regularisation, not a different selection.

    Interior cells keep a weight near one, exterior cells near zero, and only
    the cut band sits in between -- so the two agree away from the interface.
    """
    vertices = masks.cell_vertices(mesh)
    phi = circle(0.3)
    tags = masks.cell_tags(phi, vertices)
    weight = masks.smooth_active_weight(phi, vertices, 0.02)

    assert float(weight[tags == 1].min()) > 0.9, "an interior cell faded out"
    assert float(weight[tags == -1].max()) < 0.5, "an exterior cell weighs too much"


def test_active_dof_mask_matches_the_loop(mesh):
    """The scatter gives what the python loop over active cells gives.

    ⚠ The loop is what makes the existing scheme untraceable; this checks the
    replacement is the same answer, not merely a faster one.
    """
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space

    variables = lagrange_space(mesh, 1, by_logical=False)
    connectivity = np.asarray(variables.connectivity)

    vertices = masks.cell_vertices(mesh)
    tags = masks.cell_tags(circle(0.3), vertices)
    active = masks.active_mask(tags)

    expected = np.zeros(variables.n_nodes_total, dtype=bool)
    for cell in np.flatnonzero(np.asarray(active) > 0):
        expected[connectivity[int(cell)]] = True

    got = masks.active_dof_mask(
        scimba.xp.asarray(connectivity), active, variables.n_nodes_total
    )
    assert np.array_equal(np.asarray(got) > 0, expected)
