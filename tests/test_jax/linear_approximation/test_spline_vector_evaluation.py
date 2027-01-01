"""Point evaluation of the vector spline containers (H(curl), H(div)).

``container.variables.evaluate(x)`` at arbitrary physical points locates each
point in its patch and cell and reads the Piola-mapped shape functions there,
the same contract as the scalar containers. Checked against the cell
expansion of the owning patch (``local_expansion_pure`` at the same cell and
unit-cell point) and, for the commuting projection of a smooth field, against
the field itself.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors
from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (
    HodgeWeakForm,
)

jax.config.update("jax_enable_x64", True)
xp = scimba.xp


def _flux(x):
    return np.stack([np.sin(x[:, 0]) * x[:, 1], np.cos(x[:, 1]) * x[:, 0]], -1)


@pytest.fixture(scope="module")
def sequence():
    macro = macro_mesh_annulus_sectors(0.5, 1.0).as_segments()
    breaks = [(np.linspace(0, 1, 5), np.linspace(0, 1, 5))] * macro.n_cells
    block = BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=5), breaks=breaks
    )
    return SplineDeRham(block, 2)


@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def test_vector_containers_evaluate_at_physical_points(sequence, kind):
    """The located value equals the owning cell's expansion (1e-13) and the
    projection of a smooth field is close to it (measured 2e-2 at 4 x 4
    cells per patch, p = 2)."""
    container = sequence.container(
        kind, HodgeWeakForm(2, kind, alpha=None, tau=1.0), essential=False
    )
    dofs = xp.asarray(sequence.projection(kind, _flux))
    container._store_dofs(dofs)
    # interior points of patch 0: (cell, unit-cell point) pairs, mapped
    variables = container.schemes[0].variables
    mesh = variables.mesh
    rng = np.random.default_rng(0)
    cells = rng.integers(0, mesh.n_cells_total, 12)
    x_hat = rng.uniform(0.1, 0.9, (12, 2))
    patch_dofs = container.split(dofs)[0]

    def one(cell, y):
        x = mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(cell, y[None]))[0]
        return x, type(variables).local_expansion_pure(
            variables, patch_dofs, cell, x, y
        )

    x, expected = scimba.vmap(one)(xp.asarray(cells), xp.asarray(x_hat))
    located = container.variables.evaluate(x)
    assert located.shape == (12, 2)
    assert np.abs(np.asarray(located) - np.asarray(expected)).max() < 1e-13
    assert np.abs(np.asarray(located) - _flux(np.asarray(x))).max() < 5e-2
    # the same through the logical sampling of every patch
    xs, us = container.variables.evaluate_on_pieces(
        container.variables.cell_sample_points(1)
    )
    assert us[0].shape[-1] == 2
    assert np.abs(np.asarray(us[1]) - _flux(np.asarray(xs[1]))).max() < 5e-2
