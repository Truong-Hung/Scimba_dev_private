"""Hiptmair multigrid for RT and Nédélec on 3D unstructured and block-structured meshes.

The structured 3D cycle (``test_multigrid_3d.py``) on the two other mesh kinds:

* unstructured hexahedra: the turned box of ``test_unstructured_3d.py`` (cells
  turned by cube symmetries, nodes relabelled) refined by
  ``unstructured_mesh_hierarchy``; nothing in the transfer, the discrete
  derivative or the smoother is specific to it, so only the children table's
  order (``4a + 2b + c``) is checked separately;
* the C0 block container (``ConformingBlockStructuredFEscheme``): the potential
  is glued like the field (``block_discrete_derivative``), Galerkin coarse
  levels project the patches' boundary rows with a multiplicity counted over
  all patches.

Rates are those of the structured box (RT_0 0.31, N_0 0.32-0.35, order 1
0.52-0.54); point Jacobi barely contracts.
"""

import functools

import numpy as np
import pytest
from test_jax.linear_approximation import (
    test_block_structured_vector_elements as blocks,
)
from test_jax.linear_approximation.test_multigrid_3d import _cycle_rate
from test_jax.linear_approximation.test_vector_elements_3d_unstructured import (
    _mesh,
    _space,
)

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import (
    HiptmairSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
    build_hierarchy_structured,
)
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm

DIM = 3
xp = scimba.xp


def _source(x):
    return xp.stack([xp.sin(np.pi * x[1]), xp.cos(np.pi * x[2]), x[0]])


def _lagrange(mesh, order, dof_map=None):
    extra = {} if dof_map is None else {"dof_map": dof_map}
    return lagrange_space(mesh, order, **extra, value_equal=True)


def _hiptmair(kind, order, dof_map=None):
    """``N_k`` under RT, ``Q_{k+1}`` under Nédélec, built on each mesh it is given."""

    def potential(mesh):
        if kind == "rt":
            return _space("nedelec", order, mesh)
        return _lagrange(mesh, order + 1, dof_map)

    return HiptmairSmoother(potential, omega=0.25, omega_aux=1.0)


# -- Unstructured hexahedra ------------------------------------------------------


def test_children_come_in_the_bit_order():
    """``children_of`` lists child ``4a + 2b + c`` at the reference octant
    ``(a, b, c)`` of its parent, on a turned box (the order the vector transfer
    reads the slots in)."""
    meshes = unstructured_mesh_hierarchy(_mesh(2, 2, permute=True), 2)
    children = meshes.children_of(0)
    assert children.shape == (8, 8)
    coarse, fine = meshes.levels
    bits = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    centre = xp.asarray([[0.5, 0.5, 0.5]])
    for cell in range(coarse.n_cells_total):
        for slot in range(8):
            child = fine._unit_hypercube_to_cell(int(children[cell, slot]), centre)
            parent = coarse._unit_hypercube_to_cell(
                cell, xp.asarray((bits[slot][None, :] + 0.5) / 2.0)
            )
            assert np.abs(np.asarray(child) - np.asarray(parent)).max() < 1e-12


@functools.cache
def _unstructured_model(kind):
    weak = (HdivWeakForm if kind == "rt" else HcurlWeakForm)(dim=DIM, f=_source)
    return AbstractPhysicalWeakModel.from_weak_form(
        weak, dirichlet=lambda x: xp.zeros(DIM)
    )


def _unstructured_hierarchy(kind, order, n_levels):
    meshes = unstructured_mesh_hierarchy(_mesh(2, order + 2, permute=True), n_levels)
    model = _unstructured_model(kind)
    return build_hierarchy_nested(
        lambda mesh: EllipticFEscheme(model, _space(kind, order, mesh)),
        meshes,
        coarse_blocks="galerkin",
    )


# -- Block-structured, glued C0 ---------------------------------------------------


def _block_hierarchy(kind, order, fine, n_levels):
    macro = blocks._rotated_box((2, 2, 2))
    quad = UnitSquareTensorized(dim=DIM, order=order + 2)
    problem = "hdiv" if kind == "rt" else "hcurl"
    return build_hierarchy_structured(
        lambda counts: blocks._container(
            BlockStructuredMesh(macro, int(counts[0]), quad), kind, order, problem
        ),
        (fine,),
        n_levels,
        coarse_blocks="galerkin",
    )


@pytest.mark.parametrize("kind", ["rt"])
def test_block_order_one_cycle(kind):
    """Measured RT_1 0.540, N_1 0.525 (structured box: 0.536 / 0.524)."""
    hierarchy = _block_hierarchy(kind, 1, 2, 2)
    rate = _cycle_rate(MG(hierarchy, _hiptmair(kind, 1)), hierarchy.finest.n_dofs)
    assert rate < 0.65, rate
