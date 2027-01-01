"""A structured patch with non-uniform spline breaks (reparametrised map)."""

from __future__ import annotations

from typing import Any

import numpy as np

from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.reparametrised import reparametrise


def spline_patch_mesh(
    mapping: Any,
    breaks: Any,
    quad_order: int,
    is_identity_mapping: bool | None = None,
    **kwargs: Any,
) -> Mesh:
    """A :class:`Mesh` whose logical grid is uniform and whose knots are ``breaks``.

    The patch map is composed with the piecewise-affine ``phi`` of the breaks
    (``mapping/reparametrised.py``); the mesh keeps its ``n_d`` equal cells
    per axis, ``n_d = len(breaks[d]) - 1``.

    Args:
        mapping: The patch map ``F`` of the spline parameter (a ``Mapping`` or
            one element of one).
        breaks: One increasing break vector per axis, from 0 to 1.
        quad_order: Order of the tensorised Gauss rule per cell.
        is_identity_mapping: The mesh flag (face integrals skip the Nanson
            formula). Defaults to False; pass True for an identity ``F`` on
            uniform breaks.
        **kwargs: Passed to :class:`Mesh`.

    Returns:
        The mesh.
    """
    dim = len(breaks)
    if is_identity_mapping is None:
        is_identity_mapping = False
    return Mesh(
        dim=dim,
        n_cells=tuple(len(np.asarray(b)) - 1 for b in breaks),
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=reparametrise(mapping, breaks),
        is_identity_mapping=is_identity_mapping,
        **kwargs,
    )
