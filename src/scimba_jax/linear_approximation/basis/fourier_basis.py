"""The toroidal factor of a section x phi space: one periodic cell, real modes.

``tensor_mesh(section, periodic_angle_mesh(M))`` with
``TensorBasis(section_basis, fourier_basis(angle, modes), mesh)`` is a 2D
FE / DG space times Fourier modes in the angle (notes/fourier_toroidal_plan.md);
``TensorDofMap`` glues it for the FEM.
"""

from __future__ import annotations

import numpy as np

from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    fourier_mode_count,
    local_fourier_basis,
    local_fourier_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.cartesian_mesh import _affine_mapping
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import Mapping


def periodic_angle_mesh(n_points: int, period: float = 2.0 * np.pi) -> Mesh:
    """One cell over ``[0, period)`` with the uniform rule of ``n_points`` points.

    The rule integrates every trigonometric polynomial of degree below
    ``n_points`` exactly: ``2 N + 1`` points for the products of modes up to
    ``N``, more to de-alias a phi-dependent coefficient. The map is a scaling,
    so the mesh says it is not the identity (a product's face weights need its
    Jacobian; ``Mesh`` assumes the identity by default). The map is the
    memoized affine map of ``cartesian_mesh``, so two equal calls share a
    treedef.

    Args:
        n_points: Quadrature points over the period.
        period: Length of the period.

    Returns:
        The 1D mesh.
    """
    return Mesh(
        dim=1,
        n_cells=(1,),
        ref_quad=UnitSquareTensorized(dim=1, order=int(n_points), rule="uniform"),
        mapping=Mapping([_affine_mapping(((0.0, float(period)),))]),
        is_identity_mapping=False,
    )


def fourier_basis(
    mesh: Mesh, modes: tuple[int, ...], out_dim: int = 1
) -> AnalyticBasis:
    """Real Fourier modes ``1, cos(n phi), sin(n phi)`` on a periodic angle mesh.

    Args:
        mesh: The angle mesh (``periodic_angle_mesh``).
        modes: Non-negative toroidal mode numbers, each listed once.
        out_dim: Output dimension.

    Returns:
        The global basis of the angle.
    """
    modes = tuple(int(n) for n in modes)
    return AnalyticBasis(
        nb_basis=fourier_mode_count(modes),
        out_dim=out_dim,
        mesh=mesh,
        local_basis=LocalBasis(local_fourier_basis, modes=modes, out_dim=out_dim),
        local_basis_by_logical=LocalBasis(
            local_fourier_basis_by_logical, modes=modes, out_dim=out_dim
        ),
        basis_type="scalar",
    )


__all__ = ["fourier_basis", "periodic_angle_mesh"]
