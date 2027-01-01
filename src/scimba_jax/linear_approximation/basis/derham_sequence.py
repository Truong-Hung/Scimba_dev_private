"""The de Rham sequence on one mesh: Lagrange, Nedelec, Raviart-Thomas, broken density.

``Q_{k+1} -> N_k -> RT_k -> DQ_k`` on quadrilaterals or hexahedra, structured
or not, the last member mapped as a density (``phi_hat / |det J|``), so that
every derivative is exact on curved cells. :func:`derham_space` builds one
member with any number of fields; its basis declares ``derham_kind`` and
``derham_order``, which :mod:`~.moment_projection` reads.
"""

from __future__ import annotations

from typing import Any

from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_basis,
    local_l2_piola_basis,
    local_l2_piola_basis_by_logical,
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    local_rt_basis,
    local_rt_basis_by_logical,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    DiscontinuousDofMap,
    LagrangeDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh

#: The members of the sequence, in order (3D; in 2D "hdiv" and "hcurl" are the
#: two rotated middle members).
KINDS = ("h1", "hcurl", "hdiv", "l2")

_VECTOR = {
    "hcurl": (local_nedelec_basis, local_nedelec_basis_by_logical, nedelec_dof_layout),
    "hdiv": (local_rt_basis, local_rt_basis_by_logical, rt_dof_layout),
}


def derham_space(mesh: Any, kind: str, order: int, n_fields: int = 1) -> Any:
    """One member of the order-``k`` sequence on ``mesh``.

    Args:
        mesh: A mesh of quadrilaterals or hexahedra.
        kind: ``"h1"`` (``Q_{k+1}``), ``"hcurl"`` (``N_k``), ``"hdiv"``
            (``RT_k``) or ``"l2"`` (``DQ_k`` mapped as a density).
        order: The order ``k`` of the sequence.
        n_fields: Fields sharing the space.

    Returns:
        A ``VariablesVectorElement`` (middle members) or a ``VariablesFE``.

    Raises:
        ValueError: On an unknown kind.
    """
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
    from scimba_jax.linear_approximation.variables.variables_vector_element import (
        VariablesVectorElement,
    )

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}.")
    dim, n_fields = int(mesh.dim), int(n_fields)
    if kind in _VECTOR:
        local, logical, layout_of = _VECTOR[kind]
        layout = layout_of(order, dim)
        basis = AnalyticBasis(
            nb_basis=layout.nb_local_dofs(dim),
            out_dim=dim,
            mesh=mesh,
            basis_type="field",
            local_basis=LocalBasis(local, order=order, out_dim=dim),
            local_basis_by_logical=LocalBasis(logical, order=order, out_dim=dim),
            dof_layout=layout,
        )
        _declare(basis, kind, order)
        return VariablesVectorElement(basis=basis, nb_variables=dim, n_fields=n_fields)
    basis_type = "scalar" if n_fields == 1 else "vec"
    if kind == "h1":
        basis = lagrange_basis(mesh, order + 1, n_fields, basis_type, value_equal=True)
        unstructured = isinstance(mesh, UnstructuredMesh)
        dof_map = UnstructuredNodalDofMap if unstructured else LagrangeDofMap
    else:
        params = {"order": order, "out_dim": n_fields}
        basis = AnalyticBasis(
            nb_basis=(order + 1) ** dim,
            out_dim=n_fields,
            mesh=mesh,
            basis_type=basis_type,
            local_basis=LocalBasis(local_l2_piola_basis, **params),
            local_basis_by_logical=LocalBasis(
                local_l2_piola_basis_by_logical, **params
            ),
        )
        dof_map = DiscontinuousDofMap
    _declare(basis, kind, order)
    return VariablesFE(basis=basis, nb_variables=n_fields, dof_map=dof_map)


def _declare(basis: Any, kind: str, order: int) -> None:
    """Record the member on its basis (static, read by the moments)."""
    basis.derham_kind = kind
    basis.derham_order = int(order)
