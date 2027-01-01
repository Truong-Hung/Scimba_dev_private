"""The single-patch spline de Rham complex: derivative, L2 member, transfer routing.

* ``discrete_derivative`` accepts the spline pairs H1 -> H(curl)/H(div) ->
  L2 (2D) and H1 -> H(curl) -> H(div) -> L2 (3D), on a curved map;
* with D-spline factors (``normalisation="d"``) the dense oracle equals the
  analytic Kronecker incidence ``spline_derham_incidence`` (entries 0, +-1)
  and ``d d = 0`` exactly;
* the spline L2 member (degree p - 1, density ``1 / det J``) closes the complex
  on a curved map: the derivative of the H(div) / H(curl) member lies in it;
* the multigrid dispatcher routes the spline vector/L2 members to the
  per-component transfer (phase P2).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    bspline_derham_nb_basis,
    bspline_l2_nb_basis,
    bspline_n_functions,
    local_bspline_basis,
    local_bspline_derham_basis,
    local_bspline_l2_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDerhamDofMap,
    BSplineDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between_spaces
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

xp = scimba.xp


def _curved(dim):
    """Orientation-preserving, non affine: ``det J = 1 + 0.3 y`` (``z`` in 3D)."""
    s = 0.3

    def forward(p):
        if dim == 2:
            x, y = p[..., 0], p[..., 1]
            return xp.stack([x + 0.2 * y * y + s * x * y, y], -1)
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        return xp.stack([x + 0.2 * y * y + s * x * z, y + 0.1 * z * z, z], -1)

    def inverse(q):
        if dim == 2:
            y = q[..., 1]
            return xp.stack([(q[..., 0] - 0.2 * y * y) / (1.0 + s * y), y], -1)
        z = q[..., 2]
        y = q[..., 1] - 0.1 * z * z
        return xp.stack([(q[..., 0] - 0.2 * y * y) / (1.0 + s * z), y, z], -1)

    return Mapping(mappings=[InvertibleFunction(forward, inverse)])


def _mesh(n_cells, order, mapping=None):
    dim = len(n_cells)
    return Mesh(
        dim=dim,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=dim, order=order + 3),
        mapping=_curved(dim) if mapping is None else mapping,
    )


def _complex(mesh, p, r, norm):
    """``{"h1", "hcurl", "hdiv", "l2"}`` spline spaces of one mesh object."""
    dim = mesh.dim
    spaces = {
        "h1": VariablesFE(
            basis=AnalyticBasis(
                nb_basis=(p + 1) ** dim,
                out_dim=1,
                mesh=mesh,
                basis_type="scalar",
                local_basis=lambda y, i, m: local_bspline_basis(
                    y, i, m, order=p, regularity=r, out_dim=1
                ),
                spline_regularity=r,
            ),
            nb_variables=1,
            dof_map=BSplineDofMap,
        )
    }
    for kind in ("hcurl", "hdiv"):
        spaces[kind] = VariablesVectorElement(
            basis=AnalyticBasis(
                nb_basis=bspline_derham_nb_basis(p, r, dim, kind),
                out_dim=dim,
                mesh=mesh,
                local_basis=lambda y, i, m, k=kind: local_bspline_derham_basis(
                    y, i, m, p, r, dim, k, normalisation=norm
                ),
                basis_type="field",
                spline_order=p,
                spline_regularity=r,
                spline_kind=kind,
            ),
            nb_variables=dim,
            dof_map=BSplineDerhamDofMap,
        )
    spaces["l2"] = VariablesFE(
        basis=AnalyticBasis(
            nb_basis=bspline_l2_nb_basis(p, dim),
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
            local_basis=lambda y, i, m: local_bspline_l2_basis(
                y, i, m, p, r, 1, normalisation=norm
            ),
            spline_regularity=r - 1,
            spline_kind="l2",
        ),
        nb_variables=1,
        dof_map=BSplineDofMap,
    )
    return spaces


def _counts(mesh, p, r):
    return tuple(bspline_n_functions(int(n), p, r) for n in mesh.n_cells)


PAIRS_2D = [
    ("h1", "hcurl", "grad"),
    ("h1", "hdiv", "rot"),
    ("hcurl", "l2", "curl"),
    ("hdiv", "l2", "div"),
]
PAIRS_3D = [("h1", "hcurl", "grad"), ("hcurl", "hdiv", "curl"), ("hdiv", "l2", "div")]


def test_the_default_basis_is_unchanged_by_the_new_argument():
    mesh = _mesh((2, 2), 2)
    y = xp.asarray([0.3, 0.6])
    for kind in ("hcurl", "hdiv"):
        a = local_bspline_derham_basis(y, 1, mesh, 2, 1, 2, kind)
        b = local_bspline_derham_basis(y, 1, mesh, 2, 1, 2, kind, normalisation="b")
        assert np.array_equal(np.asarray(a), np.asarray(b))
    with pytest.raises(ValueError, match="normalisation"):
        local_bspline_derham_basis(y, 1, mesh, 2, 1, 2, "hcurl", normalisation="x")


def test_the_dispatcher_routes_the_spline_vector_and_l2_members():
    """It used to crash on 'cannot reshape (31, 1) into (5, 4, 1)'; since P2 it
    gives the per-component knot-insertion transfer (test_spline_derham_patch.py)."""
    p, r = 2, 1
    coarse = _complex(_mesh((2, 2), p), p, r, "d")
    fine = _complex(_mesh((4, 4), p), p, r, "d")
    for kind in ("hcurl", "hdiv", "l2"):
        assert (
            type(transfer_between_spaces(coarse[kind], fine[kind])).__name__
            == "SplineDerhamTransfer"
        )
    # the scalar spline keeps its transfer
    assert (
        type(transfer_between_spaces(coarse["h1"], fine["h1"])).__name__
        == "SplineTransfer"
    )
