"""Meshes under an orientation-reversing mapping (``det J < 0``).

One convention for every mesh class, whatever the sign of ``det J``:

- volume weights are ``|det J| w`` (a cell has a positive measure), with or
  without stored geometry;
- an interior face normal points from the left cell to the right cell, a
  boundary normal times :meth:`Mesh.outward_sign_of_face` points out of the
  domain (``J^-T e_a`` is the gradient of the logical coordinate ``xi_a``:
  it points towards increasing ``xi_a``, that is towards the right cell,
  whatever the orientation of the map);
- H(div) elements use the contravariant Piola map with ``|det J|``.

Regression for ``Mesh._local_weights_points`` (signed ``det J`` without
storage: ``-0.125`` against ``+0.125`` with ``storage="all"``) and
``Mesh._nd_local_unit_normals_interface`` (multiplied by ``sign(det J)``:
right to left, and inward on the boundary).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_bspline_derham_basis,
    local_rt_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)


def _reflect(x):
    return scimba.xp.stack([-x[..., 0], x[..., 1]], axis=-1)


def _mesh(n_cells, storage, reflected=True, order=2):
    fn = _reflect if reflected else (lambda x: x)
    return Mesh(
        dim=2,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=2, order=order),
        mapping=Mapping(mappings=[InvertibleFunction(fn, fn)]),
        is_identity_mapping=False,
        storage=storage,
    )


def test_volume_weights_are_positive_with_and_without_storage():
    """``|det J| w`` on both paths (was ``det J w`` without storage)."""
    off, on = _mesh((2, 1), False), _mesh((2, 1), "all")
    for cell in (0, 1):
        w_off, x_off = off._local_weights_points(cell)
        w_on, x_on = on._local_weights_points(cell)
        assert np.allclose(np.asarray(w_off), np.asarray(w_on), atol=1e-14)
        assert np.allclose(np.asarray(x_off), np.asarray(x_on), atol=1e-14)
        assert np.all(np.asarray(w_off) > 0.0)
    assert np.allclose(np.asarray(off.cell_measures()), 0.5)


@pytest.mark.parametrize("storage", [False, "all"])
def test_face_normals_go_left_to_right_and_out_of_the_domain(storage):
    """Interior normals point to the right cell, boundary ones outward."""
    mesh = _mesh((2, 2), storage)
    centroid = {c: np.asarray(mesh.cell_centroid(c)) for c in range(4)}
    interior = np.asarray(mesh.internal_faces_idx)
    exterior = np.asarray(mesh.external_faces_idx)
    assert interior.size and exterior.size
    for face in interior:
        left, right = mesh._face_fidx_to_neighbors_fidx(scimba.xp.array([face]))
        n = np.asarray(mesh._local_unit_normals_interface(face))
        jump = centroid[int(right[0])] - centroid[int(left[0])]
        assert np.all(n @ jump > 0.0), face
    for face in exterior:
        cell = int(mesh.interior_cell_of_face(face))
        n = float(mesh.outward_sign_of_face(face)) * np.asarray(
            mesh._local_unit_normals_interface(face)
        )
        x_face = np.asarray(mesh._local_weights_points_interface(face)[1])
        assert np.all(np.sum(n * (x_face - centroid[cell]), axis=-1) > 0.0), face


def _u_exact(x):
    # degree 2: reproduced exactly by a Q2 DG space
    return scimba.xp.array([x[0] ** 2 + x[0] * x[1] + 2.0 * x[1]])


def _dg_error(reflected):
    """Max error of a Q2 SIPG solve of ``-Lap u = -2`` with ``u`` quadratic."""
    mesh = _mesh((2, 2), True, reflected=reflected, order=3)
    basis = AnalyticBasis(
        nb_basis=9,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda coords, i, m: local_taylor_basis(
            coords, i, m, order=2, out_dim=1
        ),
        basis_type="scalar",
    )
    variables = VariablesDG(basis=basis, nb_variables=1)
    pde = LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.array([-2.0]))
    model = AbstractPhysicalWeakModel.from_weak_form(pde, dirichlet=_u_exact)
    scheme = EllipticDGscheme(model, variables, SIPGFlux(sigma=20.0))
    scheme = EllipticDGscheme.solve(scheme, max_iter=3)
    err = 0.0
    for cell in range(mesh.n_cells_total):
        _, x = mesh._local_weights_points(cell)
        u_h = scimba.vmap(
            lambda z: scheme.local_variables(cell, scheme.variables.dofsl)(scheme, z)
        )(x)
        u_ex = scimba.vmap(_u_exact)(x).reshape(u_h.shape)
        err = max(err, float(scimba.xp.max(scimba.xp.abs(u_h - u_ex))))
    return err


def test_1d_normals_follow_a_decreasing_map():
    """1D: the normal is ``sign(dx/dxi)``, from the left cell to the right."""
    mesh = Mesh(
        dim=1,
        n_cells=(3,),
        ref_quad=UnitSquareTensorized(dim=1, order=2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: -x, lambda y: -y)]),
        is_identity_mapping=False,
    )
    for face in (1, 2):
        left, right = mesh._face_fidx_to_neighbors_fidx(scimba.xp.array([face]))
        jump = np.asarray(mesh.cell_centroid(int(right[0]))) - np.asarray(
            mesh.cell_centroid(int(left[0]))
        )
        n = np.asarray(mesh._local_unit_normals_interface(face))
        assert np.all(n @ jump > 0.0)
    assert np.all(np.asarray(mesh._local_weights_points(0)[0]) > 0.0)


@pytest.mark.parametrize("element", ["spline", "rt"])
def test_hdiv_piola_uses_the_absolute_determinant(element):
    """Contravariant Piola ``J phi_hat / |det J|`` for every H(div) element.

    Under ``G(xi) = (-xi0, xi1)`` (``J = R = diag(-1, 1)``), the basis at
    ``G(xi)`` is the unmapped basis at ``xi`` times ``R``: the flux out of
    the physical cell keeps its sign. Regression: the spline de Rham H(div)
    space divided by the signed ``det J`` (all its functions flipped), while
    RT used ``|det J|`` since 2026-10-12.
    """
    if element == "spline":

        def basis(x, cell, mesh):
            return local_bspline_derham_basis(
                x, cell, mesh, order=2, regularity=1, out_dim=2, kind="hdiv"
            )

    else:

        def basis(x, cell, mesh):
            return local_rt_basis(x, cell, mesh, order=1, out_dim=2)

    direct, reflected = _mesh((2, 2), False, False), _mesh((2, 2), False, True)
    xi = scimba.xp.array([0.3, 0.7])
    cell = 2  # logical cell containing xi on both meshes
    phi = np.asarray(basis(xi, cell, direct))
    phi_r = np.asarray(basis(_reflect(xi), cell, reflected))
    assert np.abs(phi).max() > 0.1
    assert np.allclose(phi_r, phi * np.array([-1.0, 1.0]), atol=1e-12)
