"""Named cell regions: ``mesh.label_cells`` and ``per_region`` / ``in_region``.

A coefficient read per region must give the solution of the same coefficient
written with a coordinate test, in every volume assembly that knows its cell:
CG-FEM and DG, on a grid that resolves the material so that the two are the
same function. The mesh is the smallest that puts an interface inside it.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm, RegionValue

N_CELLS = 4  # the iron column (0.25, 0.5) is one column of cells


def identity(x):
    return x


def zero(x):
    return scimba.xp.zeros(1)


def identity_matrix(x):
    return scimba.xp.eye(2)


def in_iron(x):
    return (x[0] > 0.25) & (x[0] < 0.5)


def _mesh(labelled=True):
    mesh = Mesh(
        dim=2,
        n_cells=(N_CELLS, N_CELLS),
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
    )
    if labelled:
        mesh.label_cells("iron", lambda x: (x[:, 0] > 0.25) & (x[:, 0] < 0.5))
    return mesh


class ByRegion(AbstractWeakForm):
    """``-div(nu grad u) = f`` with nu and f read per region."""

    def __init__(self, region="iron"):
        super().__init__(dim=2)
        self.region = region
        # What the SIPG faces read, the same in both forms: this test is about
        # the VOLUME path; the faces reading a region is another step.
        self.A = identity_matrix

    def bilinear_form(self, u, v):
        nu = self.per_region({self.region: 0.1}, default=1.0)
        return nu * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return (1.0 + 2.0 * self.in_region(self.region)) * v


class ByCoordinates(AbstractWeakForm):
    """The same problem, the material written as a coordinate test."""

    def __init__(self):
        super().__init__(dim=2)
        self.nu = lambda x: scimba.xp.where(in_iron(x), 0.1, 1.0)
        self.f = lambda x: scimba.xp.where(in_iron(x), 3.0, 1.0)
        self.A = identity_matrix

    def bilinear_form(self, u, v):
        fields = self.get_fields()
        return fields["nu"] * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return self.get_fields()["f"] * v


def _fem(weak_form):
    mesh = _mesh()
    scheme = EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(weak_form, dirichlet=zero),
        lagrange_space(mesh, 1, by_logical=False),
    )
    return EllipticFEscheme.solve(scheme).variables.dofsl


def _dg(weak_form):
    mesh = _mesh()
    scheme = EllipticDGscheme(
        AbstractPhysicalWeakModel.from_weak_form(weak_form, dirichlet=zero),
        VariablesDG(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1),
        SIPGFlux(sigma=6.0),
    )
    return EllipticDGscheme.solve(scheme, cg_solver="gmres").variables.dofsl


@pytest.mark.parametrize("solve", [_fem, _dg], ids=["fem", "dg"])
def test_a_region_coefficient_is_the_coordinate_coefficient(solve):
    by_region = np.asarray(solve(ByRegion()))
    by_coordinates = np.asarray(solve(ByCoordinates()))
    assert np.abs(by_region).max() > 1e-3  # a solution, not zero = zero
    np.testing.assert_allclose(by_region, by_coordinates, rtol=0, atol=1e-12)


def test_an_unknown_region_name_is_an_error():
    with pytest.raises(KeyError, match="iorn"):
        _fem(ByRegion(region="iorn"))


def test_outside_an_assembly_is_an_error():
    with pytest.raises(RuntimeError, match="knows the cell"):
        ByRegion().per_region({"iron": 0.1})


def test_labels_are_part_of_the_mesh_value():
    """Same labels, same treedef (one executable); other labels, another one."""
    assert scimba.tree_util.tree_structure(_mesh()) == scimba.tree_util.tree_structure(
        _mesh()
    )
    assert _mesh() == _mesh()
    assert _mesh() != _mesh(labelled=False)
    names, label = _mesh().cell_regions()
    assert names == ("iron",)
    assert np.bincount(label).tolist() == [12, 4]


def test_overlapping_regions_are_refused():
    mesh = _mesh()
    with pytest.raises(ValueError, match="overlaps"):
        mesh.label_cells("air", lambda x: x[:, 0] < 0.4)


class FacesByRegion(AbstractWeakForm):
    """``-div(A grad u) = 1`` with A a RegionValue: the SIPG faces read it too."""

    def __init__(self):
        super().__init__(dim=2)
        self.A = RegionValue({"iron": 0.1 * scimba.xp.eye(2)}, default=scimba.xp.eye(2))
        self.f = one

    def bilinear_form(self, u, v):
        return v.gradient("x").dot(self.get_fields()["A"] @ u.gradient("x"))

    def linear_form(self, v):
        return self.get_fields()["f"] * v


class FacesByCoordinates(FacesByRegion):
    """The same A, a coordinate test: each face side is shifted into its cell."""

    def __init__(self):
        super().__init__()
        self.A = lambda x: scimba.xp.where(in_iron(x), 0.1, 1.0) * scimba.xp.eye(2)


def one(x):
    return scimba.xp.ones(())


def test_dg_faces_read_the_region_of_each_side():
    """The SIPG flux sees A of its own cell on each side of the interface.

    A coordinate A is the same function on the faces only because the flux
    evaluates each side at a point pushed into its cell; a RegionValue gets
    there by the cell index, and a side reading the other side's region would
    break the equality on the interface faces. The control (A = I) shows the
    material changes the solution, so the equality is not vacuous.
    """
    by_region = np.asarray(_dg(FacesByRegion()))
    by_coordinates = np.asarray(_dg(FacesByCoordinates()))
    np.testing.assert_allclose(by_region, by_coordinates, rtol=0, atol=1e-12)
    control = FacesByRegion()
    control.A = identity_matrix
    assert np.abs(by_region - np.asarray(_dg(control))).max() > 1e-2
