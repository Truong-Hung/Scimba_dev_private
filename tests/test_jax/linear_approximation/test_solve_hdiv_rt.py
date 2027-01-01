"""End-to-end H(div) solve on Raviart-Thomas: ``u - grad(div u) = f``.

The first problem the whole RT construction is actually *solved* on, as
opposed to projected onto. Coercive on H(div), so one space suffices and the
system stays symmetric positive definite -- the mixed Darcy formulation would
be a saddle point and need MINRES or Uzawa rather than the CG used here.

The manufactured solution has ``u.n = 0`` on the whole boundary, which is the
only strong constraint this space implements: the DOF is a flux, so
constraining it prescribes the moment of ``g.n``, and only the homogeneous
case makes every moment zero without a lifting.

The convergence rates live in the ``fem_convergence`` benchmark, which sweeps
every order: a refinement study is a full run, not a unit test, and it
was the slowest thing in this suite. What stays here is what a unit test
is for: the DOF layout, the trace on the boundary, and the errors the
space must refuse.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_rt_basis,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm

DIM = 2


def u_exact(x):
    """Vanishing normal trace on all four sides: u_x = 0 at x = 0, 1; u_y = 0."""
    return scimba.xp.array(
        [scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1]), 0.0]
    )


def _div_u(x):
    return (
        scimba.xp.pi
        * scimba.xp.cos(scimba.xp.pi * x[0])
        * scimba.xp.sin(scimba.xp.pi * x[1])
    )


def source(x):
    """f = u - grad(div u), differentiated rather than written out by hand."""
    return u_exact(x) - scimba.grad(_div_u)(x)


def _scheme(n_cells, dirichlet=None, order=0):
    mesh = Mesh(
        dim=DIM,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * order + 4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    layout = rt_dof_layout(order)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local_rt_basis(y, i, m, order=order, out_dim=DIM),
        basis_type="field",
        dof_layout=layout,
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        HdivWeakForm(dim=DIM, f=source),
        dirichlet=dirichlet
        if dirichlet is not None
        else (lambda x: scimba.xp.zeros(DIM)),
    )
    return EllipticFEscheme(
        model, VariablesVectorElement(basis=basis, nb_variables=DIM)
    )


def test_dof_space_is_one_scalar_per_face():
    """The residual lives on faces, not on nodes-times-components."""
    scheme = _scheme(4)
    n_faces = int(scheme.variables.mesh.n_faces)
    assert scheme.variables.dofsl.shape == (n_faces, 1)
    res = EllipticFEscheme._assembly_scheme_pure(scheme, scheme.variables.dofsl)
    assert res.shape == (n_faces,)


def test_refuses_a_non_homogeneous_datum():
    """Rather than imposing point values of g on DOFs that are fluxes."""
    with pytest.raises(NotImplementedError, match="moment"):
        _scheme(4, dirichlet=lambda x: scimba.xp.ones(DIM))


@pytest.mark.parametrize("order", [1, 2])
def test_higher_order_dof_count(order):
    """Face DOFs are shared, interior ones are not -- so the total is neither
    ``n_cells * nb_basis`` nor ``n_faces``."""
    scheme = _scheme(4, order=order)
    mesh = scheme.variables.mesh
    expected = int(mesh.n_faces) * (order + 1) + mesh.n_cells_total * 2 * order * (
        order + 1
    )
    assert scheme.variables.dofsl.shape == (expected, 1)


def test_boundary_dofs_are_dofs_not_faces():
    """With k+1 DOFs per face, a boundary face contributes k+1 constraints.

    Returning face indices instead constrains DOF f rather than DOFs
    f*(k+1)..f*(k+1)+k: it raises nothing, and the solve simply stops
    converging.
    """
    for order in (0, 1, 2):
        scheme = _scheme(4, order=order)
        bnd = scheme.variables.boundary_dofs()
        n_boundary_faces = 4 * 4  # 4 sides of a 4x4 mesh
        assert len(bnd) == n_boundary_faces * (order + 1)
        assert len(np.unique(bnd)) == len(bnd)
