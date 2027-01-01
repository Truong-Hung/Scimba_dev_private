import functools

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.periodic_dg_scheme import (
    PeriodicEllipticDGscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from tests.test_jax.helpers.linear_approximation import identity_mapping


@functools.cache
def _jitted(fn):
    """``scimba.jit(fn)``, memoised: called eagerly, one residual costs 423
    single-op compilations (4 s on 2x2)."""
    return scimba.jit(fn)


_QUAD_ORDER = 3
_N_CELLS = 4
_POLY_DEGREE = 1
_OUT_DIM = 1
_C_REACTION = 1.0  # keeps -Delta u + c u well-posed on a periodic domain


def _make_assembler(dim):
    mesh = Mesh(
        dim=dim,
        n_cells=[_N_CELLS] * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=_QUAD_ORDER),
        mapping=identity_mapping(),
    )
    basis = AnalyticBasis(
        nb_basis=(_POLY_DEGREE + 1) ** dim,
        out_dim=_OUT_DIM,
        mesh=mesh,
        local_basis=lambda coords, i, m: local_taylor_basis(
            coords, i, m, order=_POLY_DEGREE, out_dim=_OUT_DIM
        ),
        basis_type="scalar",
    )
    variables = VariablesDG(basis=basis, nb_variables=_OUT_DIM)
    pde = EllipticWeakForm(
        dim=dim,
        A=lambda x: scimba.xp.eye(dim),
        b=lambda x: scimba.xp.zeros(dim),
        c=lambda x: scimba.xp.array(_C_REACTION),
        f=lambda x: scimba.xp.array(1.0),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(pde)  # dirichlet=None: periodic
    flux = SIPGFlux(sigma=_POLY_DEGREE * (_POLY_DEGREE + 1), h=1.0 / _N_CELLS)
    return PeriodicEllipticDGscheme(model, variables, flux)


def test_periodic_dg_jvp_matches_dense_jacobian():
    """Regression test for the periodic matrix-free JVP.

    PeriodicEllipticDGscheme adds the wrap-around (periodic) coupling to its
    residual and dense Jacobian, but the base class's
    ``_jacobian_vector_product`` is hardcoded to its own volume + ordinary-
    interior-face terms -- without an override, that JVP silently drops the
    periodic coupling and matrix-free Newton-Krylov diverges. Checks the two
    ways of applying the Jacobian agree exactly.
    """
    assembler = _make_assembler(1)
    dofsl = assembler.variables.dofsl
    jac = _jitted(PeriodicEllipticDGscheme._jacobian_scheme)(assembler, dofsl)
    v = scimba.random.normal(scimba.random.key(0), (scimba.xp.size(dofsl),))

    jvp = _jitted(PeriodicEllipticDGscheme._jacobian_vector_product)(
        assembler, dofsl, v
    )
    assert scimba.xp.allclose(jvp, jac @ v, atol=1e-10)


def test_periodic_dg_rejects_unstructured_mesh():
    """No ``boundary_groups`` to pair opposite sides by index -- see the
    module docstring: periodicity on an ``UnstructuredMesh`` is not
    supported yet, and must fail loudly rather than with a bare
    ``AttributeError`` three frames into ``_axis_pairs``."""
    try:
        pytest.importorskip("gmsh", reason="the O-grid disk is generated with gmsh")
    except OSError:
        pytest.skip("gmsh not available", allow_module_level=True)

    from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk

    order = 1
    macro = macro_mesh_ogrid_disk(radius=1.0, n=1, order=order)
    mesh = UnstructuredMesh(
        nodes=macro.nodes,
        cells=macro.cells,
        ref_quad=UnitSquareTensorized(dim=2, order=_QUAD_ORDER),
        order=order,
    )
    basis = lagrange_basis(mesh, order, _OUT_DIM)
    variables = VariablesDG(basis=basis, nb_variables=_OUT_DIM)
    pde = EllipticWeakForm(
        dim=2,
        A=lambda x: scimba.xp.eye(2),
        b=lambda x: scimba.xp.zeros(2),
        c=lambda x: scimba.xp.array(_C_REACTION),
        f=lambda x: scimba.xp.array(1.0),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(pde)
    flux = SIPGFlux(sigma=order * (order + 1), h=None)

    with pytest.raises(NotImplementedError):
        PeriodicEllipticDGscheme(model, variables, flux)
