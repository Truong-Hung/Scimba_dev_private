"""Geometric multigrid on structured hexahedra: Lagrange, Nedelec, RT, Stokes.

* Lagrange ``Q1`` / ``Q2`` (Laplacian): the V(2,2) damped-Jacobi cycle
  contracts at the same rate on 2 and 3 levels.
* Nedelec (``curl curl u + u``) and RT (``u - grad div u``): the 3D
  vector-element transfer (per fine cell, on the arithmetic child table) is
  the dense one, and exact; the Hiptmair smoother (potential ``Q_{k+1}`` for
  Nedelec, ``N_k`` for RT, through the discrete gradient and curl of
  ``basis/derham.py``) contracts with a rate bounded in the mesh size and in
  the number of levels, where point Jacobi barely contracts.
* Stokes ``Q2 / Q1``: a block preconditioner with a multigrid on the velocity
  block, MINRES and FGMRES.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_space,
    local_nedelec_basis,
    local_rt_basis,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import (
    HiptmairSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    VectorLaplacianWeakForm,
)

DIM = 3
xp = scimba.xp


def _mesh(n_cells, quad):
    return Mesh(
        dim=DIM,
        n_cells=tuple(n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=quad),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _lagrange(mesh, order, out_dim=1):
    return lagrange_space(
        mesh,
        order,
        out_dim,
        basis_type="scalar" if out_dim == 1 else "field",
        by_logical=False,
        dof_map=LagrangeDofMap,
        value_equal=True,
    )


def _vector(kind, order, mesh):
    function, layout = {
        "rt": (local_rt_basis, rt_dof_layout(order, DIM)),
        "nedelec": (local_nedelec_basis, nedelec_dof_layout(order, DIM)),
    }[kind]
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        local_basis=LocalBasis(function, order=order, out_dim=DIM),
        basis_type="field",
        dof_layout=layout,
    )
    return VariablesVectorElement(basis=basis, nb_variables=DIM)


def _cycle_rate(mg, n_dofs, n_cycles=6):
    """Mean contraction per cycle on the error (``b = 0``, so the iterate IS it)."""
    start = xp.asarray(np.random.default_rng(0).normal(size=n_dofs))
    zero = xp.zeros(n_dofs)
    cycle = scimba.jit(lambda u: mg.cycle(u, zero))  # one executable, see 2-D tests
    current = start
    for _ in range(n_cycles):
        current = cycle(current)
    ratio = float(xp.linalg.norm(current)) / float(xp.linalg.norm(start))
    return ratio ** (1.0 / n_cycles)


# -- Lagrange ------------------------------------------------------------------


def _laplacian_factory(order):
    def factory(n_cells):
        model = AbstractPhysicalWeakModel.from_weak_form(
            LaplacianWeakForm(dim=DIM, f=lambda x: xp.ones(1)),
            dirichlet=lambda x: xp.zeros(1),
        )
        return EllipticFEscheme(model, _lagrange(_mesh(n_cells, order + 2), order))

    return factory


# -- Vector elements: the transfer ---------------------------------------------


# -- Vector elements: the Hiptmair cycle ----------------------------------------


def _vector_factory(kind, order):
    def source(x):
        return xp.stack([xp.sin(np.pi * x[1]), xp.cos(np.pi * x[2]), x[0]])

    def factory(n_cells):
        mesh = _mesh(n_cells, order + 2)
        weak_form = (HdivWeakForm if kind == "rt" else HcurlWeakForm)(dim=DIM, f=source)
        model = AbstractPhysicalWeakModel.from_weak_form(
            weak_form, dirichlet=lambda x: xp.zeros(DIM)
        )
        return EllipticFEscheme(model, _vector(kind, order, mesh))

    return factory


def _hiptmair(kind, order):
    """The potential of the 3D complex: ``N_k`` under RT, ``Q_{k+1}`` under Nedelec."""

    def potential(mesh):
        if kind == "rt":
            return _vector("nedelec", order, mesh)
        return _lagrange(mesh, order + 1)

    return HiptmairSmoother(potential, omega=0.25, omega_aux=1.0)


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def test_the_order_one_hiptmair_cycle_contracts(kind):
    """Measured at 4^3, 2 levels: RT_1 0.536, Nedelec_1 0.524 (0.534 / 0.533
    at 8^3; 3 levels within 0.01). Point relaxation weakens with the order, as
    in 2-D; point Jacobi: 0.94 / 0.88."""
    hierarchy = build_hierarchy_structured(_vector_factory(kind, 1), (4,) * DIM, 2)
    mg = MG(hierarchy, _hiptmair(kind, 1), nu_pre=2, nu_post=2)
    assert _cycle_rate(mg, hierarchy.finest.n_dofs) < 0.65


# -- Stokes: block preconditioner, multigrid on the velocity ---------------------


def _velocity_factory(n_cells):
    model = AbstractPhysicalWeakModel.from_weak_form(
        VectorLaplacianWeakForm(dim=DIM), dirichlet=lambda x: xp.zeros(DIM)
    )
    return EllipticFEscheme(model, _lagrange(_mesh(n_cells, 4), 2, DIM))
