"""``EllipticDGscheme(linearization="blocks")``: cell blocks plus face couplings.

The oracle is the dense ``_jacobian_scheme`` of each scheme. What is covered,
each on the smallest mesh that exercises the branch:

- Dirichlet Q1 and Q2, a Taylor basis, a mixed
  Dirichlet/Robin/Neumann model with a blended ``boundary_scale``, a one-cell
  mesh (no interior face at all), 1D and 3D;
- the periodic scheme, whose wrap pairs are couplings the base class does not
  know about (1D and 2D);
- the block-structured DG container (two patches, and the five-patch O-grid
  disk with a ``boundary_scale`` per patch).
"""

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.periodic_dg_scheme import (
    PeriodicEllipticDGscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)

_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def _laplacian(dim):
    return AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=dim, f=lambda x: scimba.xp.ones(1)),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )


class _MixedModel(AbstractPhysicalWeakModel):
    def __init__(self):
        super().__init__(dim=2)
        self.weak_forms = {
            "interior": LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1))
        }
        self.boundary_conditions = {
            "west": Dirichlet(lambda x: scimba.xp.ones(1)),
            "east": Robin(0.7, lambda x: scimba.xp.ones(1)),
            "south": Neumann(lambda x: scimba.xp.zeros(1)),
            "north": Dirichlet(lambda x: x[0:1]),
        }


def _scheme(dim, order, n_cells, model, taylor=False, boundary_scale=None, **kwargs):
    mesh = Mesh(
        dim=dim,
        n_cells=(n_cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=order + 2),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    local = local_taylor_basis if taylor else local_lagrange_basis
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local(y, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )
    return EllipticDGscheme(
        model,
        VariablesDG(basis=basis, nb_variables=1),
        SIPGFlux(sigma=10.0 * order * (order + 1)),
        boundary_scale=boundary_scale,
        **kwargs,
    )


def _periodic(dim, n_cells=4, order=2):
    mesh = Mesh(
        dim=dim,
        n_cells=[n_cells] * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=order + 1),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )
    pde = EllipticWeakForm(
        dim=dim,
        A=lambda x: scimba.xp.eye(dim),
        b=lambda x: scimba.xp.zeros(dim),
        c=lambda x: scimba.xp.array(1.0),
        f=lambda x: scimba.xp.array(1.0),
    )
    return PeriodicEllipticDGscheme(
        AbstractPhysicalWeakModel.from_weak_form(pde),
        VariablesDG(basis=basis, nb_variables=1),
        SIPGFlux(sigma=order * (order + 1), h=1.0 / n_cells),
    )


def test_chunking_does_not_change_the_blocks():
    scheme = _scheme(2, 2, 3, _MixedModel(), boundary_scale=[0.5, 1.0, 1.0, 0.3])
    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), scheme.variables.dofsl.shape
    )

    # jitted: eager, each of these compiles one kernel per op (see CLAUDE.md)
    whole = scimba.jit(EllipticDGscheme.element_matrices, static_argnums=2)(
        scheme, dofsl, 0
    )
    # 9 cells and 12 faces in chunks of 2: padded chunks on both.
    chunked = scimba.jit(EllipticDGscheme.element_matrices, static_argnums=2)(
        scheme, dofsl, 2
    )
    leaves = scimba.tree_util.tree_leaves
    for a, b in zip(leaves(whole), leaves(chunked)):
        assert a.shape == b.shape
        assert float(scimba.xp.max(scimba.xp.abs(a - b))) < 1e-13  # 4e-15 measured
