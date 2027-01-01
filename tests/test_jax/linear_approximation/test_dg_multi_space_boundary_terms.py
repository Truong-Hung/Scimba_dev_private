"""A multi-space DG system: per-space fluxes and per-space boundary keys.

Two DECOUPLED Laplacians, each with its own Dirichlet, Neumann and Robin
sides (every boundary key names its space, ``"1/east"``). The interior
penalty reads the face size (``SIPGFlux(h=None)``), which the multi-space
scheme did not hand its fluxes before 2026-10-03 (a ``KeyError: 'h_face'``).
"""

import jax
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import PerSpaceFlux, SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)
from tests.test_jax.helpers.linear_approximation import identity_mapping

jax.config.update("jax_enable_x64", True)

SOURCES = (1.0, 2.0)
ORDERS = (2, 1)


def _eye(x):
    return scimba.xp.eye(2)


def _one(x):
    return scimba.xp.ones(1)


def _ramp(x):
    return x[0:1]


def _half(x):
    return 0.5 * scimba.xp.ones(1)


# Per space: its conditions, by side -- every kind on both spaces, on
# different sides, so that nothing lines up by accident.
CONDITIONS = (
    {"west": Dirichlet(_one), "east": Robin(0.7, _one), "south": Neumann(_half)},
    {"north": Dirichlet(_ramp), "east": Neumann(_one), "west": Robin(2.0, _ramp)},
)


class _TwoLaplacians(AbstractWeakForm):
    """``-Laplace(u_k) = f_k``, k = 0, 1, sharing nothing."""

    def __init__(self):
        super().__init__(dim=2)
        # Read by the interior penalty, as LaplacianWeakForm declares it.
        self.A = _eye

    def bilinear_form(self, u, v):
        return ParamVecFunction.cat(
            [
                u[0].gradient("x").dot(v[0].gradient("x")),
                u[1].gradient("x").dot(v[1].gradient("x")),
            ]
        )

    def linear_form(self, v):
        return ParamVecFunction.cat([SOURCES[0] * v[0], SOURCES[1] * v[1]])


def _space(order):
    mesh = Mesh(
        dim=2,
        # The smallest mesh with interior faces in both directions and
        # boundary faces on every side.
        n_cells=(2, 2),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=identity_mapping(),
    )
    return VariablesDG(
        basis=lagrange_basis(mesh, order, by_logical=False), nb_variables=1
    )


def _flux(order):
    return SIPGFlux(sigma=10.0 * order * (order + 1), h=None)


def _scheme(fluxes):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", _TwoLaplacians())
    for space, conditions in enumerate(CONDITIONS):
        for side, condition in conditions.items():
            model.add_boundary_condition(f"{space}/{side}", condition)
    flux = [_flux(order) for order in ORDERS]
    spaces = [_space(order) for order in ORDERS]
    if fluxes == "list":
        return EllipticDGscheme(model, spaces, None, flux_list=flux)
    return EllipticDGscheme(model, spaces, PerSpaceFlux(flux))


def test_a_flux_list_is_a_per_space_flux():
    """``flux_list=[...]`` (the earlier spelling) assembles the same system;
    a system with a Dirichlet datum needs one on every space."""
    multi, listed = _scheme("per_space"), _scheme("list")
    assert isinstance(listed.flux, PerSpaceFlux)
    flat = 0.3 * scimba.random.normal(scimba.random.key(3), multi._initial_dofs().shape)
    fn = scimba.jit(EllipticDGscheme._assembly_scheme_pure)
    assert float(scimba.xp.max(scimba.xp.abs(fn(multi, flat) - fn(listed, flat)))) == 0

    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", _TwoLaplacians())
    model.add_boundary_condition("0/west", Dirichlet(_one))
    with pytest.raises(ValueError, match="Dirichlet datum"):
        EllipticDGscheme(
            model, [_space(1), _space(1)], PerSpaceFlux([_flux(1), _flux(1)])
        )
