"""``EllipticDGscheme``: fast volume and interior faces against the general path.

The default (``assembly="auto"``) reads the volume form through jet probes and
the interior faces' flux through the two sides' jets, contracting both with
tables of the basis. ``assembly="general"`` is the oracle: residual, cell
blocks and face couplings must agree to rounding. Cases: a Laplacian, an
advection-diffusion with variable coefficients (SIPG plus upwind, the advection
field read at the face), a diffusion depending on the solution (``A(x, u)``,
read through the fields at the face); Lagrange and Taylor bases; a uniform and
a stretched mesh (the latter reads unit-cell points and stored geometry).
Meshes are the smallest that give interior faces in both directions.
"""

import jax
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    NLSIPGFlux,
    SIPGFlux,
    SumFlux,
    UpwindFlux,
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
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)

jax.config.update("jax_enable_x64", True)


def _identity(x):
    return x


def _stretch(x):
    return x + 0.4 * x**2


def _stretch_inv(y):
    return (-1.0 + scimba.xp.sqrt(1.0 + 1.6 * y)) / 0.8


MAPPINGS = {
    "uniform": Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    "stretched": Mapping(mappings=[InvertibleFunction(_stretch, _stretch_inv)]),
}


def _model(form):
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: 0.1 * scimba.xp.ones(1)
    )


def _laplacian(order):
    model = _model(LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)))
    return model, SIPGFlux(sigma=10.0 * order * (order + 1))


def _advection_diffusion(order):
    model = _model(
        EllipticWeakForm(
            dim=2,
            A=lambda x: (1.0 + x[0] ** 2) * scimba.xp.eye(2),
            b=lambda x: scimba.xp.array([1.0, 0.5 + x[0]]),
            c=lambda x: 2.0 + x[1],
            f=lambda x: scimba.xp.ones(1),
        )
    )
    flux = SumFlux([SIPGFlux(sigma=10.0 * order * (order + 1)), UpwindFlux()])
    return model, flux


def _nonlinear_diffusion(order):
    model = _model(
        NLEllipticWeakForm(
            dim=2,
            A=lambda x, u: (1.0 + u[0] ** 2) * scimba.xp.eye(2),
            b=lambda x, u: scimba.xp.array([1.0, 0.0]),
            c=lambda x, u: 1.0,
            f=lambda x: scimba.xp.ones(1),
        )
    )
    return model, NLSIPGFlux(sigma=10.0 * order * (order + 1))


MODELS = {
    "Laplacian": _laplacian,
    "advection-diffusion": _advection_diffusion,
    "A(x, u)": _nonlinear_diffusion,
}


def _pair(make, order, mesh_kind, taylor):
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=MAPPINGS[mesh_kind],
    )
    local = local_taylor_basis if taylor else local_lagrange_basis
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local(y, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )
    model, flux = make(order)
    return tuple(
        EllipticDGscheme(
            model, VariablesDG(basis=basis, nb_variables=1), flux, assembly=assembly
        )
        for assembly in ("general", "auto")
    )


def _relative(a, b):
    return float(scimba.xp.max(scimba.xp.abs(a - b)) / scimba.xp.max(scimba.xp.abs(b)))


# Representative cases (each model, both orders, both meshes and bases at least
# once); the full 24-case product checks the same paths.
@pytest.mark.parametrize(
    "order, model, mesh_kind, taylor",
    [
        (1, "Laplacian", "uniform", False),
        (2, "Laplacian", "stretched", True),
        (1, "advection-diffusion", "stretched", True),
        (2, "A(x, u)", "stretched", False),
    ],
)
def test_volume_and_faces_match_the_general_path(order, model, mesh_kind, taylor):
    general, fast = _pair(MODELS[model], order, mesh_kind, taylor)
    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), general.variables.dofsl.shape
    )
    residual = scimba.jit(EllipticDGscheme._assembly_scheme_pure)
    blocks = scimba.jit(EllipticDGscheme.element_matrices_and_residual)

    res_g, res_f = residual(general, dofsl), residual(fast, dofsl)
    (cells_g, couplings_g), res2_g = blocks(general, dofsl)
    (cells_f, couplings_f), res2_f = blocks(fast, dofsl)
    # Both fast paths active: the test checks the engine, not a fallback.
    assert fast._fast_plan is not None and fast._face_refs is not None
    label = f"{model}, Q{order}, {mesh_kind}, {'Taylor' if taylor else 'Lagrange'}"
    assert _relative(res_f, res_g) <= 1e-12, label
    assert _relative(res2_f, res2_g) <= 1e-12, label
    assert _relative(cells_f, cells_g) <= 1e-12, label
    for (_, _, block_f), (_, _, block_g) in zip(couplings_f, couplings_g):
        assert _relative(block_f, block_g) <= 1e-12, label


def test_a_system_volume_matches_the_general_path():
    """Euler on a "vec" Taylor basis: the test jet (1 + dim entries) is shorter
    than the output (4 equations), so the point program is read in forward mode.
    """
    from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
        EulerHLLCFlux,
    )
    from scimba_jax.linear_approximation.galerkin.dg.flux import HyperbolicFluxDG
    from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
        EulerWeakForm,
    )
    from scimba_jax.physical_models.conservative_pde.euler import EulerPDE

    order, out_dim = 1, 4
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=MAPPINGS["uniform"],
    )
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=lambda y, i, m: local_taylor_basis(
            y, i, m, order=order, out_dim=out_dim
        ),
        basis_type="vec",
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        EulerWeakForm(dim=2, gamma=1.4), dirichlet=None
    )
    flux = HyperbolicFluxDG(EulerHLLCFlux(1.4), EulerPDE(dim=2, gamma=1.4))
    general, fast = (
        EllipticDGscheme(
            model,
            VariablesDG(basis=basis, nb_variables=out_dim),
            flux,
            assembly=assembly,
        )
        for assembly in ("general", "auto")
    )
    dofsl = 0.05 * scimba.random.normal(
        scimba.random.key(1), general.variables.dofsl.shape
    )
    # An admissible state: rho = 1, E = 3 on the means.
    dofsl = dofsl.at[:, 0, 0].add(1.0).at[:, 0, -1].add(3.0)
    residual = scimba.jit(EllipticDGscheme._assembly_scheme_pure)
    res_g, res_f = residual(general, dofsl), residual(fast, dofsl)
    assert fast._fast_plan is not None
    assert _relative(res_f, res_g) <= 1e-12
