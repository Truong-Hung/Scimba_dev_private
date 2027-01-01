"""``ArtificialViscosity``: value equality, tensor-product bases, explicit scheme.

It sits in a scheme's aux_data: it must compare by value.
JAX compares the aux_data to find a compiled executable. Compared by identity,
every rebuilt instance recompiled the whole time loop -- measured on the Sod
case, 11.7 s per repetition against 0.27 s.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.finite_volume.hyperbolic import EulerHLLCFlux
from scimba_jax.linear_approximation.galerkin.dg.artificial_viscosity import (
    ArtificialViscosity,
    modal_smoothness_indicator,
    tensor_mode_shells,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    HyperbolicFluxDG,
    SIPGFlux,
)
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    ExplicitTimeDiscreteDGscheme,
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    EulerWeakForm,
    euler_wave_speed_bound,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.time_discrete.butcher_tableau import (
    build_implicit_euler_tableau,
    build_ssprk3_tableau,
)
from tests.test_jax.helpers.linear_approximation import identity_mapping


def taylor_p1(coords, i, mesh):
    return local_taylor_basis(coords, i, mesh, order=1, out_dim=1)


def zero(x):
    return scimba.xp.zeros(1)


MESH = Mesh(
    dim=1,
    n_cells=(4,),
    ref_quad=UnitSquareTensorized(dim=1, order=3),
    mapping=identity_mapping(),
)
VARIABLES = VariablesDG(
    basis=AnalyticBasis(
        nb_basis=2, out_dim=1, mesh=MESH, local_basis=taylor_p1, basis_type="scalar"
    ),
    nb_variables=1,
)
WEAK_FORM = LaplacianWeakForm(dim=1, f=zero)
FLUX = SIPGFlux(sigma=6.0)
TABLEAU = build_implicit_euler_tableau()


def _scheme(viscosity):
    return TimeDiscreteDGscheme(
        spatial_weak_form_factory=WEAK_FORM,
        variables=VARIABLES,
        flux=FLUX,
        butcher_tableau=TABLEAU,
        dt=0.01,
        dirichlet=zero,
        artificial_viscosity=viscosity,
    )


def test_rebuilt_instances_compare_by_value_and_give_one_treedef():
    """Same settings, fresh objects: equal, same hash, same treedef (the same
    compiled executable is reused); other settings differ."""
    assert ArtificialViscosity() == ArtificialViscosity()
    assert hash(ArtificialViscosity()) == hash(ArtificialViscosity())
    assert ArtificialViscosity(nu0=2.0) != ArtificialViscosity()
    first = scimba.tree_util.tree_structure(_scheme(ArtificialViscosity()))
    second = scimba.tree_util.tree_structure(_scheme(ArtificialViscosity()))
    assert first == second
    other = scimba.tree_util.tree_structure(_scheme(ArtificialViscosity(nu0=2.0)))
    assert other != first


# ── Tensor-product bases (multi-D) and the explicit scheme ──────────────────


def test_mode_shells_of_a_tensor_basis():
    """1D: shell n is mode n. 2D Q1: the x, y and xy modes are all of degree 1."""
    order, shells = tensor_mode_shells(4, 1)
    assert order == 3 and list(shells) == [0, 1, 2, 3]
    order, shells = tensor_mode_shells(4, 2)
    assert order == 1 and list(shells) == [0, 1, 1, 1]
    order, shells = tensor_mode_shells(9, 2)
    assert order == 2 and list(shells) == [0, 1, 2, 1, 1, 2, 2, 2, 2]
    with pytest.raises(ValueError, match="tensor-product"):
        tensor_mode_shells(6, 2)


def test_indicator_sees_a_jump_along_one_axis_in_2d():
    """A 2D Q1 cell with an x-slope only: the top shell holds the slope.

    Reading the last mode alone (the xy one, zero here) would call it smooth.
    """
    dofsl = scimba.xp.asarray([[[1.0], [0.8], [0.0], [0.0]]])  # modes 1, y, x, xy
    s = modal_smoothness_indicator(dofsl, dim=2)
    expected = np.log10(0.64 / 1.64)
    assert abs(float(s[0]) - expected) < 1e-12
    # 1D unchanged: the last mode.
    dofsl_1d = scimba.xp.asarray([[[1.0], [0.5], [0.2]]])
    s_1d = modal_smoothness_indicator(dofsl_1d)
    assert abs(float(s_1d[0]) - np.log10(0.04 / 1.29)) < 1e-12


def _sod_schemes(n_cells=11, order=1):
    gamma = 1.4
    mesh = cartesian_mesh([n_cells], quad_order=order + 2)

    def local_basis(y, i, mesh):
        return local_taylor_basis(y, i, mesh, order=order, out_dim=3)

    variables = VariablesDG(
        basis=AnalyticBasis(
            nb_basis=order + 1,
            out_dim=3,
            mesh=mesh,
            local_basis=local_basis,
            basis_type="vec",
        ),
        nb_variables=3,
    )

    def sod(x):
        # Sod smoothed over ~h/3: the L2 projection of the sharp jump inside
        # a cell has negative densities at P1.
        ramp = scimba.xp.tanh((x[0] - 0.5) / 0.03)
        rho = 0.5625 - 0.4375 * ramp
        p = 0.55 - 0.45 * ramp
        return scimba.xp.stack([rho, 0.0 * rho, p / (gamma - 1.0)])

    common = dict(
        spatial_weak_form_factory=EulerWeakForm(dim=1, gamma=gamma),
        variables=variables,
        flux=HyperbolicFluxDG(EulerHLLCFlux(gamma), EulerPDE(dim=1, gamma=gamma)),
        butcher_tableau=build_ssprk3_tableau(),
        dt=0.002,
        dirichlet=sod,
        artificial_viscosity=ArtificialViscosity(
            wave_speed=euler_wave_speed_bound(gamma), nu0=1.0
        ),
    )
    return TimeDiscreteDGscheme(**common), ExplicitTimeDiscreteDGscheme(**common), sod


def test_explicit_scheme_with_viscosity_matches_the_newton_path():
    """Same viscous step through the cell-mass inverses and through Newton.

    A steep Sod front inside a cell (11 cells, x0 = 0.5 mid-cell): viscosity
    is active from the first step.
    """
    newton, explicit, sod = _sod_schemes()
    initial = explicit.initialize(sod)
    nu = explicit.artificial_viscosity.cell_viscosities(explicit.variables, initial)
    assert float(scimba.xp.max(nu)) > 0.0
    out_newton, _ = newton.solve(
        initial, t0=0.0, nt=3, keep_history=False, no_tqdm=True
    )
    out_explicit, _ = explicit.solve(
        initial, t0=0.0, nt=3, keep_history=False, no_tqdm=True
    )
    gap = float(scimba.xp.max(scimba.xp.abs(out_newton - out_explicit)))
    assert gap < 1e-9  # measured 4e-16
    # And the viscosity is really applied on the explicit path (measured 0.31).
    explicit.artificial_viscosity = None
    out_inviscid, _ = explicit.solve(
        initial, t0=0.0, nt=3, keep_history=False, no_tqdm=True
    )
    assert float(scimba.xp.max(scimba.xp.abs(out_explicit - out_inviscid))) > 1e-2
