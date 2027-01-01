"""DG local terms against values computed by hand, 1D Laplacian, Taylor P1.

The other assembly tests compare two implementations; these compare with
arithmetic. With the normalised Taylor basis ``phi_0 = 1``,
``phi_1 = (x - x_c) / h`` and all DOFs one, ``u = 1 + phi_1`` in every cell:
``grad u = 1/h``, and at every interior face ``u_L = 3/2``, ``u_R = 1/2``,
so the jump is ``[u] = 1`` and the mean gradient ``1/h``.

Former examples: ``examples_jax/dg/assembly/*.py``, whose expected values
still assumed the unnormalised basis ``phi_1 = x - x_c`` and had silently
stopped passing.
"""

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import CenteredFlux, SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from tests.test_jax.helpers.linear_approximation import identity_mapping

N_CELLS = 4
H = 1.0 / N_CELLS
SIGMA = 4.0
N_BASIS = 2


def taylor_p1(coords, i, mesh):
    return local_taylor_basis(coords, i, mesh, order=1, out_dim=1)


def source(x):
    return scimba.xp.sin(scimba.xp.pi * x[0])


def _scheme(flux):
    mesh = Mesh(
        dim=1,
        n_cells=[N_CELLS],
        ref_quad=UnitSquareTensorized(dim=1, order=3),
        mapping=identity_mapping(),
    )
    basis = AnalyticBasis(
        nb_basis=N_BASIS,
        out_dim=1,
        mesh=mesh,
        local_basis=taylor_p1,
        basis_type="scalar",
    )
    variables = VariablesDG(basis=basis, nb_variables=1)
    variables.dofsl = scimba.xp.ones_like(variables.dofsl)
    model = AbstractPhysicalWeakModel.from_weak_form(LaplacianWeakForm(dim=1, f=source))
    return EllipticDGscheme(model, variables, flux)


def _interior_fluxes(scheme):
    """``(flux_L, flux_R)``, each ``(n_interior_faces, n_basis)``."""
    faces = 1 + scimba.xp.arange(N_CELLS - 1)
    g = (faces[:, None] * N_BASIS + scimba.xp.arange(N_BASIS)[None, :]).reshape(-1)
    left, right = scimba.jit(
        scimba.vmap(
            lambda k: scheme.assembly_local_interior_flux_term(
                scheme.variables.dofsl, k
            )
        )
    )(g)
    return left.reshape(-1, N_BASIS), right.reshape(-1, N_BASIS)


def test_volume_centered_and_sipg_terms_against_hand_values():
    """Volume ``int_K grad u . grad phi_j``: 0 for ``phi_0``, ``1/h`` for
    ``phi_1``. Centered ``{u} phi_j``: ``phi_1 = 1/2`` from the left, ``-1/2``
    right. SIPG ``-{grad u}.n v - 1/2 grad v.n [u] + sigma/h [u] v``:
    ``phi_0`` gives ``(sigma - 1)/h`` left and the opposite right, ``phi_1``
    gives ``(sigma/2 - 1)/h`` on both sides."""
    scheme = _scheme(CenteredFlux())
    bilinear, _ = scimba.jit(
        scimba.vmap(
            lambda k: scheme._assembly_local_volume_terms_pure(
                scheme, scheme.variables.dofsl, k
            )
        )
    )(scimba.xp.arange(N_CELLS * N_BASIS))
    bilinear = bilinear.reshape(N_CELLS, N_BASIS)
    assert scimba.xp.allclose(bilinear[:, 0], 0.0, atol=1e-12)
    assert scimba.xp.allclose(bilinear[:, 1], 1.0 / H)

    left, right = _interior_fluxes(scheme)
    assert scimba.xp.allclose(left, scimba.xp.array([1.0, 0.5]))
    assert scimba.xp.allclose(right, scimba.xp.array([-1.0, 0.5]))

    # The traces are read at x_f -/+ 1e-6, so the jump is 1 - 2e-6/h: a
    # relative gap of ~1e-5 on these values, hence the tolerance.
    for sign, fluxes in zip((1.0, -1.0), _interior_fluxes(_scheme(SIPGFlux(SIGMA, H)))):
        assert scimba.xp.allclose(fluxes[:, 0], sign * (SIGMA - 1.0) / H, rtol=1e-4)
        assert scimba.xp.allclose(fluxes[:, 1], (SIGMA / 2 - 1.0) / H, rtol=1e-4)
