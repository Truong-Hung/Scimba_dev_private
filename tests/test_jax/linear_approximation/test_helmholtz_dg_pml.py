"""Helmholtz on DG, the perfectly matched layer, and gradients through the CSL solve.

Small on purpose: each property is algebraic (an identity of the assembled
operator, a flux on continuous traces) or shows on two or three coarse meshes.
Each threshold states the value measured when it was set.
"""

import jax
import numpy as np
import scipy.special as sp

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import HelmholtzSIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.helmholtz import (
    shifted_laplacian_preconditioner,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
    PerfectlyMatchedLayer,
)
from scimba_jax.physical_models.weak_boundary_conditions import ComplexRobin, Dirichlet
from scimba_jax.utils.bessel import hankel1_0
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)

NORMALS = {
    "west": (-1.0, 0.0),
    "east": (1.0, 0.0),
    "south": (0.0, -1.0),
    "north": (0.0, 1.0),
}
K = 10.0
SIGMA = 0.05
X0 = scimba.xp.array([0.5, 0.5])
DELTA = 0.3


class _Affine:
    """``y -> lo + (hi - lo) y`` (module-level, compared by value)."""

    def __init__(self, lo, hi, inverse=False):
        self.lo, self.hi, self.inverse = lo, hi, inverse

    def __call__(self, y):
        if self.inverse:
            return (y - self.lo) / (self.hi - self.lo)
        return self.lo + (self.hi - self.lo) * y

    def __eq__(self, other):
        return isinstance(other, _Affine) and vars(self) == vars(other)

    def __hash__(self):
        return hash((self.lo, self.hi, self.inverse))


def _mesh(lo, hi, n, quad):
    return Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=quad),
        mapping=Mapping(
            mappings=[InvertibleFunction(_Affine(lo, hi), _Affine(lo, hi, True))]
        ),
        is_identity_mapping=False,
    )


def _basis(mesh, order):
    return lagrange_basis(mesh, order, 2, basis_type="vec", by_logical=False)


def gaussian(x):
    return scimba.xp.array(
        [scimba.xp.exp(-scimba.xp.sum((x - X0) ** 2) / (2 * SIGMA**2)), 0.0]
    )


def zero(x):
    return scimba.xp.zeros(2)


class Medium(ScimbaPytree):
    """``k^2 (1 + θ bump)``: a coefficient carrying a differentiable parameter."""

    def __init__(self, theta):
        self.theta = scimba.xp.asarray(theta)

    def __call__(self, x):
        return K**2 * (
            1.0 + self.theta * scimba.xp.exp(-scimba.xp.sum((x - 0.4) ** 2) / 0.02)
        )


def pml_model(shift=0.0, medium=None, delta=DELTA):
    """The model alone: what may be rebuilt inside a trace, unlike the mesh."""
    model = AbstractPhysicalWeakModel(dim=2)
    pml = PerfectlyMatchedLayer((0.0, 1.0, 0.0, 1.0), delta, K) if delta else None
    kappa = K**2 if medium is None else medium
    model.add_weak_form(
        "main", HelmholtzWeakForm(2, kappa, gaussian, kappa_im=shift, pml=pml)
    )
    for side in NORMALS:
        model.add_boundary_condition(side, Dirichlet(zero))
    return model


def pml_scheme(kind, n, order=1, shift=0.0, medium=None, delta=DELTA):
    """A Gaussian source in a PML (Dirichlet on its outer boundary)."""
    model = pml_model(shift, medium, delta)
    mesh = _mesh(-delta, 1.0 + delta, n, order + 3)
    if kind == "FEM":
        return EllipticFEscheme(
            model, VariablesFE(basis=_basis(mesh, order), nb_variables=2)
        )
    variables = VariablesDG(basis=_basis(mesh, order), nb_variables=2)
    flux = HelmholtzSIPGFlux(10.0 * order * (order + 1), h=(1 + 2 * delta) / n)
    return EllipticDGscheme(model, variables, flux)


def test_hankel_matches_scipy():
    x = np.linspace(0.05, 60.0, 4000)
    value = np.asarray(hankel1_0(scimba.xp.asarray(x)))
    exact = sp.hankel1(0, x)
    # measured 6.2e-8 (the rational fits' accuracy)
    assert np.max(np.abs(value - exact) / np.abs(exact)) < 2e-7
    derivative = scimba.vmap(scimba.grad(lambda t: hankel1_0(t).imag))(
        scimba.xp.asarray(x[::50])
    )
    assert np.allclose(np.asarray(derivative), -sp.y1(x[::50]), rtol=1e-5, atol=1e-7)


def test_pml_is_the_identity_in_the_box_and_damps_outside():
    pml = PerfectlyMatchedLayer((0.0, 1.0, 0.0, 1.0), DELTA, K)
    inside = scimba.xp.array([0.3, 0.8])
    assert np.allclose(pml.diffusion(inside), np.eye(2))
    assert np.allclose(pml.diffusion_im(inside), 0.0)
    assert np.allclose(pml.jacobian(inside), [1.0, 0.0])
    outside = scimba.xp.array([1.2, 0.5])  # in the layer, along x only
    a = pml.sigma_max / K * (0.2 / DELTA) ** 2
    assert np.allclose(pml.jacobian(outside), [1.0, a])
    other = PerfectlyMatchedLayer((0.0, 1.0, 0.0, 1.0), DELTA, 2.0 * K)
    # k0 a leaf: two frequencies, one structure (what a vmap over them needs)
    assert scimba.tree_util.tree_structure(pml) == scimba.tree_util.tree_structure(
        other
    )


def test_flux_jumps_vanish_on_continuous_traces():
    """Consistency: equal traces on both sides leave only the averaged flux."""
    flux = HelmholtzSIPGFlux(30.0, h=0.1, k=K, alpha=0.5, beta=0.5)
    rng = np.random.default_rng(0)
    u, grad_u = (
        scimba.xp.asarray(rng.normal(size=2)),
        scimba.xp.asarray(rng.normal(size=(2, 2))),
    )
    v, grad_v = (
        scimba.xp.asarray(rng.normal(size=2)),
        scimba.xp.asarray(rng.normal(size=(2, 2))),
    )
    n = scimba.xp.array([1.0, 0.0])
    fields = {"h_face": 0.1}
    left, right = flux(
        (u, v, grad_u, grad_v, n, fields), (u, v, grad_u, grad_v, -n, fields)
    )
    assert np.allclose(left, (grad_u @ n) * v)
    assert np.allclose(right, (grad_u @ -n) * v)


def test_dg_with_pml_is_complex_symmetric():
    """``J^T = P J P``: the complex matrix is symmetric, PML included.

    What makes ``adjoint="complex_symmetric"`` exact. Measured 8e-17; with the
    complex ``Λ`` applied to the test gradient as to a trial one it was 5.6e-2.
    """
    scheme = pml_scheme("DG", 2)
    dofs = scheme._initial_dofs()
    n = scimba.xp.size(dofs)
    jac = EllipticDGscheme._make_jacobian_fn()(scheme, dofs).reshape(n, n)
    p = scimba.xp.broadcast_to(scimba.xp.array([1.0, -1.0]), dofs.shape).reshape(-1)
    assert float(
        scimba.xp.linalg.norm(jac.T - p[:, None] * jac * p[None, :])
    ) < 1e-12 * float(scimba.xp.linalg.norm(jac))


class _PlaneWaveRobin:
    """``g = d_n u - i k u`` of ``u = e^{i k d.x}`` on the side of normal ``n``."""

    def __init__(self, normal):
        self.normal = tuple(normal)

    def __call__(self, x):
        d = scimba.xp.array([np.cos(0.4), np.sin(0.4)])
        phase = 6.0 * (d @ x)
        i_u = scimba.xp.array([-scimba.xp.sin(phase), scimba.xp.cos(phase)])
        return 6.0 * (d @ scimba.xp.asarray(self.normal)) * i_u - 6.0 * i_u


def test_sipg_error_on_a_plane_wave_on_a_coarse_mesh():
    # The rate under refinement (order 3.10 for Q2) is a convergence study,
    # kept out of the tests.
    d = scimba.xp.array([np.cos(0.4), np.sin(0.4)])
    points = scimba.xp.asarray(np.random.default_rng(1).uniform(0.02, 0.98, (1500, 2)))
    exact = np.asarray(
        scimba.vmap(
            lambda x: scimba.xp.array(
                [scimba.xp.cos(6.0 * d @ x), scimba.xp.sin(6.0 * d @ x)]
            )
        )(points)
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", HelmholtzWeakForm(2, 36.0))
    for side, normal in NORMALS.items():
        model.add_boundary_condition(
            side, ComplexRobin(0.0, -6.0, _PlaneWaveRobin(normal))
        )
    variables = VariablesDG(basis=_basis(_mesh(0.0, 1.0, 2, 4), 2), nb_variables=2)
    scheme = EllipticDGscheme(model, variables, HelmholtzSIPGFlux(90.0, h=0.5))
    solved = EllipticDGscheme.solve(scheme, solver=LinearSolve())
    value = np.asarray(solved.variables.evaluate(points))
    # measured 1.37e-1 at n = 2 (1.60e-2 at n = 4, order 3.10)
    assert np.linalg.norm(value - exact) / np.linalg.norm(exact) < 0.19


def test_a_relinearised_shifted_laplacian_keeps_sweeping_its_own_operator():
    """``MG.relinearise`` must carry ``own_operator`` over.

    Dropped, a relinearised CSL cycle took the solver's UNSHIFTED operator for
    its finest sweeps while its blocks and coarse level stayed shifted -- what
    every relinearised preconditioner of the FWI did.
    """

    def factory(n_cells, shift=0.0, medium=None):
        return pml_scheme("FEM", n_cells[0], shift=shift, medium=medium or Medium(0.3))

    multigrid = shifted_laplacian_preconditioner(factory, (8, 8), shift=2 * K)
    shifted = factory((8, 8), shift=2 * K)
    again = multigrid.relinearise(
        scimba.xp.zeros(scimba.xp.size(shifted._initial_dofs())), scheme=shifted
    )
    assert not multigrid.wants_operator
    assert not again.wants_operator


def test_fe_fields_evaluate_through_the_mapped_pml_box():
    """Point evaluation on the stretched box locates the cells through the
    affine map: constant DOFs give the constant field (partition of unity)."""
    variables = VariablesFE(
        basis=_basis(_mesh(-DELTA, 1 + DELTA, 2, 4), 1), nb_variables=2
    )
    variables.dofsl = scimba.xp.ones_like(variables.dofsl)
    points = scimba.xp.asarray([[-0.2, 0.1], [0.5, 0.5], [1.25, 0.9]])
    assert np.allclose(np.asarray(variables.evaluate(points)), 1.0)
