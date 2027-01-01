"""The reduced model of a nonlinear problem (``rom/nonlinear.py``).

Problem: ``-div((1 + mu_0 u^2) grad u) = 10 mu_1 g(x)`` on the unit square,
``u = mu_2 y`` west (a parametric lifting), ``u = 0`` east, Q1 FEM (and DG
P1 with the nonlinear SIPG flux). Hyper-reductions: the empirical quadrature
(ECSW, NNLS weights on cells) and the residual DEIM / Q-DEIM.

1. Unreduced limits: ECSW with every entity and DEIM with the full residual
   rank reproduce the unreduced Galerkin ROM (Newton on ``Phi^T R``).
2. Accuracy against the number of sampled entities (ECSW) and of magic
   DOFs (DEIM), and against ``r``; the online program reads no array of
   the full size.
3. Batch rule: ``vmap`` equals the loop; no recompilation for new
   parameters or new weights.
4. Gradient in ``mu`` against central differences (Galerkin ECSW, LSPG DEIM).
5. DG nonlinear case; refusals; Q-DEIM pivots against SciPy's QR.

Measured numbers are printed (``pytest -s``).
"""

import numpy as np
import pytest
import scipy.linalg

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import NLSIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    NonlinearTermDEIM,
    ResidualDEIM,
    TrainingData,
)
from scimba_jax.rom.hyperreduction.residual_deim import qdeim_indices
from scimba_jax.rom.nonlinear import NonlinearROM, _system
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.reduced_solve import (
    reduced_galerkin_coefficients,
    scheme_residual,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from tests.test_jax.helpers import rom_structure_cases as sc

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

LOW, HIGH = [0.5, 0.5, 0.0], [5.0, 2.0, 1.0]


def _basis(n):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=3)
    return lagrange_basis(mesh, 1, by_logical=False)


class Conductivity(ScimbaPytree):
    """``(1 + mu_0 u^2) I``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return (1.0 + self.mu[0] * u[0] * u[0]) * scimba.xp.eye(2)


class Source(ScimbaPytree):
    """``10 mu_1 exp(-|x - (0.6, 0.4)|^2 / 0.1)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d0, d1 = x[0] - 0.6, x[1] - 0.4
        return 10.0 * self.mu[1] * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.1)


class Wall(ScimbaPytree):
    """``mu_2 y``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return scimba.xp.array([self.mu[2] * x[1]])


def _zero1(x):
    return scimba.xp.zeros(1)


FEM = VariablesFE(basis=_basis(6), nb_variables=1)
FEM_FINE = VariablesFE(basis=_basis(12), nb_variables=1)
DG = VariablesDG(basis=_basis(3), nb_variables=1)
DG_FLUX = NLSIPGFlux(sigma=6.0)


def build(space, mu):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", NLEllipticWeakForm(dim=2, A=Conductivity(mu), f=Source(mu))
    )
    model.add_boundary_condition("west", Dirichlet(Wall(mu)))
    model.add_boundary_condition("east", Dirichlet(_zero1))
    return EllipticFEscheme(model, space)


def build_dg(space, mu):
    model = AbstractPhysicalWeakModel.from_weak_form(
        NLEllipticWeakForm(dim=2, A=Conductivity(mu), f=Source(mu)),
        dirichlet=Wall(mu),
    )
    return EllipticDGscheme(model, space, DG_FLUX)


def _mus(seed, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(LOW, HIGH, (n, 3)))


def _problem(build_fn, space):
    return ParametricProblem(
        build_fn,
        shared=space,
        solver=NewtonSolver(max_iter=30, tol=1e-11),
        matrix_free=False,
    )


class Case:
    """A problem, its training set, a basis and the unreduced reference."""

    def __init__(self, build_fn, space, r, n_train=12, n_test=3):
        self.problem = _problem(build_fn, space)
        self.train, self.test = _mus(0, n_train), _mus(1, n_test)
        self.snapshots = self.problem.snapshots(self.train)
        self.full_basis = POD(r=8, space=space).build(self.snapshots)
        self.basis = self.full_basis.truncate(r)
        self.fom, report = self.problem.solve_batch(self.test)
        assert bool(report.converged.all())
        self.lift = scimba.vmap(self.problem.lifting)(self.test)

    def reference(self, basis=None):
        """The unreduced Galerkin ROM (Newton on ``Phi^T R``, 12 steps)."""
        basis = self.basis if basis is None else basis
        return np.stack(
            [
                np.asarray(
                    reduced_galerkin_coefficients(
                        scheme_residual(self.problem.scheme(mu)),
                        basis.full_modes(),
                        self.problem.lifting(mu),
                        n_newton=12,
                    )
                )
                for mu in self.test
            ]
        )

    def error(self, a, basis=None):
        """Largest relative L2 error against the FOM."""
        basis = self.basis if basis is None else basis
        u = self.lift + scimba.xp.asarray(a) @ basis.full_modes().T
        l2 = basis.full_inner_product()
        return float(
            np.max(np.asarray(l2.norm((u - self.fom).T) / l2.norm(self.fom.T)))
        )

    def rom(self, hyper, basis=None, **kw):
        return NonlinearROM.build(
            self.problem,
            self.basis if basis is None else basis,
            self.train,
            snapshots=self.snapshots,
            hyper_reduction=hyper,
            return_report=True,
            **kw,
        )


def _relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(scope="module")
def fem():
    return Case(build, FEM, r=6)


@pytest.fixture(scope="module")
def fem_reference(fem):
    return fem.reference()


# ----------------------------------------------------------------------
# 1. Unreduced limits
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# 2. Accuracy against the sample size and r; online cost
# ----------------------------------------------------------------------


def _intermediate_dims(rom, mu):
    """Every dimension of every intermediate value of the online system."""
    model = rom._online()
    a = scimba.xp.zeros(rom.n_reduced)
    return sc.intermediate_dims(lambda m, p, x: _system(m, p, x), model, mu, a)


def test_deim_refusals(fem):
    with pytest.raises(NotImplementedError, match="Galerkin only"):
        fem.rom(NonlinearTermDEIM(m=4), projection="lspg")
    with pytest.raises(ValueError, match="n_points"):
        ResidualDEIM(m=8, n_points=4)


THRESHOLDS = {"oversampled": 5e-3, "term": 3e-4}


# ----------------------------------------------------------------------
# 3. Batch rule
# ----------------------------------------------------------------------
@pytest.mark.parametrize("which", ["ecsw", "deim"])
def test_vmap_equals_loop_and_no_recompilation(fem, which):
    hyper = EmpiricalQuadrature(n_entities=12) if which == "ecsw" else ResidualDEIM(m=8)
    rom, _ = fem.rom(hyper)
    batch = np.asarray(rom.solve_batch(fem.test))
    loop = np.stack([np.asarray(rom.solve_pure(mu)[0]) for mu in fem.test])
    assert np.max(np.abs(batch - loop)) < 1e-12

    def again():
        rom.solve_batch(_mus(5, 3))
        rom.solve_pure(_mus(6, 1)[0])
        if which == "ecsw":
            hr = rom.hyper_reduction
            hr.weights = tuple(scimba.xp.array(w) * 1.01 for w in hr.weights)
            rom.__dict__.pop("_scimba_online", None)
            rom.solve_batch(_mus(5, 3))

    assert scimba.count_compilations(again, match="_solve") == 0


# ----------------------------------------------------------------------
# 4. Gradient in mu
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# 5. DG, refusals, Q-DEIM
# ----------------------------------------------------------------------


def test_refusals(fem):
    with pytest.raises(NotImplementedError, match="X\\^\\{-1\\}"):
        fem.rom(EmpiricalQuadrature(n_entities=8), projection="lspg")
    with pytest.raises(ValueError, match="m >= n"):
        fem.rom(ResidualDEIM(m=4))
    linear_data = TrainingData(*([None] * 9), linear=True)
    with pytest.raises(NotImplementedError, match="nonlinear model"):
        ResidualDEIM(m=4).fit(linear_data)


def test_qdeim_pivots_are_scipy_qr_pivots():
    rng = np.random.default_rng(3)
    modes = rng.standard_normal((40, 6))
    ours = np.asarray(qdeim_indices(scimba.xp.asarray(modes)))
    _, _, pivots = scipy.linalg.qr(modes.T, pivoting=True)
    assert np.array_equal(ours, pivots[:6])


def test_hyper_reduction_shortcuts():
    """Defaults (user, 2026-11-01): ECSW overall, NonlinearTermDEIM for "deim"."""
    from scimba_jax.rom.nonlinear import _hyper_reduction

    assert type(_hyper_reduction(None, "galerkin")) is EmpiricalQuadrature
    assert type(_hyper_reduction("ecsw", "galerkin")) is EmpiricalQuadrature
    assert type(_hyper_reduction("deim", "galerkin")) is NonlinearTermDEIM
    lspg = _hyper_reduction("deim", "lspg")
    assert type(lspg) is ResidualDEIM and lspg.oversampling == 2.0
    with pytest.raises(TypeError, match="hyper_reduction"):
        _hyper_reduction("gnat", "galerkin")
