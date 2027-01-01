"""The residual metric of the LSPG / Petrov-Galerkin projections (phase PC).

``residual_metric=`` (``rom/residual_metric.py``): an ``InnerProduct`` or a
linear preconditioner ``P`` (``Y = P^T P``), independent of the basis inner
product; hyper-reduced, ``P`` is applied offline to the ``m`` residual modes.

1. The protocol: Gram matrices, ``P`` from the energy product / a multigrid,
   refusals, and the DEFAULT unchanged (the old expressions, bitwise).
2. (moved to the benchmark, see below)
3. A multigrid of the linear part as ``P``: one and two V-cycles against the
   exact inverse.
4. ``ReducedTimeScheme``: the time-discrete LSPG in a metric (``Y = X^{-1}``
   given explicitly equals the default; ``P`` with ``P^T P = X^{-1}`` too).
5. ``test="petrov"``.

The TP of the course (its errors with ``Y = I`` against ``P = L_0^{-1}``,
hyper-reduced = full metric, the report, ``FullDecode`` against the old
expression) and the 2D nonlinear diffusion with ``P`` a V-cycle are in
``benchmarks/slow_tests/test_jax/rom/residual_metric.py``.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import ResidualDEIM
from scimba_jax.rom.hyperreduction.operator_eim import _gram, l2_product
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.residual_metric import (
    MultigridInverse,
    PreconditionedMetric,
    resolve_residual_metric,
)
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_time_cases as time_cases
from tests.test_jax.helpers import rom_tp_cases as tp

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)


# ----------------------------------------------------------------------
# 2. The TP
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# 1. The protocol, and the default unchanged
# ----------------------------------------------------------------------


def test_gram_of_a_preconditioned_metric_applies_p_to_the_columns():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(12, 12))
    u = scimba.xp.asarray(rng.normal(size=(12, 5)))
    metric = PreconditionedMetric.from_matrix(p)
    np.testing.assert_allclose(metric.dual_gram(u), (p @ u).T @ (p @ u), rtol=1e-13)
    left, right = metric.dual_pair(u)
    np.testing.assert_allclose(right.T @ left, metric.dual_gram(u), rtol=1e-13)
    np.testing.assert_allclose(metric.solve(u), p @ (p @ u), rtol=1e-13)


def test_default_inner_product_expressions_are_the_old_ones_bitwise():
    """``dual_*`` of an ``InnerProduct`` are the expressions that were inlined."""
    rng = np.random.default_rng(1)
    d = scimba.xp.asarray(rng.uniform(0.5, 2.0, 30))
    x = InnerProduct.from_diagonal(d)
    u = scimba.xp.asarray(rng.normal(size=(30, 7)))
    assert np.array_equal(x.dual_gram(u), u.T @ x.solve(u))
    left, right = x.dual_pair(u)
    assert left is u and np.array_equal(right, x.solve(u))
    assert x.dual_left(u) is u and np.array_equal(x.dual_right(u), x.solve(u))


def _old_gram(x, a_phi, r_vec):
    """``operator_eim._gram`` as it was before the metric protocol."""
    n_terms, n_dofs, n = a_phi.shape
    columns = scimba.xp.transpose(a_phi, (1, 0, 2)).reshape(n_dofs, n_terms * n)
    w_columns = x.solve(columns).reshape(n_dofs, n_terms, n)
    w_r = x.solve(r_vec.T)
    g = scimba.xp.einsum("nia,njb->ijab", w_columns, a_phi.transpose(1, 0, 2))
    h = scimba.xp.einsum("nia,nl->ila", w_columns, r_vec.T)
    c = r_vec @ w_r
    g = 0.5 * (g + scimba.xp.transpose(g, (1, 0, 3, 2)))
    return g, h, 0.5 * (c + c.T)


def test_operator_gram_of_an_inner_product_is_bitwise_the_old_one():
    rng = np.random.default_rng(2)
    x = InnerProduct.from_diagonal(scimba.xp.asarray(rng.uniform(0.5, 2.0, 20)))
    a_phi = scimba.xp.asarray(rng.normal(size=(3, 20, 4)))
    r_vec = scimba.xp.asarray(rng.normal(size=(2, 20)))
    for new, old in zip(_gram(x, a_phi, r_vec), _old_gram(x, a_phi, r_vec)):
        assert np.array_equal(new, old)


def test_operator_gram_with_p_matches_the_inner_product_it_factors():
    """``P^T P = X^{-1}`` (``P = chol(X)^{-1}``): the same Gram tensors."""
    rng = np.random.default_rng(3)
    diag = rng.uniform(0.5, 2.0, 20)
    x = InnerProduct.from_diagonal(scimba.xp.asarray(diag))
    metric = PreconditionedMetric.from_matrix(np.diag(diag**-0.5))
    a_phi = scimba.xp.asarray(rng.normal(size=(3, 20, 4)))
    r_vec = scimba.xp.asarray(rng.normal(size=(2, 20)))
    for with_x, with_p in zip(_gram(x, a_phi, r_vec), _gram(metric, a_phi, r_vec)):
        np.testing.assert_allclose(with_p, with_x, rtol=1e-12, atol=1e-13)


def test_refusals():
    energy = InnerProduct.from_diagonal(scimba.xp.ones(4))
    with pytest.raises(ValueError, match="not both"):
        resolve_residual_metric(energy, energy)
    assert resolve_residual_metric(None, None) is None
    assert resolve_residual_metric(None, energy) is energy
    with pytest.warns(DeprecationWarning, match="residual_metric"):
        assert resolve_residual_metric(energy, None) is energy


# ----------------------------------------------------------------------
# 3. A multigrid of the linear part as P (2D)
# ----------------------------------------------------------------------


class Diffusion2D:
    """The nonlinear 2D diffusion of the example, ``P`` = the Laplacian's multigrid."""

    def __init__(self, n=8, with_data=False):
        self.N = n
        from scimba_jax.linear_approximation.basis.analytic_bases import (
            lagrange_space,
        )
        from scimba_jax.linear_approximation.meshes.cartesian_mesh import (
            cartesian_mesh,
        )
        from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
        from scimba_jax.rom.problem import ParametricProblem
        from scimba_jax.utils.scimba_pytree import ScimbaPytree

        def q1_space(n):
            mesh = cartesian_mesh(n_cells=(n, n), quad_order=3)
            return lagrange_space(mesh, 1, by_logical=False)

        class Conductivity(ScimbaPytree):
            def __init__(self, mu):
                self.mu = scimba.xp.asarray(mu)

            def __call__(self, x, u):
                return (1.0 + self.mu[0] * u[0] * u[0]) * scimba.xp.eye(2)

        class Source(ScimbaPytree):
            def __init__(self, mu):
                self.mu = scimba.xp.asarray(mu)

            def __call__(self, x):
                d0, d1 = x[0] - 0.6, x[1] - 0.4
                return 10.0 * self.mu[1] * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.1)

        class Wall(ScimbaPytree):
            def __init__(self, mu):
                self.mu = scimba.xp.asarray(mu)

            def __call__(self, x):
                return scimba.xp.array([self.mu[2] * x[1]])

        def build(space, mu):
            model = AbstractPhysicalWeakModel(dim=2)
            model.add_weak_form(
                "main", NLEllipticWeakForm(dim=2, A=Conductivity(mu), f=Source(mu))
            )
            model.add_boundary_condition("west", Dirichlet(Wall(mu)))
            model.add_boundary_condition("east", Dirichlet(tp.zero))
            return EllipticFEscheme(model, space)

        def laplacian(space):
            model = AbstractPhysicalWeakModel(dim=2)
            model.add_weak_form(
                "main",
                NLEllipticWeakForm(dim=2, A=_unit_diffusion, f=tp.zero),
            )
            model.add_boundary_condition("west", Dirichlet(tp.zero))
            model.add_boundary_condition("east", Dirichlet(tp.zero))
            return EllipticFEscheme(model, space)

        self.space = q1_space(self.N)
        self.problem = ParametricProblem(
            build,
            shared=self.space,
            solver=NewtonSolver(max_iter=30, tol=1e-11),
            matrix_free=False,
        )
        hierarchy = build_hierarchy_structured(
            lambda n: laplacian(
                self.space if n == (self.N, self.N) else q1_space(n[0])
            ),
            (self.N, self.N),
            3,
        )
        self.multigrid = MG(hierarchy)
        self.energy = InnerProduct.energy(laplacian(self.space))
        if not with_data:
            return
        rng = np.random.default_rng(0)
        low, high = [0.5, 0.5, 0.0], [5.0, 2.0, 1.0]
        self.train = scimba.xp.asarray(rng.uniform(low, high, (32, 3)))
        self.test = scimba.xp.asarray(rng.uniform(low, high, (20, 3)))
        self.snapshots = self.problem.snapshots(self.train)
        self.basis = POD(r=8, space=self.space).build(self.snapshots)
        self.fom, report = self.problem.solve_batch(self.test)
        assert bool(report.converged.all())
        self.l2 = self.basis.full_inner_product()

    def model(self, metric):
        return NonlinearROM.build(
            self.problem,
            self.basis,
            self.train,
            snapshots=self.snapshots,
            hyper_reduction=ResidualDEIM(m=24, oversampling=2.0),
            projection="lspg",
            residual_metric=metric,
            return_report=True,
        )

    def error(self, rom):
        a = rom.solve_batch(self.test)
        u = rom.field(a, self.test).dofs()
        return np.asarray(self.l2.norm((u - self.fom).T) / self.l2.norm(self.fom.T))


def _unit_diffusion(x, u):
    return scimba.xp.eye(2)


@pytest.fixture(scope="module")
def diffusion():
    """The hierarchy and the energy product only (no snapshots)."""
    return Diffusion2D()


def test_multigrid_cycle_approximates_the_inverse(diffusion):
    r = scimba.xp.asarray(np.random.default_rng(0).normal(size=diffusion.energy.n))
    exact = diffusion.energy.solve(r)
    gaps = [
        float(
            np.linalg.norm(MultigridInverse(diffusion.multigrid, k)(r) - exact)
            / np.linalg.norm(exact)
        )
        for k in (1, 2)
    ]
    print(f"V-cycle against the exact inverse, 1 and 2 cycles: {gaps}")
    assert gaps[0] < 0.1 and gaps[1] < gaps[0] / 10


# ----------------------------------------------------------------------
# 4. ReducedTimeScheme
# ----------------------------------------------------------------------

LOW_T, HIGH_T = [0.5, 0.02], [1.5, 0.08]
DT, STEPS = 0.002, 20


@pytest.fixture(scope="module")
def burgers():
    problem = time_cases.burgers(16)
    train_mus = time_cases.uniform(0, LOW_T, HIGH_T, 4)
    test_mus = time_cases.uniform(1, LOW_T, HIGH_T, 2)
    snaps = TimeSnapshots.compute(
        problem, train_mus, 0.0, DT, STEPS, flow=ImplicitEulerFlow
    )
    space = snaps.spaces[0]
    basis = TimePOD(r=6, space=space).build(snaps)
    return problem, snaps, basis, test_mus


@pytest.fixture(scope="module")
def default_rom(burgers):
    """The time LSPG model in the default metric, built once for the file."""
    return _time_rom(burgers, None)


def _time_rom(burgers, metric):
    from scimba_jax.rom.dynamics import ReducedModel

    problem, snaps, basis, _ = burgers
    return ReducedModel.build(
        problem,
        basis,
        snaps,
        time_stride=2,
        projection="lspg",
        hyper_reduction=ResidualDEIM(oversampling=2.0),
        residual_metric=metric,
    )


def _trajectories(rom, mus, n_iter=2):
    return np.asarray(
        ReducedTimeScheme(rom, DT, "lspg", n_iter).trajectories(mus, 0.0, STEPS)
    )


def test_time_scheme_in_the_default_metric_is_the_explicit_one(burgers, default_rom):
    """``residual_metric = X^{-1}`` given explicitly: the offline maps reproduce
    the ``X^{-1}`` identities of the default code path."""
    _, _, basis, mus = burgers
    default = default_rom
    explicit = _time_rom(burgers, l2_product(basis.spaces))
    assert default.field.hyper_reduction.time_maps is None
    assert explicit.field.hyper_reduction.time_maps is not None
    z_default = _trajectories(default, mus)
    z_explicit = _trajectories(explicit, mus)
    gap = np.abs(z_default - z_explicit).max() / np.abs(z_default).max()
    print(f"time LSPG: default vs explicit X^-1 metric: relative gap {gap:.1e}")
    assert gap < 1e-9


def test_time_scheme_with_a_preconditioner_factoring_the_mass(burgers, default_rom):
    """``P = chol(X)^{-1}``: ``P^T P = X^{-1}``, the trajectories of the default."""
    _, _, basis, mus = burgers
    x = np.asarray(basis.full_inner_product().dense())
    p = np.linalg.inv(np.linalg.cholesky(x))  # X = L L^T, P = L^{-1}: P^T P = X^{-1}
    metric = PreconditionedMetric.from_matrix(p)
    default = default_rom
    with_p = _time_rom(burgers, metric)
    gap = np.abs(_trajectories(default, mus) - _trajectories(with_p, mus)).max()
    print(f"time LSPG: P with P^T P = X^-1 vs default: gap {gap:.1e}")
    assert gap < 1e-8


def test_time_scheme_in_another_metric_differs_and_is_accurate(burgers, default_rom):
    _, _, basis, mus = burgers
    default = default_rom
    identity = _time_rom(burgers, InnerProduct.identity(basis.n))
    z_default = _trajectories(default, mus)
    z_identity = _trajectories(identity, mus)
    gap = np.abs(z_default - z_identity).max() / np.abs(z_default).max()
    print(f"time LSPG: identity vs X^-1 metric: relative gap {gap:.1e}")
    assert 1e-12 < gap < 0.5
    assert np.isfinite(z_identity).all()


# ----------------------------------------------------------------------
# 5. test="petrov"
# ----------------------------------------------------------------------


def test_petrov_test_is_the_lspg_normal_equations(burgers, default_rom):
    rom = default_rom
    mus = burgers[3]
    z = (
        scimba.xp.asarray(np.random.default_rng(0).normal(size=int(rom.n_reduced)))
        * 0.1
    )
    t = scimba.xp.asarray([0.01])
    lspg = rom.reduced_residual(test="lspg")
    petrov = rom.reduced_residual(test="petrov")
    a = lspg(rom, t, z, mus[0])
    b = petrov(rom, t, z, mus[0])
    assert np.array_equal(a, b)
    galerkin = rom.reduced_residual(test="galerkin")
    assert not np.allclose(np.asarray(galerkin(rom, t, z, mus[0])), np.asarray(a))
    # the refusal of an ECSW model is in the benchmark (an ECSW build costs 3 s)
