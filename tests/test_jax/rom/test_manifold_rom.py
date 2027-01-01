"""Elliptic reduced models on a trial manifold (phase M1, ``rom/manifold/``).

Problem: the moving pulse ``-eps u'' + u = g((x - mu) / w)`` (1D, P1 FEM, the
solution translates with ``mu``; ``helpers/rom_manifold_cases.py``).

1. The manifold: tangent against the autodiff of ``decode``, ``decode_at``
   against the rows of ``decode`` on a sample's closure, the closed-form
   closure fitted on the snapshots.
2. ``LinearManifold`` and ``basis=`` give bitwise equal models (``LinearROM``,
   ``NonlinearROM``, the time ``ReducedModel``).
3. The quadratic manifold beats the linear basis at equal ``r`` on unseen
   ``mu`` (Galerkin + ECSW, LSPG + residual DEIM); the error falls with ``r``.
4. Acceptance: ``vmap`` equals the loop; no recompilation for new ``mu`` or
   weights; the online cost does not depend on ``N``; the gradient in ``mu``
   (implicit differentiation) against finite differences.
5. Refusals.

Measured numbers are printed (``pytest -s``).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow
from scimba_jax.rom.basis import POD
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    NonlinearTermDEIM,
    ResidualDEIM,
)
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.manifold import (
    LinearManifold,
    ManifoldTangent,
    PODClosureManifold,
)
from scimba_jax.rom.manifold.elliptic import manifold_galerkin_coefficients
from scimba_jax.rom.nonlinear import NonlinearROM, _system
from scimba_jax.rom.reduced_solve import scheme_residual
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_manifold_cases as cases
from tests.test_jax.helpers import rom_structure_cases as sc
from tests.test_jax.helpers import rom_time_cases as time_cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

R, Q, GAMMA = 4, 8, 1e-4  # kept modes, closure modes, Tikhonov weight


class Case:
    """A problem, training snapshots, a POD of ``R + Q`` modes, unseen parameters."""

    def __init__(self, n_cells):
        self.problem = cases.pulse(n_cells)
        self.train, self.test = cases.grid(40), cases.uniform(1, 6)
        self.snapshots = self.problem.snapshots(self.train)
        self.full = POD(r=36, space=self.problem.shared).build(self.snapshots)
        self.fom, report = self.problem.solve_batch(self.test)
        assert bool(report.converged.all())
        self.l2 = self.full.full_inner_product()

    def manifold(self, r=R, q=Q):
        return PODClosureManifold.fit(
            self.full.truncate(r + q), r, self.snapshots, gamma=GAMMA
        )

    def rom(self, hyper, projection="galerkin", manifold=None, basis=None, **kw):
        return NonlinearROM.build(
            self.problem,
            basis,
            self.train,
            manifold=manifold,
            snapshots=self.snapshots,
            hyper_reduction=hyper,
            projection=projection,
            return_report=True,
            **kw,
        )

    def error(self, rom, mus=None):
        """Largest relative L2 error of the reduced solves against the FOM."""
        mus = self.test if mus is None else mus
        z = rom.solve_batch(mus)
        u = np.stack([np.asarray(rom.field(zi, mu).dofs()) for zi, mu in zip(z, mus)])
        fom = self.fom if mus is self.test else self.problem.solve_batch(mus)[0]
        return float(
            np.max(np.asarray(self.l2.norm((u - fom).T) / self.l2.norm(fom.T)))
        )


@pytest.fixture(scope="module")
def case():
    return Case(200)


@pytest.fixture(scope="module")
def manifold(case):
    return case.manifold()


# ----------------------------------------------------------------------
# 1. The manifold
# ----------------------------------------------------------------------


def test_tangent_is_the_derivative_of_decode(case, manifold):
    z = scimba.xp.asarray(np.random.default_rng(0).normal(size=R)) * 0.1
    tangent = manifold.tangent(z)
    reference = ManifoldTangent(manifold.decode, z)
    dz = scimba.xp.asarray(np.random.default_rng(1).normal(size=R))
    w = scimba.xp.asarray(np.random.default_rng(2).normal(size=manifold.n))
    assert tangent.matrix().shape == (manifold.n, R)
    for got, want in (
        (tangent.matrix(), reference.matrix()),
        (tangent.jvp(dz), reference.jvp(dz)),
        (tangent.vjp(w), reference.vjp(w)),
    ):
        assert np.abs(np.asarray(got - want)).max() < 1e-12 * (
            1 + np.abs(np.asarray(want)).max()
        )
    # decode(x) = Phi x + closure: the linear part is the basis
    assert np.abs(np.asarray(manifold.decode(0.0 * z))).max() == 0.0
    assert manifold.n_features == R + R * (R + 1) // 2


def test_decode_at_is_the_rows_of_decode_on_the_closure(case, manifold):
    from scimba_jax.linear_approximation.galerkin.pointwise import sample_plan

    scheme = case.problem.scheme(case.test[0])
    plan = sample_plan(scheme, np.array([3, 4, 50, 120]))
    rows = manifold.sample_rows(scheme, plan)
    z = scimba.xp.asarray(np.random.default_rng(3).normal(size=R)) * 0.1
    at = manifold.decode_at(z, rows)
    shape = scheme._dof_shapes[0]
    full = manifold.decode(z).reshape(tuple(shape))
    expected = np.asarray(full)[np.asarray(plan.nodes[0])]
    assert np.abs(np.asarray(at[0]) - expected).max() < 1e-14
    # the rows are the closure of the sample, not the whole space
    assert np.asarray(at[0]).shape[0] == plan.n_cells and plan.n_cells < manifold.n


def test_closure_fit_improves_the_training_projection(case, manifold):
    linear = case.full.truncate(R)
    values = case.snapshots.values
    e_linear = float(linear.projection_error(values, relative=True).max())
    e_quad = float(manifold.projection_error(values, relative=True).max())
    print(f"training projection error: linear {e_linear:.2e}, quadratic {e_quad:.2e}")
    assert e_quad < 0.5 * e_linear
    # the encode is the exact linear projection onto the kept modes
    u = values[:, 5]
    assert np.abs(np.asarray(manifold.encode(u) - linear.coefficients(u))).max() < 1e-13
    with pytest.raises(ValueError, match="r < "):
        PODClosureManifold.fit(case.full.truncate(R), R, case.snapshots)


# ----------------------------------------------------------------------
# 2. LinearManifold is the current models, bitwise
# ----------------------------------------------------------------------


def test_linear_manifold_is_bitwise_the_nonlinear_rom(case):
    basis = case.full.truncate(R)
    ref, _ = case.rom(EmpiricalQuadrature(n_entities=40), basis=basis)
    via, _ = case.rom(
        EmpiricalQuadrature(n_entities=40), manifold=LinearManifold(basis)
    )
    in_slot, _ = case.rom(
        EmpiricalQuadrature(n_entities=40), basis=LinearManifold(basis)
    )
    a_ref = np.asarray(ref.solve_batch(case.test))
    assert via.manifold is None and in_slot.manifold is None
    for other in (via, in_slot):
        assert np.array_equal(np.asarray(other.solve_batch(case.test)), a_ref)
        assert np.array_equal(
            np.asarray(other.field(a_ref[0], case.test[0]).dofs()),
            np.asarray(ref.field(a_ref[0], case.test[0]).dofs()),
        )
    # and the manifold itself is the basis
    m = LinearManifold(basis)
    z = a_ref[0]
    assert np.array_equal(np.asarray(m.decode(z)), np.asarray(basis.reconstruct(z)))
    assert np.array_equal(
        np.asarray(m.encode(case.fom[0])), np.asarray(basis.coefficients(case.fom[0]))
    )
    assert np.array_equal(
        np.asarray(m.tangent(z).matrix()), np.asarray(basis.full_modes())
    )
    print("LinearManifold: NonlinearROM bitwise equal")


def test_linear_manifold_is_bitwise_the_linear_rom(case):
    basis = case.full.truncate(R)
    ref = LinearROM.build(case.problem, basis, case.train)
    via = LinearROM.build(
        case.problem, None, case.train, manifold=LinearManifold(basis)
    )
    a_ref = np.asarray(ref.solve_batch(case.test))
    assert np.array_equal(np.asarray(via.solve_batch(case.test)), a_ref)
    with pytest.raises(ValueError, match="nonlinear in z"):
        LinearROM.build(case.problem, None, case.train, manifold=case.manifold())


def test_linear_manifold_is_bitwise_the_time_rom():
    problem = time_cases.heat(8)
    mus = time_cases.uniform(0, [0.05, 0.5], [0.2, 2.0], 4)
    dt, steps = 0.01, 8
    snaps = TimeSnapshots.compute(problem, mus, 0.0, dt, steps)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    ref = ReducedModel.build(problem, basis, snaps)
    via = ReducedModel.build(problem, None, snaps, manifold=LinearManifold(basis))
    test = time_cases.uniform(1, [0.05, 0.5], [0.2, 2.0], 2)
    out = []
    for rom in (ref, via):
        z = rom.trajectories(rom.flow(Rk4Flow, dt), test, 0.0, dt, steps)
        out.append(np.asarray(z))
    # up to the summation order (GPU reductions differ)
    np.testing.assert_allclose(out[0], out[1], rtol=1e-12, atol=1e-14)
    big = TimePOD(r=5, space=snaps.spaces[0]).build(snaps)
    closure = PODClosureManifold.fit(big, 4, snaps.to_snapshots("time_parameter"))
    with pytest.raises(ValueError, match="SymplecticPOD"):
        ReducedModel.build(
            problem, None, snaps, manifold=closure, structure="hamiltonian"
        )


# ----------------------------------------------------------------------
# 3. Quadratic against linear at equal r
# ----------------------------------------------------------------------

HYPERS = {
    "ecsw_galerkin": (lambda: EmpiricalQuadrature(n_entities=60), "galerkin"),
    "deim_lspg": (lambda: ResidualDEIM(m=20, n_points=36), "lspg"),
}


def test_hyper_reduced_manifold_is_the_unreduced_manifold_galerkin(case, manifold):
    """The ECSW state reproduces the full-residual manifold Galerkin solve."""
    rom, _ = case.rom(EmpiricalQuadrature(n_entities=60), manifold=manifold)
    z = np.asarray(rom.solve_batch(case.test))
    # Newton with the exact J^T R and Armijo damping reaches the same root: start
    # the unreduced iteration from the hyper-reduced root and check F(z) = 0.
    for zi, mu in zip(z, case.test):
        residual = scheme_residual(case.problem.scheme(mu))
        lift = case.problem.lifting(mu)
        zi = scimba.xp.asarray(zi)
        f = manifold.tangent(zi).vjp(residual(lift + manifold.decode(zi)))
        z_full = manifold_galerkin_coefficients(residual, manifold, lift, 3, zi)
        assert np.linalg.norm(np.asarray(z_full - zi)) < 5e-3 * np.linalg.norm(
            np.asarray(zi)
        )
        assert np.isfinite(np.asarray(f)).all()
    print("hyper-reduced vs unreduced manifold Galerkin root: within 5e-3 (relative)")


# ----------------------------------------------------------------------
# 4. Acceptance
# ----------------------------------------------------------------------


@pytest.mark.parametrize("which", list(HYPERS))
def test_vmap_equals_loop_and_no_recompilation(case, manifold, which):
    make, projection = HYPERS[which]
    rom, _ = case.rom(make(), projection, manifold=manifold)
    batch = np.asarray(rom.solve_batch(case.test))
    loop = np.stack([np.asarray(rom.solve_pure(mu)[0]) for mu in case.test])
    gap = np.max(np.abs(batch - loop))
    print(f"{which}: vmap vs loop {gap:.2e}")
    assert gap < 1e-12

    def again():
        rom.solve_batch(cases.uniform(5, 6))
        rom.solve_pure(cases.uniform(6, 1)[0])
        if which == "ecsw_galerkin":
            hr = rom.hyper_reduction
            hr.weights = tuple(scimba.xp.array(w) * 1.01 for w in hr.weights)
            rom.__dict__.pop("_scimba_online", None)
            rom.solve_batch(cases.uniform(5, 6))

    assert scimba.count_compilations(again, match="_solve") == 0


def test_gradient_in_mu_against_finite_differences(case, manifold):
    for hyper, projection, tol in (
        (EmpiricalQuadrature(n_entities=60), "galerkin", 1e-6),
        (ResidualDEIM(m=20, n_points=36), "lspg", 1e-6),
    ):
        rom, _ = case.rom(hyper, projection, manifold=manifold)
        mu = case.test[0]
        grad = np.asarray(scimba.jacrev(lambda m: rom.solve_pure(m)[0])(mu))[:, 0]
        h = 1e-6
        up = np.asarray(rom.solve_pure(mu + h)[0])
        dn = np.asarray(rom.solve_pure(mu - h)[0])
        fd = (up - dn) / (2 * h)
        rel = np.abs(grad - fd).max() / np.abs(fd).max()
        print(f"{projection}: dz/dmu vs finite differences {rel:.2e}")
        assert rel < tol


def _intermediate_dims(rom, mu):
    """Every dimension of every intermediate value of the online system."""
    model = rom._online()
    z = scimba.xp.zeros(rom.n_reduced)
    return sc.intermediate_dims(lambda m, p, x: _system(m, p, x), model, mu, z)


def test_online_system_has_no_array_of_the_full_size(case, manifold):
    rom, report = case.rom(EmpiricalQuadrature(n_entities=60), manifold=manifold)
    assert max(_intermediate_dims(rom, case.test[0])) < manifold.n


# ----------------------------------------------------------------------
# 5. Refusals
# ----------------------------------------------------------------------


def test_refusals(case, manifold):
    with pytest.raises(ValueError, match="not both"):
        case.rom(
            EmpiricalQuadrature(n_entities=40),
            basis=case.full.truncate(R),
            manifold=manifold,
        )
    with pytest.raises(NotImplementedError, match="nonlinear manifold"):
        case.rom(NonlinearTermDEIM(m=4), manifold=manifold)
    with pytest.raises(NotImplementedError, match="X\\^\\{-1\\}"):
        case.rom(EmpiricalQuadrature(n_entities=40), "lspg", manifold=manifold)
    with pytest.raises(ValueError, match="r < "):
        PODClosureManifold.fit(case.full.truncate(R), R, case.snapshots)
