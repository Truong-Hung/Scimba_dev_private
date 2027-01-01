"""Time ROMs of phase T2: ``hamiltonian`` (canonical) and ``noncanonical``.

Modules: ``rom/symplectic.py`` (``SymplecticPOD``), ``rom/time_structures.py``,
``rom/dynamics.py`` (``structure="hamiltonian" | "noncanonical"``).

Wave in ``(q, p)``, 1D, one FE space of two components:
``q_t = p``, ``p_t = c^2 q_xx - q^3``, ``H = int p^2/2 + c^2 q_x^2/2 + q^4/4``.

1. The bases are symplectic (``Phi^T J Phi = J_r``), by the cotangent lift and by
   the complex SVD; a plain POD basis is refused by the Hamiltonian ROM.
2. The reduced Hamiltonian is the potential of the ECSW residual: it equals the
   FOM Hamiltonian on the decoded states, and the structured field is the
   Galerkin field.
3. Energy drift: bounded with the symplectic basis and a symplectic flow, growing
   with a non-symplectic basis.
4. Non-canonical with the canonical vector potential is the Hamiltonian ROM.
5. Acceptance: ``vmap`` = loop, no recompilation, online cost at two FOM sizes,
   the error falls with ``r`` on unseen ``mu``.

Measured numbers are printed (``pytest -s``).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow
from scimba_jax.ode_approx.symplec_discrete_ode_nets import (
    DegenerateVariationalIntegratorFlow,
    SymplecticEulerFlowNonSep,
    VerletFlowNonSep,
    VerletFlowSep,
)
from scimba_jax.ode_approx.vector_fields import (
    HamiltonianVectorFieldSpace,
    NonCanonicalHamiltonianVectorFieldSpace,
)
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature
from scimba_jax.rom.symplectic import SymplecticPOD, symplectic_defect
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeSnapshots
from scimba_jax.rom.time_structures import CanonicalVectorPotential
from tests.test_jax.helpers import rom_structure_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

LOW, HIGH = [0.8, 0.5], [1.2, 1.0]
DT, FOM_STEPS = 0.01, 200


def fom_hamiltonian(u, mu, n_cells):
    """The FOM Hamiltonian of a ``(q, p)`` DOF vector (P1, uniform mesh)."""
    n = n_cells + 1
    h = 1.0 / n_cells
    u = np.asarray(u).reshape(-1, 2)
    q, p = u[:, 0], u[:, 1]
    mass, stiff = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n_cells):
        mass[i : i + 2, i : i + 2] += h / 6 * np.array([[2.0, 1.0], [1.0, 2.0]])
        stiff[i : i + 2, i : i + 2] += np.array([[1.0, -1.0], [-1.0, 1.0]]) / h
    a, b = q[:-1], q[1:]
    quartic = np.sum(h / 5 * (a**4 + a**3 * b + a**2 * b**2 + a * b**3 + b**4))
    return 0.5 * p @ mass @ p + 0.5 * mu[0] ** 2 * q @ stiff @ q + 0.25 * quartic


class Wave:
    """The wave problem, its training and test FOM trajectories."""

    def __init__(self, n_cells=32, steps=FOM_STEPS):
        self.n_cells = n_cells
        self.problem = cases.wave(n_cells, cubic=True)
        self.train_mus = cases.uniform(0, LOW, HIGH, 4)
        self.test_mus = cases.uniform(1, LOW, HIGH, 2)
        kw = {"flow": Rk4Flow}
        self.train = TimeSnapshots.compute(
            self.problem, self.train_mus, 0.0, DT, steps, **kw
        )
        self.test = TimeSnapshots.compute(
            self.problem, self.test_mus, 0.0, DT, steps, **kw
        )
        self.space = self.train.spaces[0]

    def basis(self, r, method="cotangent_lift"):
        return SymplecticPOD(r=r, method=method, space=self.space).build(self.train)

    def model(self, r, structure="hamiltonian", method="cotangent_lift", **kw):
        kw.setdefault("hyper_reduction", EmpiricalQuadrature(n_entities=24, tol=1e-8))
        return ReducedModel.build(
            self.problem,
            self.basis(r, method),
            self.train,
            structure=structure,
            time_stride=4,
            **kw,
        )

    def hamiltonians(self, rom, z, mus):
        u = np.asarray(rom.decode_states(z, mus))
        return np.array(
            [
                [
                    fom_hamiltonian(u[b, k], mus[b], self.n_cells)
                    for k in range(u.shape[1])
                ]
                for b in range(u.shape[0])
            ]
        )

    def error(self, rom, flow, mus=None, fom=None):
        mus = self.test_mus if mus is None else mus
        fom = self.test if fom is None else fom
        z = rom.trajectories(flow, mus, 0.0, DT, FOM_STEPS)
        u = np.asarray(rom.decode_states(z, mus))
        ref = np.asarray(fom.full())
        return float(
            np.max(
                np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
            )
        )


@pytest.fixture(scope="module")
def wave():
    return Wave()


@pytest.fixture(scope="module")
def ham(wave):
    return wave.model(4)


# ----------------------------------------------------------------------
# 1. The bases
# ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["cotangent_lift", "complex_svd"])
def test_symplectic_pod_gives_an_orthosymplectic_basis(wave, method):
    basis = wave.basis(4, method)
    defect = symplectic_defect(basis)
    gram = np.asarray(
        basis.full_modes().T @ basis.full_inner_product().apply(basis.full_modes())
    )
    print(
        f"{method}: Phi^T J Phi - J_r {defect:.2e}, "
        f"Gram - I {np.abs(gram - np.eye(8)).max():.2e}"
    )
    assert basis.n_reduced == 8
    assert defect < 1e-12
    assert np.abs(gram - np.eye(8)).max() < 1e-12


def test_a_plain_pod_basis_is_not_symplectic_and_is_refused(wave):
    mono = TimePOD(r=8, space=wave.space, structure="monolithic").build(wave.train)
    defect = symplectic_defect(mono)
    print(f"monolithic POD: Phi^T J Phi - J_r {defect:.2e}")
    assert defect > 0.1
    with pytest.raises(ValueError, match="symplectic"):
        ReducedModel.build(
            wave.problem, mono, wave.train, structure="hamiltonian", time_stride=4
        )


# ----------------------------------------------------------------------
# 2. The reduced Hamiltonian
# ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["cotangent_lift", "complex_svd"])
def test_reduced_hamiltonian_is_the_fom_hamiltonian(wave, method):
    """``H_r(z) = H(Phi z)`` on a trajectory (to the ECSW fit); field = Galerkin."""
    rom = wave.model(4, method=method)
    z = rom.trajectories(rom.flow(Rk4Flow, DT), wave.test_mus, 0.0, DT, 100, keep=10)
    reference = wave.hamiltonians(rom, z, wave.test_mus)
    gap = 0.0
    for b in range(2):
        for k in range(z.shape[1]):
            value = float(
                rom.energy(scimba.xp.asarray([0.0]), z[b, k], wave.test_mus[b])[0]
            )
            gap = max(gap, abs(value - reference[b, k]) / reference[b, k])
    print(f"{method}: |H_r - H_fom| / H = {gap:.2e}")
    assert gap < 1e-6
    space = rom.vector_field_space()
    assert isinstance(space, HamiltonianVectorFieldSpace)
    field = space.create_variables()[0]
    t = scimba.xp.asarray([0.02])
    mu = scimba.xp.asarray(wave.test_mus[0])
    state = scimba.xp.asarray(np.random.default_rng(0).standard_normal(8))
    structured = np.asarray(field(space, t, state, mu))
    galerkin = np.asarray(rom.field(t, state, mu))
    assert np.abs(structured - galerkin).max() < 1e-12 * np.abs(galerkin).max()


def test_fom_energy_is_the_fom_hamiltonian(wave):
    """``problem.energy(mu, t, u, "hamiltonian")`` = the hand-written FOM ``H``,
    vmapped over the states of the test trajectories."""
    u = scimba.xp.asarray(np.asarray(wave.test.full()))

    @scimba.jit
    def energies(problem, u, mus):
        def one(traj, mu):
            return scimba.vmap(lambda x: problem.energy(mu, 0.0, x, "hamiltonian")[0])(
                traj
            )

        return scimba.vmap(one)(u, mus)

    got = np.asarray(energies(wave.problem, u, wave.test_mus))
    ref = np.array(
        [
            [
                fom_hamiltonian(u[b, k], wave.test_mus[b], wave.n_cells)
                for k in range(u.shape[1])
            ]
            for b in range(u.shape[0])
        ]
    )
    gap = float(np.abs(got - ref).max() / np.abs(ref).max())
    print(f"FOM energy vs hand-written H: {gap:.2e}")
    assert gap < 1e-12


def test_separable_and_nonseparable_flows_agree(wave, ham):
    """``[K, U]`` read off the energy: Verlet separable = Verlet non-separable."""
    sep = ham.trajectories(ham.flow(VerletFlowSep, DT), wave.test_mus, 0.0, DT, 200)
    non = ham.trajectories(
        ham.flow(VerletFlowNonSep, DT, newton_iter=5), wave.test_mus, 0.0, DT, 200
    )
    gap = float(np.abs(np.asarray(sep - non)).max())
    print(f"VerletFlowSep vs VerletFlowNonSep: {gap:.2e}")
    assert gap < 1e-9


# ----------------------------------------------------------------------
# 3. Energy drift
# ----------------------------------------------------------------------


def _drift(wave, rom, flow, n_steps=1000, keep=10):
    z = rom.trajectories(flow, wave.test_mus, 0.0, DT, n_steps, keep=keep)
    h = wave.hamiltonians(rom, z, wave.test_mus)
    d = np.abs(h - h[:, :1]) / h[:, :1]
    q = d.shape[1] // 4
    return d[:, :q].max(), d[:, -q:].max()


def test_energy_drift_is_bounded_with_a_symplectic_basis_and_flow(wave, ham):
    """T = 10: the symplectic flow oscillates, the others drift."""
    mono = TimePOD(r=8, space=wave.space, structure="monolithic").build(wave.train)
    pod = ReducedModel.build(
        wave.problem,
        mono,
        wave.train,
        time_stride=4,
        hyper_reduction=EmpiricalQuadrature(n_entities=24, tol=1e-8),
    )
    rows = {
        "symplectic basis, Verlet": _drift(wave, ham, ham.flow(VerletFlowSep, DT)),
        "symplectic basis, RK4": _drift(wave, ham, ham.flow(Rk4Flow, DT)),
        "plain POD basis, RK4": _drift(wave, pod, pod.flow(Rk4Flow, DT)),
    }
    for name, (early, late) in rows.items():
        print(f"{name:26s} drift first quarter {early:.2e}  last quarter {late:.2e}")
    early, late = rows["symplectic basis, Verlet"]
    assert late < 1.3 * early and late < 5e-3  # bounded: it does not grow
    early_r, late_r = rows["symplectic basis, RK4"]
    assert late_r > 3.0 * early_r  # the non-symplectic flow drifts
    early_p, late_p = rows["plain POD basis, RK4"]
    assert late_p > 2.0 * early_p
    assert late_p > 100.0 * late_r  # the non-symplectic basis drifts far more


def test_symplectic_euler_nonseparable_flow_runs(wave, ham):
    """The first-order symplectic flow of ``ode_approx`` on the reduced Hamiltonian."""
    flow = ham.flow(SymplecticEulerFlowNonSep, DT, newton_iter=5)
    early, late = _drift(wave, ham, flow, n_steps=400)
    print(f"SymplecticEulerFlowNonSep drift {early:.2e} {late:.2e}")
    assert late < 1.3 * early and late < 5e-2


# ----------------------------------------------------------------------
# 4. Non-canonical
# ----------------------------------------------------------------------


def test_noncanonical_with_the_canonical_potential_is_the_hamiltonian_rom(wave, ham):
    nc = wave.model(4, structure="noncanonical", theta=CanonicalVectorPotential(0.3))
    space = nc.vector_field_space()
    assert isinstance(space, NonCanonicalHamiltonianVectorFieldSpace)
    t = scimba.xp.asarray([0.02])
    mu = scimba.xp.asarray(wave.test_mus[0])
    state = scimba.xp.asarray(np.random.default_rng(1).standard_normal(8))
    f_nc = np.asarray(space.create_variables()[0](space, t, state, mu))
    hs = ham.vector_field_space()
    f_h = np.asarray(hs.create_variables()[0](hs, t, state, mu))
    gap_field = np.abs(f_nc - f_h).max() / np.abs(f_h).max()
    z_h = ham.trajectories(
        ham.flow(Rk4Flow, DT, structured=True), wave.test_mus, 0.0, DT, 200
    )
    z_n = nc.trajectories(
        nc.flow(Rk4Flow, DT, structured=True), wave.test_mus, 0.0, DT, 200
    )
    gap_traj = float(np.abs(np.asarray(z_h - z_n)).max())
    print(
        f"non-canonical (canonical A) vs Hamiltonian: field {gap_field:.2e}, "
        f"RK4 {gap_traj:.2e}"
    )
    assert gap_field < 1e-12 and gap_traj < 1e-10
    # the discrete variational integrator, on the same reduced Hamiltonian
    flow = nc.flow(DegenerateVariationalIntegratorFlow, DT, newton_iter=20)
    z_d = nc.trajectories(flow, wave.test_mus, 0.0, DT, 200)
    gap_dvi = float(np.abs(np.asarray(z_d - z_h)).max() / np.abs(np.asarray(z_h)).max())
    early, late = _drift_of(wave, nc, z_d)
    print(f"DVI vs RK4 {gap_dvi:.2e}; DVI drift {early:.2e} {late:.2e}")
    assert np.isfinite(np.asarray(z_d)).all() and gap_dvi < 0.1
    assert late < 3.0 * early + 1e-3
    with pytest.raises(ValueError, match="noncanonical"):
        ham.flow(DegenerateVariationalIntegratorFlow, DT)


def _drift_of(wave, rom, z):
    h = wave.hamiltonians(rom, z[:, ::5], wave.test_mus)
    d = np.abs(h - h[:, :1]) / h[:, :1]
    q = d.shape[1] // 4
    return d[:, :q].max(), d[:, -q:].max()


# ----------------------------------------------------------------------
# 5. Acceptance
# ----------------------------------------------------------------------


def test_error_falls_with_r_on_unseen_mu(wave):
    """The same flow on the FOM and the ROM: the error is the reduction's."""
    errors = []
    for r in (2, 4, 6):
        rom = wave.model(r)
        errors.append(wave.error(rom, rom.flow(Rk4Flow, DT, structured=True)))
    complex_error = wave.error(
        wave.model(4, method="complex_svd"),
        wave.model(4, method="complex_svd").flow(Rk4Flow, DT, structured=True),
    )
    print(
        "wave r=2,4,6:",
        " ".join(f"{e:.2e}" for e in errors),
        f"| complex SVD r=4: {complex_error:.2e}",
    )
    assert errors[0] > errors[1] > errors[2]
    assert complex_error < 3.0 * errors[1]


def test_vmap_equals_the_loop(wave, ham):
    for flow in (ham.flow(VerletFlowSep, DT), ham.flow(Rk4Flow, DT, structured=True)):
        batch = np.asarray(ham.trajectories(flow, wave.test_mus, 0.0, DT, 50))
        loop = np.stack(
            [
                np.asarray(
                    ham.trajectories(flow, wave.test_mus[j : j + 1], 0.0, DT, 50)
                )[0]
                for j in range(2)
            ]
        )
        gap = np.abs(batch - loop).max()
        print(f"{type(flow).__name__} vmap vs loop: {gap:.2e}")
        assert gap < 1e-12


def test_no_recompilation_for_new_values(wave):
    rom = wave.model(4)
    verlet = rom.flow(VerletFlowSep, DT)
    structured = rom.flow(Rk4Flow, DT, structured=True)
    for flow in (verlet, structured):
        rom.trajectories(flow, wave.test_mus, 0.0, DT, 10)  # warm up
    new_mus = cases.uniform(7, LOW, HIGH, 2)
    verlet_half = rom.flow(VerletFlowSep, 0.5 * DT)
    structured_half = rom.flow(Rk4Flow, 0.5 * DT, structured=True)
    rom.field.hyper_reduction.weights = tuple(
        scimba.xp.asarray(w) * 1.01 for w in rom.field.hyper_reduction.weights
    )
    verlet_w = rom.flow(VerletFlowSep, DT)

    def again():
        for flow, half in ((verlet, verlet_half), (structured, structured_half)):
            rom.trajectories(flow, new_mus, 0.0, DT, 10)
            rom.trajectories(half, wave.test_mus, 0.0, 0.5 * DT, 10)
            rom.trajectories(flow, wave.test_mus, 0.1, DT, 10)
        rom.trajectories(verlet_w, wave.test_mus, 0.0, DT, 10)  # the new weights

    count = scimba.count_compilations(again)
    print(f"hamiltonian compilations for new mu/dt/t0/weights: {count}")
    assert count == 0
    # new snapshot values and, the sampled entities being static, the same selection
    shifted = TimeSnapshots(
        wave.train.states * (1.0 + 1e-12),
        wave.train.lifting,
        wave.train.times,
        wave.train.mus,
        wave.train.spaces,
    )
    other = ReducedModel.build(
        wave.problem,
        wave.basis(4),
        shifted,
        structure="hamiltonian",
        time_stride=4,
        hyper_reduction=EmpiricalQuadrature(n_entities=24, tol=1e-8),
    )
    other_flow = other.flow(VerletFlowSep, DT)
    n_other = scimba.count_compilations(
        lambda: other.trajectories(other_flow, wave.test_mus, 0.0, DT, 10)
    )
    # the selection is static: the claim holds when the NNLS picks the same
    # entities (CPU); the CI V100 picked others from the 1e-12 shift
    same = [
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(
            rom.field.hyper_reduction.entities, other.field.hyper_reduction.entities
        )
    ]
    if all(same) and len(same) == len(other.field.hyper_reduction.entities):
        assert n_other == 0
