"""NO wrapping test of phase T2: every new model as a ``ReducedPhysicNO``.

Common acceptance criterion 5 of the plan, for the gradient flow (structured
vector field space, RK4), the semilinear model (``ImexEulerFlow``), the
Hamiltonian model (``VerletFlowSep``, a two-component ``(q, p)`` field) and
``ReducedTimeScheme`` (Galerkin and LSPG): the model wrapped, a forward pass
of both batched projectors on a batch of two problems, untrained.

1. ``"outside"`` and ``"inside"`` give the same field for the same weights
   (``PhysicNOProjector`` at points, ``DiscreteBatchedProjector`` on the DOFs).
2. ``use_propagator=False`` evaluates no flow (no ``scan`` in the program).
3. The wrapped model is the ROM: the operator's output is the decoded last state
   of the model's own trajectories.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
    DiscreteBatchedProjector,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.physic_no_projectors import (
    PhysicNOProjector,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    ImexEulerFlow,
    ImplicitEulerFlow,
    Rk4Flow,
)
from scimba_jax.ode_approx.symplec_discrete_ode_nets import (
    DegenerateVariationalIntegratorFlow,
    VerletFlowSep,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature, ResidualDEIM
from scimba_jax.rom.physic_no import ReducedPhysicNO
from scimba_jax.rom.symplectic import SymplecticPOD
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_structure_cases as cases
from tests.test_jax.helpers import rom_time_cases as base

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)


class PDE(AbstractPhysicalModel):
    """A problem of the batch: its parameter and a few data points."""

    def __init__(self, domain, mu, data, size):
        super().__init__(main_domain=domain)
        self.mu = scimba.xp.asarray(mu, dtype=float)
        self.data_residuals["data"] = CollocDataResidual(
            size=size, model_type="x", data=data, batchable_args=False
        )


def mu_of(pde):
    return pde.mu


class Setup:
    """A model, a flow class and options, two test problems, the domain."""

    def __init__(self, rom, flow_cls, dt, steps, options, mus, dim, size, fom):
        self.rom, self.flow_cls, self.dt, self.steps = rom, flow_cls, dt, steps
        self.options, self.mus, self.fom = options, mus, fom
        rng = np.random.default_rng(0)
        if dim == 2:
            self.domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
        else:
            self.domain = Segment1D((0.0, 1.0), is_main_domain=True)
        self.x_data = scimba.xp.asarray(rng.uniform(0.1, 0.9, (7, dim)))
        self.x_test = scimba.xp.asarray(rng.uniform(0.1, 0.9, (9, dim)))
        self.size = size
        self.pdes = [
            PDE(self.domain, mu, (self.x_data, scimba.xp.zeros((7, size))), size)
            for mu in np.asarray(mus)
        ]

    def no(self, coders="outside", use_propagator=True):
        return ReducedPhysicNO(
            self.rom,
            self.flow_cls,
            self.dt,
            self.steps,
            mu_of,
            rom_coders=coders,
            use_propagator=use_propagator,
            flow_options=self.options,
        )


def _allen_cahn():
    problem = cases.allen_cahn(8)
    mus = cases.uniform(0, [0.1, 0.6], [0.3, 1.2], 6)
    dt, steps = 0.005, 10
    snaps = TimeSnapshots.compute(problem, mus, 0.0, dt, 30, flow=Rk4Flow)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(
        problem, basis, snaps, structure="gradient_flow", time_stride=2
    )
    test = cases.uniform(1, [0.1, 0.6], [0.3, 1.2], 2)
    fom = TimeSnapshots.compute(problem, test, 0.0, dt, steps, flow=Rk4Flow)
    return Setup(rom, Rk4Flow, dt, steps, {"structured": True}, test, 2, 1, fom)


def _semilinear():
    problem = cases.reaction_diffusion(8)
    mus = cases.uniform(0, [0.02, 0.5], [0.08, 2.0], 6)
    dt, steps = 0.005, 10
    snaps = TimeSnapshots.compute(problem, mus, 0.0, dt, 30, flow=Rk4Flow)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(
        problem, basis, snaps, structure="semilinear", time_stride=2
    )
    test = cases.uniform(1, [0.02, 0.5], [0.08, 2.0], 2)
    fom = cases.imex_snapshots(problem, test, 0.0, dt, steps)
    return Setup(rom, ImexEulerFlow, dt, steps, {}, test, 2, 1, fom)


def _hamiltonian():
    problem = cases.wave(32, cubic=True)
    mus = cases.uniform(0, [0.8, 0.5], [1.2, 1.0], 4)
    dt, steps = 0.01, 10
    snaps = TimeSnapshots.compute(problem, mus, 0.0, dt, 40, flow=Rk4Flow)
    basis = SymplecticPOD(r=3, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(
        problem,
        basis,
        snaps,
        structure="hamiltonian",
        time_stride=2,
        hyper_reduction=EmpiricalQuadrature(n_entities=20, tol=1e-8),
    )
    test = cases.uniform(1, [0.8, 0.5], [1.2, 1.0], 2)
    fom = TimeSnapshots.compute(problem, test, 0.0, dt, steps, flow=Rk4Flow)
    return Setup(rom, VerletFlowSep, dt, steps, {}, test, 1, 2, fom)


def _burgers(projection):
    problem = base.burgers(32)
    mus = base.uniform(0, [0.5, 0.02], [1.5, 0.08], 6)
    dt, steps = 0.002, 10
    snaps = TimeSnapshots.compute(problem, mus, 0.0, dt, 30, flow=ImplicitEulerFlow)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    hyper = ResidualDEIM(oversampling=2.0) if projection == "lspg" else "ecsw"
    rom = ReducedModel.build(
        problem,
        basis,
        snaps,
        time_stride=2,
        projection=projection,
        hyper_reduction=hyper,
    )
    test = base.uniform(1, [0.5, 0.02], [1.5, 0.08], 2)
    fom = TimeSnapshots.compute(problem, test, 0.0, dt, steps, flow=ImplicitEulerFlow)
    return Setup(
        rom, ReducedTimeScheme, dt, steps, {"projection": projection}, test, 1, 1, fom
    )


BUILDERS = {
    "gradient_flow": _allen_cahn,
    "semilinear": _semilinear,
    "hamiltonian": _hamiltonian,
    "scheme_galerkin": lambda: _burgers("galerkin"),
    "scheme_lspg": lambda: _burgers("lspg"),
}


@pytest.fixture(scope="module", params=list(BUILDERS), ids=list(BUILDERS))
def setup(request):
    return BUILDERS[request.param]()


def _continuous(no, setup):
    dim = setup.x_data.shape[1]
    space = PhysicNOApproximationSpace(
        dims={"x": dim}, list_models=[no], model_type="x"
    )
    sampler = TensorizedSampler([DomainSampler(setup.domain)], bc=True, model_type="x")
    projector = PhysicNOProjector(setup.pdes, space, sampler, only_data=True)
    return space, projector


def test_continuous_projector_forward_outside_equals_inside(setup):
    fields, losses = {}, {}
    for coders in ("outside", "inside"):
        space, projector = _continuous(setup.no(coders), setup)
        fields[coders] = np.stack(
            [np.asarray(projector.evaluate(p, setup.x_test)) for p in setup.pdes]
        )
        key, batched, _ = projector.sample_physical_models(scimba.random.key(0), 2)
        key, sample = projector.sample_physical_domain(key, batched, 4, 4, n_dl=7)
        losses[coders] = float(projector.evaluate_loss(space, batched, sample))
    gap = np.abs(fields["outside"] - fields["inside"]).max()
    print(f"{setup.flow_cls.__name__}: outside vs inside {gap:.2e}")
    assert fields["outside"].shape == (2, 9, setup.size)
    assert gap < 1e-12
    assert np.isfinite(list(losses.values())).all()
    assert abs(losses["outside"] - losses["inside"]) < 1e-12 * (
        1 + abs(losses["outside"])
    )
    assert np.abs(fields["outside"][0] - fields["outside"][1]).max() > 1e-6


def test_discrete_projector_forward_is_the_rom(setup):
    rom, mus = setup.rom, setup.mus
    inputs = scimba.vmap(rom.initial_dofs)(mus)
    targets = setup.fom.full()[:, -1]
    outputs = {}
    for coders in ("outside", "inside"):
        operator = setup.no(coders).discrete_operator()
        projector = DiscreteBatchedProjector(operator, (inputs, mus, targets))
        outputs[coders] = np.asarray(projector.evaluate())
        loss = float(
            projector.losses_function(operator, {"data": (inputs, mus, targets)})[
                "total"
            ]
        )
        assert np.isfinite(loss)
    gap = np.abs(outputs["outside"] - outputs["inside"]).max()
    assert outputs["outside"].shape == targets.shape and gap < 1e-12
    # the wrapped model is the ROM: the decoded last state of its own trajectories
    if setup.flow_cls is ReducedTimeScheme:
        z = ReducedTimeScheme(rom, setup.dt, **setup.options).trajectories(
            mus, 0.0, setup.steps
        )
    else:
        flow = rom.flow(setup.flow_cls, setup.dt, **setup.options)
        z = rom.trajectories(flow, mus, 0.0, setup.dt, setup.steps)
    decoded = np.asarray(rom.decode_states(z, mus))[:, -1]
    own = np.abs(outputs["outside"] - decoded).max()
    print(
        f"{setup.flow_cls.__name__}: wrapped vs own trajectories {own:.2e}, "
        f"outside vs inside {gap:.2e}"
    )
    assert own < 1e-12


def test_use_propagator_false_evaluates_no_flow(setup):
    x = setup.x_test[:1]
    rom, mu = setup.rom, setup.mus[0]
    for coders in ("outside", "inside"):
        on = setup.no(coders, use_propagator=True)
        off = setup.no(coders, use_propagator=False)
        jaxpr_on = str(jax.make_jaxpr(lambda p: on(p, x[0]))(setup.pdes[0]))
        jaxpr_off = str(jax.make_jaxpr(lambda p: off(p, x[0]))(setup.pdes[0]))
        assert "scan" in jaxpr_on
        assert "scan" not in jaxpr_off and "while" not in jaxpr_off
        u0 = rom.initial_dofs(mu)
        projected = rom.decode_dofs(rom.encode(u0, mu), mu)
        space = rom.basis.spaces[0]
        expected = type(space)._classical_local_evaluate_pure(
            space, projected.reshape(space.dofsl.shape), x[0]
        )
        assert (
            np.abs(np.asarray(off(setup.pdes[0], x[0])) - np.asarray(expected)).max()
            < 1e-12
        )


def test_the_window_integrator_is_refused():
    rom = _hamiltonian().rom
    nc = ReducedModel.build(
        cases.wave(32, cubic=True),
        rom.basis,
        TimeSnapshots.compute(
            cases.wave(32, cubic=True),
            cases.uniform(0, [0.8, 0.5], [1.2, 1.0], 2),
            0.0,
            0.01,
            10,
            flow=Rk4Flow,
        ),
        structure="noncanonical",
        hyper_reduction=EmpiricalQuadrature(n_entities=20, tol=1e-8),
    )
    no = ReducedPhysicNO(nc, DegenerateVariationalIntegratorFlow, 0.01, 5, mu_of)
    z0 = nc.initial(scimba.xp.asarray([1.0, 0.8]))
    with pytest.raises(NotImplementedError, match="window"):
        no._advance(z0, scimba.xp.asarray([1.0, 0.8]))
