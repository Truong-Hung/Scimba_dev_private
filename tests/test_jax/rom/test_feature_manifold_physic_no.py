"""NO wrapping test of phase M2: a network feature manifold as a PhysicNO.

Common acceptance criterion 5 of the plan, for POD + MLP (``modes = Phi``,
Galerkin + ECSW) and the full MLP autoencoder (``modes=None``, Galerkin + ECSW
and LSPG + residual DEIM through the sampled closure): the model wrapped, a
forward pass of both batched projectors on a batch of two problems, untrained
(networks whose weights are set to a known map).

1. ``"outside"`` and ``"inside"`` give the same field for the same weights
   (``PhysicNOProjector`` at points, ``DiscreteBatchedProjector`` on the DOFs).
2. ``use_propagator=False`` evaluates no solve (no ``while`` in the program),
   and the field is ``decode(encode(guess))``.
3. The wrapped model is the ROM: the output is the ROM's own solve, decoded.
4. The trainable gate: all false accepted, a true slot is phase T3.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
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
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature, ResidualDEIM
from scimba_jax.rom.manifold import FeatureManifold
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.physic_no import ReducedSolvePhysicNO
from tests.test_jax.helpers import rom_feature_cases as fc
from tests.test_jax.helpers import rom_manifold_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

N_CELLS, R = 60, 4


class PDE(AbstractPhysicalModel):
    """A problem of the batch: its parameter and a few data points."""

    def __init__(self, domain, mu, data):
        super().__init__(main_domain=domain)
        self.mu = scimba.xp.asarray(mu, dtype=float)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x", data=data, batchable_args=False
        )


def mu_of(pde):
    return pde.mu


def guess(mu):
    """A nonzero initial guess (full DOFs), so that the ROM encode matters."""
    return 0.2 * mu[0] * scimba.xp.ones(N_CELLS + 1)


def _pod_mlp(case):
    phi = fc.near_identity_decoder(R, scimba.xp.eye(R), 0.5)
    return FeatureManifold(phi, case.basis, r=R, encoder=None)


def _full_mlp(case):
    return FeatureManifold(
        fc.near_identity_decoder(R, case.basis.modes, 0.5),
        None,
        space=case.problem.shared,
        r=R,
        encoder=fc.exact_encoder(case.basis),
        free=case.free,
    )


BUILDERS = {
    "pod_mlp_ecsw": (_pod_mlp, lambda: EmpiricalQuadrature(n_entities=30), "galerkin"),
    "full_mlp_ecsw": (
        _full_mlp,
        lambda: EmpiricalQuadrature(n_entities=30),
        "galerkin",
    ),
    "full_mlp_none": (_full_mlp, lambda: "none", "galerkin"),
    "full_mlp_deim_lspg": (
        _full_mlp,
        lambda: ResidualDEIM(m=16, n_points=28),
        "lspg",
    ),
}


class Setup:
    """A feature-manifold ROM, two test problems, the domain."""

    def __init__(self, which):
        manifold_of, make, projection = BUILDERS[which]
        case = fc.FeatureCase(N_CELLS)
        self.rom = NonlinearROM.build(
            case.problem,
            None,
            case.train,
            manifold=manifold_of(case),
            snapshots=case.snapshots,
            hyper_reduction=make(),
            projection=projection,
            proxy_rank=8,
        )
        self.mus = cases.uniform(1, 2)
        self.fom = case.problem.solve_batch(self.mus)[0]
        rng = np.random.default_rng(0)
        self.domain = Segment1D((0.0, 1.0), is_main_domain=True)
        self.x_data = scimba.xp.asarray(rng.uniform(0.1, 0.9, (7, 1)))
        self.x_test = scimba.xp.asarray(rng.uniform(0.1, 0.9, (9, 1)))
        self.pdes = [
            PDE(self.domain, mu, (self.x_data, scimba.xp.zeros((7, 1))))
            for mu in np.asarray(self.mus)
        ]

    def no(self, coders="outside", use_propagator=True, **kw):
        return ReducedSolvePhysicNO(
            self.rom,
            mu_of,
            1,
            rom_coders=coders,
            use_propagator=use_propagator,
            guess_of=guess,
            **kw,
        )


@pytest.fixture(scope="module", params=list(BUILDERS), ids=list(BUILDERS))
def setup(request):
    return Setup(request.param)


def _continuous(no, setup):
    space = PhysicNOApproximationSpace(dims={"x": 1}, list_models=[no], model_type="x")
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
    print(f"outside vs inside {gap:.2e}; losses {losses}")
    assert fields["outside"].shape == (2, 9, 1)
    assert gap < 1e-12
    assert np.isfinite(list(losses.values())).all()
    assert abs(losses["outside"] - losses["inside"]) < 1e-12 * (
        1 + abs(losses["outside"])
    )
    assert np.abs(fields["outside"][0] - fields["outside"][1]).max() > 1e-4


def test_discrete_projector_forward_is_the_rom(setup):
    rom, mus = setup.rom, setup.mus
    inputs = scimba.vmap(guess)(mus)
    targets = setup.fom
    outputs, losses = {}, {}
    for coders in ("outside", "inside"):
        operator = setup.no(coders).discrete_operator()
        projector = DiscreteBatchedProjector(operator, (inputs, mus, targets))
        outputs[coders] = np.asarray(projector.evaluate())
        losses[coders] = float(
            projector.losses_function(operator, {"data": (inputs, mus, targets)})[
                "total"
            ]
        )
    gap = np.abs(outputs["outside"] - outputs["inside"]).max()
    assert outputs["outside"].shape == targets.shape and gap < 1e-12
    # the wrapped model is the ROM: its own solve, decoded
    own = np.stack(
        [np.asarray(rom.field(rom.solve_pure(mu)[0], mu).dofs()) for mu in mus]
    )
    own_gap = np.abs(outputs["outside"] - own).max()
    print(
        f"wrapped vs own solve {own_gap:.2e}, outside vs inside {gap:.2e}, "
        f"loss against the FOM {losses['outside']:.2e}"
    )
    assert own_gap < 1e-12
    assert np.isfinite(losses["outside"])  # untrained: no accuracy claim


def test_use_propagator_false_evaluates_no_solve(setup):
    x = scimba.xp.asarray([[0.4]])
    for coders in ("outside", "inside"):
        on = setup.no(coders, use_propagator=True)
        off = setup.no(coders, use_propagator=False)
        jaxpr_on = str(jax.make_jaxpr(lambda p: on(p, x[0]))(setup.pdes[0]))
        jaxpr_off = str(jax.make_jaxpr(lambda p: off(p, x[0]))(setup.pdes[0]))
        assert "while" in jaxpr_on
        assert "while" not in jaxpr_off and "scan" not in jaxpr_off
        # decode(encode(guess)): the projection of the guess, evaluated at x
        mu = setup.mus[0]
        projected = off.decode_dofs(off.encode(guess(mu), mu), mu)
        space = setup.rom.basis.spaces[0]
        expected = type(space)._classical_local_evaluate_pure(
            space, projected.reshape(space.dofsl.shape), x[0]
        )
        got = off(setup.pdes[0], x[0])
        assert np.abs(np.asarray(got) - np.asarray(expected)).max() < 1e-12


def test_the_wrapper_is_batched_over_problems_and_gated(setup):
    no = setup.no()
    alpha = scimba.vmap(lambda m: no.encoder(type("P", (), {"mu": m})()))(setup.mus)
    beta = scimba.vmap(no.propagator)(alpha)
    assert alpha.shape == (2, R + 1) == beta.shape
    assert no.alpha_shape() == (R + 1,) and no.beta_shape() == (R + 1,)
    assert np.abs(np.asarray(beta[0] - beta[1])).max() > 1e-4
    assert no.ndof() == 0
    assert dict(setup.no(trainable={"encoder": False}).trainable_gate) == {
        "encoder": False,
        "propagator": False,
        "decoder": False,
    }
    with pytest.raises(NotImplementedError, match="T3"):
        setup.no(trainable={"decoder": True})
    with pytest.raises(ValueError, match="rom_coders"):
        setup.no("sideways")
