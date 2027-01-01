"""Collocated LSPG (``CollocatedResidual``) and the sampled decoder (phase HR1).

Oracles, no training:

1. every free row, identity weights: the iterates of the full-decode LSPG in
   the identity metric (closure manifold, nonlinear pulse);
2. a linear problem: the dense ``lstsq`` of the sampled rows of ``K Phi``;
3. refusals (Galerkin, a residual metric, a linear model, too few rows);
4. ``SampledManifold`` whose ``phi_s`` is the closure restriction of a fixed
   full decoder: its solve is bitwise the collocated solve of the full decoder
   on the same sample; its report says the decode is approximate; refusals;
5. no array of the full size in the online system, at two FOM sizes.

Measured numbers are printed (``pytest -s``).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import (
    CollocatedResidual,
    CollocationSample,
    EmpiricalQuadrature,
    GappyPOD,
    GivenPoints,
    SOPTPoints,
)
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.manifold import (
    FeatureManifold,
    PODClosureManifold,
    SampledManifold,
    teacher_targets,
)
from scimba_jax.rom.manifold.networks import ClosureDecoder
from scimba_jax.rom.nonlinear import NonlinearROM, _system
from tests.test_jax.helpers import rom_feature_cases as fc
from tests.test_jax.helpers import rom_manifold_cases as cases
from tests.test_jax.helpers import rom_structure_cases as sc

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

R = 4


class Case:
    """The nonlinear pulse: training snapshots, a POD of ``R`` and of 8 modes."""

    def __init__(self, n_cells=40, nonlinear=True):
        self.problem = cases.pulse(n_cells, nonlinear=nonlinear)
        self.train, self.test = cases.grid(8), cases.uniform(3, 3)
        self.snapshots = self.problem.snapshots(self.train)
        self.basis = POD(r=R, space=self.problem.shared).build(self.snapshots)
        self.long = POD(r=8, space=self.problem.shared).build(self.snapshots)

    def build(self, hyper, basis=None, manifold=None, projection="lspg", **kw):
        return NonlinearROM.build(
            self.problem,
            basis,
            self.train,
            manifold=manifold,
            snapshots=self.snapshots,
            hyper_reduction=hyper,
            projection=projection,
            **kw,
        )


@pytest.fixture(scope="module")
def case():
    return Case()


def test_every_free_row_is_the_full_decode_lspg_in_the_identity_metric(case):
    manifold = PODClosureManifold.fit(case.long, 3, case.snapshots)
    rows = np.nonzero(np.asarray(case.problem.free(case.train[0])))[0]
    a = case.build(CollocatedResidual(points=GivenPoints(rows)), manifold=manifold)
    b = case.build(
        "none", manifold=manifold, residual_metric=InnerProduct.identity(manifold.n)
    )
    za, zb = np.asarray(a.solve_batch(case.test)), np.asarray(b.solve_batch(case.test))
    gap = np.abs(za - zb).max() / np.abs(zb).max()
    print(f"collocation on all {rows.size} free rows vs full-decode LSPG: {gap:.1e}")
    assert gap < 1e-12
    assert a.report()["online_cost"].startswith("independent of N")
    assert b.report()["online_cost"].startswith("O(N)")


def test_linear_problem_is_the_lstsq_of_the_sampled_rows():
    c = Case(nonlinear=False)
    for points in (None, SOPTPoints(source="state")):
        rom = c.build(CollocatedResidual(n_points=7, points=points), basis=c.basis)
        idx = rom.hyper_reduction.indices
        mu = c.test[0]
        lift, phi = c.problem.lifting(mu), c.basis.full_modes()
        r0 = np.asarray(c.problem.residual(mu, lift))
        jac = np.stack(
            [
                np.asarray(c.problem.residual(mu, lift + phi[:, j])) - r0
                for j in range(R)
            ],
            axis=1,
        )
        ref = -np.linalg.lstsq(jac[idx], r0[idx], rcond=None)[0]
        a, _ = rom.solve_pure(mu)
        assert np.abs(np.asarray(a) - ref).max() < 1e-10 * np.abs(ref).max()


def test_refusals(case):
    with pytest.raises(ValueError, match="projection='lspg'"):
        case.build(CollocatedResidual(), basis=case.basis, projection="galerkin")
    with pytest.raises(ValueError, match="residual_metric"):
        case.build(
            CollocatedResidual(),
            basis=case.basis,
            residual_metric=InnerProduct.identity(case.basis.n),
        )
    with pytest.raises(ValueError, match="NonlinearROM"):
        LinearROM.build(
            Case(nonlinear=False).problem,
            case.basis,
            case.train,
            hyper_reduction=CollocatedResidual(),
        )
    with pytest.raises(ValueError, match="at least as many rows"):
        case.build(CollocatedResidual(points=GivenPoints([5, 9, 12])), case.basis)
    with pytest.raises(ValueError, match="SOPTPoints"):
        case.build(CollocatedResidual(n_points=30), basis=case.basis)
    with pytest.raises(ValueError, match="row_weights"):
        CollocatedResidual(row_weights="mass")


# ----------------------------------------------------------------------
# The sampled decoder
# ----------------------------------------------------------------------


def _closure_encoder(basis, closure, key=1):
    """``P_s u -> (Phi^T X)[:, closure] P_s u``, an identity-activation MLP."""
    full = basis.inner_product.apply(basis.modes).T[:, closure]
    net = MLP(closure.size, R, [R], activation="id", key=scimba.random.key(key))
    net.layers[0].weight = full
    net.layers[0].bias = scimba.xp.zeros(R)
    net.layers[1].weight = scimba.xp.eye(R)
    net.layers[1].bias = scimba.xp.zeros(R)
    return net


@pytest.fixture(scope="module")
def sampled(case):
    """A fixed full decoder, its sample, and the sampled decoder restricted to it."""
    full = FeatureManifold(
        fc.near_identity_decoder(R, case.basis.modes),
        None,
        space=case.problem.shared,
        r=R,
        encoder=fc.exact_encoder(case.basis),
    )
    sample = CollocationSample.from_modes(case.problem, case.train[0], case.long, 8)
    manifold = SampledManifold(
        ClosureDecoder(full.phi, sample.closure),
        sample,
        space=case.problem.shared,
        r=R,
        reconstruction=GappyPOD(case.long, sample),
        encoder=_closure_encoder(case.basis, sample.closure),
    )
    return full, sample, manifold


def test_sampled_decoder_solve_is_bitwise_the_collocated_solve_of_the_full(
    case, sampled
):
    full, sample, manifold = sampled
    hyper = CollocatedResidual(points=GivenPoints(sample))
    a, rep_a = case.build(hyper, manifold=full, return_report=True)
    b, rep_b = case.build(hyper, manifold=manifold, return_report=True)
    za, zb = np.asarray(a.solve_batch(case.test)), np.asarray(b.solve_batch(case.test))
    print(f"sampled vs full decoder, same sample: max gap {np.abs(za - zb).max():.1e}")
    assert np.array_equal(za, zb)
    assert "decode" not in rep_a
    assert rep_b["decode"].startswith("approximate: gappy POD of rank 8")
    assert "O(N r_g)" in rep_b["output_cost"]
    assert rep_b["online_cost"].startswith("independent of N")
    assert not manifold.decode_is_exact and full.decode_is_exact
    # the output field is the gappy reconstruction of the closure values
    u = np.asarray(b.field(scimba.xp.asarray(zb[0]), case.test[0]).dofs())
    lift = np.asarray(case.problem.lifting(case.test[0]))
    values = np.asarray(manifold.phi_s(scimba.xp.asarray(zb[0])))
    gappy = np.asarray(manifold.reconstruction(scimba.xp.asarray(values)))
    assert np.abs(u - lift - gappy).max() < 1e-14
    targets = np.asarray(teacher_targets(full, scimba.xp.asarray(zb), sample))
    student = np.stack([np.asarray(manifold.phi_s(scimba.xp.asarray(z))) for z in zb])
    assert np.abs(targets - student).max() < 1e-13


def test_sampled_decoder_refusals(case, sampled):
    _, sample, manifold = sampled
    for hyper in ("none", EmpiricalQuadrature(), CollocatedResidual()):
        with pytest.raises(ValueError, match="GivenPoints\\(manifold.sample\\)"):
            case.build(hyper, manifold=manifold)
    with pytest.raises(ValueError, match="projection='lspg'"):
        case.build(
            CollocatedResidual(points=GivenPoints(sample)),
            manifold=manifold,
            projection="galerkin",
        )
    with pytest.raises(ValueError, match="closure only"):
        manifold.feature_map()(scimba.xp.zeros(R))
    no_output = SampledManifold(manifold.phi_s, sample, space=case.problem.shared, r=R)
    with pytest.raises(ValueError, match="GappyPOD"):
        no_output.decode(scimba.xp.zeros(R))


def test_online_system_has_no_array_of_the_full_size():
    out = {}
    for n_cells in (40, 160):
        c = Case(n_cells)
        rom = c.build(CollocatedResidual(), basis=c.basis)
        model = rom._online()
        z = scimba.xp.zeros(R)
        dims = sc.intermediate_dims(
            lambda m, p, x: _system(m, p, x), model, c.test[0], z
        )
        out[n_cells] = (c.basis.n, max(dims), rom.report()["entity_programs"])
    (n1, d1, e1), (n2, d2, e2) = out[40], out[160]
    print(
        f"collocation online: N={n1} largest dim {d1}, {e1} entities; "
        f"N={n2} largest dim {d2}, {e2} entities"
    )
    assert d1 < n1 and d2 < n1
