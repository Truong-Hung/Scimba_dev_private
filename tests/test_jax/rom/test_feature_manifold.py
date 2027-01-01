"""One feature manifold ``decode = B phi(z)`` with a network (phase M2).

Problem: the moving pulse (1D, P1 FEM; ``helpers/rom_manifold_cases.py``). The
networks are untrained: the tests check the machinery (exactness, structure,
costs), and where an accuracy is needed the weights are SET to a known map
(``helpers/rom_feature_cases.py``).

1. ``FeatureManifold(identity, modes=Phi)`` is ``LinearManifold``, bitwise.
2. POD + MLP (``modes = Phi``, ``phi : r -> n``): tangent, ``decode_at``, the
   hyper-reduction fitted on ``B`` (the M1 route), the encoder.
3. Full MLP (``modes=None``, ``phi : r -> N``, masked last layer): ``decode_at``
   against the full decode, the tangent against finite differences, the
   hyper-reduction by the sampled closure (ECSW, residual DEIM) against the
   full decode (``"none"``).
4. Acceptance: vmap = loop, no recompilation (new mu, new network weights, new
   ECSW weights), the online cost does not depend on ``N`` with ``decode_at``
   and is ``O(N)`` without, the gradient in mu.
5. Refusals and the cost statement of the report.

Measured numbers are printed (``pytest -s``).
"""

import copy
import time

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.galerkin.pointwise import sample_plan
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    NonlinearTermDEIM,
    ResidualDEIM,
)
from scimba_jax.rom.manifold import (
    ClosureDecoder,
    FeatureManifold,
    FullDecode,
    IdentityFeatures,
    LinearManifold,
    ManifoldTangent,
    NetworkFeatures,
)
from scimba_jax.rom.manifold.elliptic import manifold_galerkin_residual
from scimba_jax.rom.manifold.networks import masked_rows
from scimba_jax.rom.nonlinear import NonlinearROM, _system
from scimba_jax.rom.reduced_solve import scheme_residual
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from tests.test_jax.helpers import rom_feature_cases as fc
from tests.test_jax.helpers import rom_manifold_cases as cases
from tests.test_jax.helpers import rom_structure_cases as sc

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

R = 4


class Opaque(ScimbaPytree):
    """A decoder the masked reading does not know: ``phi.at`` gathers a full decode."""

    def __init__(self, net):
        self.net = net

    def __call__(self, z):
        return self.net(z)


@pytest.fixture(scope="module")
def case():
    return fc.FeatureCase(200)


@pytest.fixture(scope="module")
def small():
    return fc.FeatureCase(60)


def pod_mlp(case, key=0, hidden=8):
    """POD + network: ``Phi phi(z)``, ``phi`` an MLP ``r -> r`` with random weights."""
    return FeatureManifold(
        MLP(R, R, [hidden], key=scimba.random.key(key)), case.basis, r=R
    )


def full_mlp(case, last=None, hidden=8, key=0, encoder=True):
    """A full autoencoder ``modes=None``: random weights, or ``last`` as last layer."""
    n = case.basis.n
    if last is None:
        net = MLP(R, n, [hidden], key=scimba.random.key(key))
    else:
        net = fc.near_identity_decoder(R, last)
    return FeatureManifold(
        net,
        None,
        space=case.problem.shared,
        r=R,
        encoder=fc.exact_encoder(case.basis) if encoder else None,
        free=case.free,
    )


def build(case, manifold, hyper, projection="galerkin", **kw):
    """A model on a manifold (or on a reduced basis, given in its place)."""
    is_basis = hasattr(manifold, "modes")
    return NonlinearROM.build(
        case.problem,
        manifold if is_basis else None,
        case.train,
        manifold=None if is_basis else manifold,
        snapshots=case.snapshots,
        hyper_reduction=hyper,
        projection=projection,
        return_report=True,
        **kw,
    )


def _z(seed, scale=0.1):
    return scimba.xp.asarray(np.random.default_rng(seed).normal(size=R)) * scale


# ----------------------------------------------------------------------
# 1. identity phi with modes = Phi is LinearManifold
# ----------------------------------------------------------------------


def test_identity_phi_is_the_linear_manifold_bitwise(case):
    basis = case.basis
    lin = LinearManifold(basis)
    fm = FeatureManifold(IdentityFeatures(), basis)
    z = _z(0)
    u = case.fom[0]
    assert np.array_equal(np.asarray(fm.decode(z)), np.asarray(lin.decode(z)))
    assert np.array_equal(np.asarray(fm.encode(u)), np.asarray(lin.encode(u)))
    assert np.array_equal(
        np.asarray(fm.tangent(z).matrix()), np.asarray(lin.tangent(z).matrix())
    )
    # the modes given as an array (+ the space) build the same basis
    from_array = FeatureManifold(
        IdentityFeatures(), basis.modes, space=case.problem.shared
    )
    assert np.array_equal(np.asarray(from_array.decode(z)), np.asarray(lin.decode(z)))
    # and a model on it takes the code path of the basis
    ref, _ = build(case, lin, EmpiricalQuadrature(n_entities=40))
    via, _ = build(case, fm, EmpiricalQuadrature(n_entities=40))
    assert via.manifold is None
    assert np.array_equal(
        np.asarray(via.solve_batch(case.test)), np.asarray(ref.solve_batch(case.test))
    )
    print("FeatureManifold(identity, Phi): decode, encode, tangent, solve bitwise")


# ----------------------------------------------------------------------
# 2. POD + network, hyper-reduced on B (the M1 route)
# ----------------------------------------------------------------------


def test_pod_mlp_manifold_is_B_phi(case):
    m = pod_mlp(case)
    z = _z(1)
    phi = m.phi.network(z)
    assert m.n_features == R and m.n_reduced == R and m.n == case.basis.n
    gap = np.abs(np.asarray(m.decode(z) - case.basis.modes @ phi)).max()
    tangent = m.tangent(z)
    reference = ManifoldTangent(m.decode, z)
    dz = _z(2, 1.0)
    w = scimba.xp.asarray(np.random.default_rng(3).normal(size=m.n))
    for got, want in (
        (tangent.matrix(), reference.matrix()),
        (tangent.jvp(dz), reference.jvp(dz)),
        (tangent.vjp(w), reference.vjp(w)),
    ):
        assert np.abs(np.asarray(got - want)).max() < 1e-12
    print(f"POD + MLP: decode vs Phi phi(z) {gap:.1e}; tangent vs autodiff < 1e-12")
    assert gap == 0.0 or gap < 1e-15


def test_pod_mlp_decode_at_is_the_rows_of_decode(case):
    m = pod_mlp(case)
    scheme = case.problem.scheme(case.test[0])
    plan = sample_plan(scheme, np.array([3, 4, 50, 120]))
    rows = m.sample_rows(scheme, plan)
    z = _z(4)
    at = m.decode_at(z, rows)
    full = np.asarray(m.decode(z)).reshape(tuple(scheme._dof_shapes[0]))
    gap = np.abs(np.asarray(at[0]) - full[np.asarray(plan.nodes[0])]).max()
    print(f"POD + MLP decode_at vs rows of decode: {gap:.1e}")
    assert gap < 1e-14 and np.asarray(at[0]).shape[0] == plan.n_cells < m.n


def test_pod_mlp_encoder_is_applied_to_the_projection(case):
    enc = MLP(R, R, [6], key=scimba.random.key(5))
    m = FeatureManifold(
        MLP(R, R, [6], key=scimba.random.key(6)), case.basis, r=R, encoder=enc
    )
    u = case.fom[0]
    expected = enc(case.basis.coefficients(u))
    assert np.array_equal(np.asarray(m.encode(u)), np.asarray(expected))
    # without an encoder the exact linear Phi^T X u, but only if it has r entries
    bare = FeatureManifold(m.phi.network, case.basis, r=R)
    assert np.abs(np.asarray(bare.encode(u) - case.basis.coefficients(u))).max() == 0.0
    wide = FeatureManifold(MLP(R + 1, R, [6]), case.basis, r=R + 1)
    with pytest.raises(ValueError, match="give an encoder"):
        wide.encode(u)


def test_pod_mlp_hyper_reduction_on_B_reproduces_the_unreduced_system(case):
    """ECSW with every entity (full=True): ``T^T (B^T R)`` is exactly ``J^T R``."""
    m = pod_mlp(case, key=11)
    rom, report = build(case, m, EmpiricalQuadrature(full=True))
    assert rom.features is None  # modes given: the M1 route, phi itself
    worst = 0.0
    for seed, mu in zip(range(3), case.test):
        z = _z(seed + 20, 0.2)
        residual = scheme_residual(case.problem.scheme(mu))
        lift = case.problem.lifting(mu)
        galerkin = manifold_galerkin_residual(residual, m, lift)
        f, j = _system(rom._online(unscaled=True), mu, z)
        worst = max(
            worst,
            float(np.abs(np.asarray(f - galerkin(z))).max()),
            float(np.abs(np.asarray(j - scimba.jacfwd(galerkin)(z))).max()),
        )
    print(f"POD + MLP, ECSW(full): F and J against the unreduced J^T R {worst:.1e}")
    assert worst < 1e-9


def test_pod_mlp_near_identity_is_the_pod_rom(case):
    """A network set to ``Phi tanh(w z) / w`` solves like the POD ROM (r = 4)."""
    phi = fc.near_identity_decoder(R, scimba.xp.eye(R), 0.5)
    m = FeatureManifold(phi, case.basis, r=R)
    rom, report = build(case, m, EmpiricalQuadrature(n_entities=60))
    ref, _ = build(case, case.basis.truncate(R), EmpiricalQuadrature(n_entities=60))
    e_net, e_lin = case.error(rom), case.error(ref)
    z = np.asarray(rom.solve_batch(case.test))
    print(
        f"POD + MLP (near identity): error {e_net:.3e} vs POD ROM {e_lin:.3e}; "
        f"{report['entities']} cells; {report['online_cost']}"
    )
    assert abs(e_net - e_lin) < 0.05 * e_lin
    assert np.isfinite(z).all()
    assert "independent of N" in report["online_cost"]


# ----------------------------------------------------------------------
# 3. full autoencoder, modes = None
# ----------------------------------------------------------------------


def test_full_mlp_never_stores_B(case):
    m = full_mlp(case)
    assert not m.has_stored_modes and m.n == case.basis.n and m.n_features == m.n
    with pytest.raises(ValueError, match="never materialised"):
        m.feature_modes()
    z = _z(6)
    assert np.abs(np.asarray(m.decode(z)))[np.asarray(case.free) == 0].max() == 0.0
    for leaf in scimba.tree_util.tree_leaves(m):
        assert np.prod(leaf.shape) < m.n * m.n  # no (N, N) array anywhere


def test_full_mlp_tangent_against_finite_differences(small):
    m = full_mlp(small, hidden=10, key=3)
    z = _z(7, 0.3)
    jac = np.asarray(m.tangent(z).matrix())
    h = 1e-6
    fd = np.stack(
        [
            (np.asarray(m.decode(z + h * e)) - np.asarray(m.decode(z - h * e)))
            / (2 * h)
            for e in np.eye(R)
        ],
        axis=1,
    )
    rel = np.abs(jac - fd).max() / np.abs(fd).max()
    print(f"full MLP: tangent vs central differences {rel:.2e}")
    assert rel < 1e-7


def test_full_mlp_decode_at_is_the_full_decode_on_the_sampled_closure(small):
    m = full_mlp(small, hidden=10, key=4)
    assert masked_rows(m.phi.network)
    scheme = small.problem.scheme(small.test[0])
    plan = sample_plan(scheme, np.array([2, 3, 20, 41]))
    rows = m.sample_rows(scheme, plan)
    z = _z(8, 0.3)
    at = m.decode_at(z, rows)
    full = np.asarray(m.decode(z)).reshape(tuple(scheme._dof_shapes[0]))
    gap = np.abs(np.asarray(at[0]) - full[np.asarray(plan.nodes[0])]).max()
    # an MLP whose reading is not masked gathers a full decode: same values
    opaque = FeatureManifold(
        NetworkFeatures(Opaque(m.phi.network), R),
        None,
        space=small.problem.shared,
        r=R,
        free=small.free,
    )
    assert not masked_rows(opaque.phi.network)
    gap_opaque = np.abs(
        np.asarray(opaque.decode_at(z, rows)[0]) - np.asarray(at[0])
    ).max()
    print(f"full MLP: decode_at vs full {gap:.1e}; unmasked fallback {gap_opaque:.1e}")
    assert gap < 1e-14 and gap_opaque < 1e-14
    assert np.asarray(at[0]).shape[0] == plan.n_cells < m.n


def test_full_mlp_hyper_reduction_by_the_closure_is_exact_for_every_entity(small):
    """ECSW(full=True): the closure is the mesh; ``F`` and ``J`` equal ``J^T R``."""
    m = full_mlp(small, hidden=10, key=5)
    rom, _ = build(small, m, EmpiricalQuadrature(full=True), proxy_rank=8)
    assert isinstance(rom.features, ClosureDecoder)
    worst = 0.0
    for seed, mu in zip(range(3), small.test):
        z = _z(seed + 30, 0.2)
        residual = scheme_residual(small.problem.scheme(mu))
        galerkin = manifold_galerkin_residual(residual, m, small.problem.lifting(mu))
        f, j = _system(rom._online(unscaled=True), mu, z)
        worst = max(
            worst,
            float(np.abs(np.asarray(f - galerkin(z))).max()),
            float(np.abs(np.asarray(j - scimba.jacfwd(galerkin)(z))).max()),
        )
    print(f"full MLP, ECSW(full) on the closure: F, J vs unreduced J^T R {worst:.1e}")
    assert worst < 1e-9


@pytest.fixture(scope="module")
def known(case):
    """The full MLP whose last layer is ``Phi``: the POD manifold as a network."""
    return full_mlp(case, last=case.basis.modes)


HYPERS = {
    "ecsw_galerkin": (lambda: EmpiricalQuadrature(n_entities=60), "galerkin"),
    "deim_lspg": (lambda: ResidualDEIM(m=20, n_points=36), "lspg"),
}


@pytest.fixture(scope="module")
def reference(case, known):
    """The full-decode models (no hyper-reduction) and the POD ROM."""
    out = {}
    for projection in ("galerkin", "lspg"):
        rom, report = build(case, known, "none", projection)
        out[projection] = (rom, report, case.error(rom))
    return out


@pytest.mark.parametrize("which", list(HYPERS))
def test_full_mlp_sampled_solve_is_the_full_decode_solve(case, known, reference, which):
    make, projection = HYPERS[which]
    rom, report = build(case, known, make(), projection)
    full_rom, full_report, e_full = reference[projection]
    z = np.asarray(rom.solve_batch(case.test))
    z_full = np.asarray(full_rom.solve_batch(case.test))
    err = case.error(rom)
    gap = np.abs(z - z_full).max() / np.abs(z_full).max()
    print(
        f"{which}: error {err:.3e} vs full decode {e_full:.3e}; z gap {gap:.1e}; "
        f"{report['entity_programs']} entity programs, "
        f"closure {report['closure_cells']} cells"
    )
    assert isinstance(rom.features, ClosureDecoder)
    assert abs(err - e_full) < 0.02 * e_full
    assert gap < 2e-2
    # the full decode is the POD ROM (the last layer is Phi): error 0.2470 at r = 4
    pod, _ = build(case, case.basis, EmpiricalQuadrature(n_entities=60))
    assert abs(e_full - case.error(pod)) < 0.02 * e_full


def test_full_mlp_sampled_solve_with_a_strongly_nonlinear_map(case):
    """``tanh(3 z) / 3`` (the tangent varies with z): the closure = the full decode."""
    m = full_mlp(case, last=case.basis.modes)
    m.phi = NetworkFeatures(fc.near_identity_decoder(R, case.basis.modes, 3.0), R)
    sampled, _ = build(case, m, EmpiricalQuadrature(n_entities=60))
    full, _ = build(case, m, "none")
    z, z_full = (np.asarray(x.solve_batch(case.test)) for x in (sampled, full))
    gap = np.abs(z - z_full).max() / np.abs(z_full).max()
    print(f"w = 3: ECSW on the closure vs full decode, relative z gap {gap:.1e}")
    assert gap < 1e-6
    assert abs(case.error(sampled) - case.error(full)) < 1e-6


def test_full_decode_reports_its_cost(reference):
    rom, report, _ = reference["galerkin"]
    assert isinstance(rom.hyper_reduction, FullDecode)
    assert report["online_cost"].startswith("O(N)")
    assert rom.report()["hyper_reduction"] == "none (full decode)"


def test_unmasked_decoder_states_the_O_N_cost(small):
    m = FeatureManifold(
        NetworkFeatures(Opaque(MLP(R, small.basis.n, [6])), R),
        None,
        space=small.problem.shared,
        r=R,
        encoder=fc.exact_encoder(small.basis),
        free=small.free,
    )
    rom, report = build(small, m, EmpiricalQuadrature(n_entities=30), proxy_rank=8)
    print("unmasked decoder:", report["online_cost"])
    assert report["online_cost"].startswith("O(N)")


# ----------------------------------------------------------------------
# 4. Acceptance
# ----------------------------------------------------------------------


def _perturbed(manifold, key):
    """The same network structure with other weight values (a rebuilt MLP)."""
    net = manifold.phi.network
    out = MLP(
        int(net.layers[0].weight.shape[1]),
        int(net.layers[-1].weight.shape[0]),
        [int(net.layers[0].weight.shape[0])],
        key=scimba.random.key(key),
    )
    return NetworkFeatures(out, manifold.n_reduced)


@pytest.mark.parametrize("which", list(HYPERS))
def test_vmap_equals_loop_and_no_recompilation(case, known, which):
    make, projection = HYPERS[which]
    rom, _ = build(case, known, make(), projection)
    batch = np.asarray(rom.solve_batch(case.test))
    loop = np.stack([np.asarray(rom.solve_pure(mu)[0]) for mu in case.test])
    gap = np.max(np.abs(batch - loop))
    print(f"{which}: vmap vs loop {gap:.2e}")
    assert gap < 1e-12

    def again():
        rom.solve_batch(cases.uniform(5, 6))
        rom.solve_pure(cases.uniform(6, 1)[0])
        # other values of the network weights: the same program
        rom.manifold = copy.copy(known)  # the fixture stays as it is
        rom.manifold.phi = _perturbed(known, 99)
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(cases.uniform(5, 6))
        if which == "ecsw_galerkin":
            hr = rom.hyper_reduction
            hr.weights = tuple(scimba.xp.array(w) * 1.01 for w in hr.weights)
            rom.__dict__.pop("_scimba_online", None)
            rom.solve_batch(cases.uniform(5, 6))

    assert scimba.count_compilations(again, match="_solve") == 0


def test_pod_mlp_vmap_equals_loop_and_no_recompilation(case):
    m = FeatureManifold(
        fc.near_identity_decoder(R, scimba.xp.eye(R), 0.5), case.basis, r=R
    )
    rom, _ = build(case, m, EmpiricalQuadrature(n_entities=60))
    batch = np.asarray(rom.solve_batch(case.test))
    loop = np.stack([np.asarray(rom.solve_pure(mu)[0]) for mu in case.test])
    print(f"POD + MLP: vmap vs loop {np.abs(batch - loop).max():.2e}")
    assert np.abs(batch - loop).max() < 1e-12

    def again():
        rom.solve_batch(cases.uniform(5, 6))
        rom.manifold.phi = NetworkFeatures(
            fc.near_identity_decoder(R, scimba.xp.eye(R), 0.4), R
        )
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(cases.uniform(5, 6))

    assert scimba.count_compilations(again, match="_solve") == 0


def test_gradient_in_mu_against_finite_differences(case, known):
    rom, _ = build(case, known, EmpiricalQuadrature(n_entities=60))
    mu = case.test[0]
    grad = np.asarray(scimba.jacrev(lambda m: rom.solve_pure(m)[0])(mu))[:, 0]
    h = 1e-6
    fd = (
        np.asarray(rom.solve_pure(mu + h)[0]) - np.asarray(rom.solve_pure(mu - h)[0])
    ) / (2 * h)
    rel = np.abs(grad - fd).max() / np.abs(fd).max()
    print(f"closure route: dz/dmu vs finite differences {rel:.2e}")
    assert rel < 1e-6


def _intermediate_dims(rom, mu):
    """Every dimension of every intermediate value of the online system."""
    model = rom._online()
    z = scimba.xp.zeros(rom.n_reduced)
    return sc.intermediate_dims(lambda m, p, x: _system(m, p, x), model, mu, z)


def _time_solves(rom, mus):
    scimba.block_until_ready(rom.solve_batch(mus))  # compile
    rounds = []
    for _ in range(5):  # best of five: the machine is shared
        start = time.perf_counter()
        for _ in range(10):
            scimba.block_until_ready(rom.solve_batch(mus))
        rounds.append((time.perf_counter() - start) / 10)
    return min(rounds)


# ----------------------------------------------------------------------
# 5. Refusals
# ----------------------------------------------------------------------


def test_refusals(case, known):
    with pytest.raises(ValueError, match="needs space"):
        FeatureManifold(MLP(R, 5, [4]), None, r=R)
    with pytest.raises(ValueError, match="needs space"):
        FeatureManifold(MLP(R, 5, [4]), case.basis.modes, r=R)
    with pytest.raises(ValueError, match="give r"):
        FeatureManifold(MLP(R, R, [4]), case.basis)
    with pytest.raises(ValueError, match="modes=None"):
        FeatureManifold(MLP(R, R, [4]), case.basis, r=R, free=case.free)
    bare = full_mlp(case, encoder=False)
    with pytest.raises(ValueError, match="give an encoder"):
        bare.encode(case.fom[0])
    with pytest.raises(ValueError, match="for a manifold"):
        NonlinearROM.build(
            case.problem,
            case.basis,
            case.train,
            snapshots=case.snapshots,
            hyper_reduction="none",
        )
    with pytest.raises(NotImplementedError, match="nonlinear manifold"):
        build(case, known, NonlinearTermDEIM(m=4))
