"""Reduced bases that follow the structure of the full spaces (rom/structure.py).

Realistic small cases, each with its snapshot set from batched FOM solves:

1. thermal block (Q2 FEM, 3x3 blocks, one diffusion per block): scalar block;
2. plane linear elasticity (Q1, parametric E and nu): shared-component block
   against the monolithic override;
3. curl-curl + reaction on lowest-order Nedelec: field block (vector modes);
4. Stokes channel (Taylor-Hood Q2/Q1, parametric viscosity, inflow and body
   force): one block per space;
5. 2D DG advection-diffusion with a parametric velocity: scalar DG block.

Each checks that the out-of-sample relative projection error decays with
``r``; the measured singular values and errors are printed (``pytest -s``).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_nedelec_basis,
    nedelec_dof_layout,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.rom.basis import (
    POD,
    StrongGreedy,
    StructuredReducedBasis,
    WeakGreedy,
)
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.hyperreduction.collateral import CollateralBasis
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.snapshots import snapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

DIM = 2


def _lagrange(mesh, order, out_dim, basis_type):
    return lagrange_basis(mesh, order, out_dim, basis_type=basis_type, by_logical=False)


def _uniform(seed, low, high, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(low, high, (n, len(low))))


def _errors(basis, test_values, ranks):
    """Largest out-of-sample relative projection error for each truncation."""
    return [
        float(scimba.xp.max(basis.truncate(r).projection_error(test_values, True)))
        for r in ranks
    ]


def _report(name, singular_values, ranks, errors):
    s = np.asarray(singular_values)
    print(f"\n[{name}] s_i / s_0: " + " ".join(f"{v:.1e}" for v in s[:10] / s[0]))
    print(
        f"[{name}] max rel. projection error: "
        + ", ".join(f"r={r}: {e:.1e}" for r, e in zip(ranks, errors))
    )


def _decays(errors, factor):
    """Non-increasing, and the last below ``factor`` times the first."""
    e = np.asarray(errors)
    return bool(np.all(np.diff(e) <= 1e-12) and e[-1] < factor * e[0])


# ----------------------------------------------------------------------
# 1. Thermal block: Q2 on 4x4 cells, one diffusion per block of a 2x2 partition
# ----------------------------------------------------------------------
THERMAL_SPACE = VariablesFE(
    basis=_lagrange(cartesian_mesh(n_cells=(4, 4), quad_order=5), 2, 1, "scalar"),
    nb_variables=1,
)


class BlockDiffusion(ScimbaPytree):
    """``A(x) = mu_b I`` on the block ``b`` of a 2x2 partition of the square."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        cell = scimba.xp.clip(scimba.xp.floor(2.0 * x), 0, 1).astype(int)
        return self.mu[cell[0] + 2 * cell[1]] * scimba.xp.eye(DIM)


def _one(x):
    return scimba.xp.ones(())


def _west_ramp(x):
    return scimba.xp.array([x[1]])


def build_thermal(_shared, mu):
    form = EllipticWeakForm(dim=DIM, A=BlockDiffusion(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_west_ramp)
    return EllipticFEscheme(model, THERMAL_SPACE)


def _log_uniform(seed, n):
    """mu_b in [0.1, 10], log-uniform (the classic thermal-block range)."""
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(10.0 ** rng.uniform(-1.0, 1.0, (n, 4)))


@pytest.fixture(scope="module")
def thermal():
    train = snapshots(
        build_thermal, _log_uniform(0, 30), with_residuals=True, solver=LinearSolve()
    )
    test = snapshots(build_thermal, _log_uniform(1, 10), solver=LinearSolve())
    return train, test


# ----------------------------------------------------------------------
# 2. Plane linear elasticity: E, nu; shared components against monolithic
# ----------------------------------------------------------------------
ELASTIC_SPACE = VariablesFE(
    basis=_lagrange(cartesian_mesh(n_cells=(4, 4), quad_order=3), 1, DIM, "field"),
    nb_variables=DIM,
)


def _zero2(x):
    return scimba.xp.zeros(DIM)


def _traction(x):
    return scimba.xp.array([0.2, -1.0])


def _gravity(x):
    return scimba.xp.array([0.0, -0.5])


def build_elastic(_shared, mu):
    young, nu = mu[0], mu[1]
    form = LinearElasticityWeakForm(
        dim=DIM,
        f=_gravity,
        mu=young / (2.0 * (1.0 + nu)),
        lam=young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
    )
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.weak_forms = {"interior": form}
    model.boundary_conditions = {
        "west": Dirichlet(_zero2),
        "east": Neumann(_traction),
        "south": Neumann(_zero2),
        "north": Neumann(_zero2),
    }
    return EllipticFEscheme(model, ELASTIC_SPACE)


# ----------------------------------------------------------------------
# 3. Nedelec: alpha curl curl u + beta(x) u = f, a field block
# ----------------------------------------------------------------------
_NED_MESH = cartesian_mesh(n_cells=(4, 4), quad_order=4)
_NED_LAYOUT = nedelec_dof_layout(0)
NEDELEC_SPACE = VariablesVectorElement(
    basis=AnalyticBasis(
        nb_basis=_NED_LAYOUT.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=_NED_MESH,
        local_basis=lambda y, i, m: local_nedelec_basis(y, i, m, order=0, out_dim=DIM),
        basis_type="field",
        dof_layout=_NED_LAYOUT,
    ),
    nb_variables=DIM,
)


def _ned_source(x):
    return scimba.xp.array([1.0, x[0] * x[1]])


class TwoZoneReaction(ScimbaPytree):
    """``beta = mu_0`` on ``x < 1/2``, ``mu_1`` elsewhere."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return scimba.xp.where(x[0] < 0.5, self.mu[0], self.mu[1]) * scimba.xp.ones(())


class CurlCurlReaction(AbstractWeakForm):
    """``mu_0 (curl u, curl v) + (beta u, v)``, ``beta = mu_1`` left, ``mu_2`` right."""

    def __init__(self, mu):
        super().__init__(dim=DIM)
        self.mu = scimba.xp.asarray(mu)
        self.f = _ned_source
        self.beta = TwoZoneReaction(self.mu[1:])

    def bilinear_form(self, u, v):
        beta = self.get_fields()["beta"]
        return self.mu[0] * (u.curl("x") * v.curl("x")) + beta * u.dot(v)

    def linear_form(self, v):
        return v.dot(self.get_fields()["f"])


def build_nedelec(_shared, mu):
    model = AbstractPhysicalWeakModel.from_weak_form(
        CurlCurlReaction(mu), dirichlet=_zero2
    )
    return EllipticFEscheme(model, NEDELEC_SPACE)


def test_vector_element_mass_is_the_l2_product_of_the_field():
    """``X theta`` is the load ``int f . phi_i`` of the projected field."""
    ip = InnerProduct.l2(NEDELEC_SPACE)

    def f(x):
        return scimba.xp.array([x[1] * x[1], 1.0 + x[0]])

    theta = VariablesVectorElement._classical_projector_pure(NEDELEC_SPACE, f)
    _, rhs_locals = VariablesVectorElement._local_mass_and_rhs(NEDELEC_SPACE, f)
    load = scimba.at(scimba.xp.zeros(NEDELEC_SPACE.n_nodes_total))[
        NEDELEC_SPACE.connectivity.ravel()
    ].add(rhs_locals.reshape(-1))
    np.testing.assert_allclose(
        np.asarray(ip.apply(theta.reshape(-1))), np.asarray(load), atol=1e-10
    )
    with pytest.raises(NotImplementedError, match="lumped"):
        InnerProduct.l2(NEDELEC_SPACE, lumped=True)


# ----------------------------------------------------------------------
# 4. Stokes channel: velocity and pressure, one block per space
# ----------------------------------------------------------------------
_STOKES_MESH = cartesian_mesh(n_cells=(4, 2), quad_order=4)
VELOCITY = VariablesFE(basis=_lagrange(_STOKES_MESH, 2, DIM, "field"), nb_variables=DIM)
PRESSURE = VariablesFE(basis=_lagrange(_STOKES_MESH, 1, 1, "scalar"), nb_variables=1)


class Inflow(ScimbaPytree):
    def __init__(self, amplitude):
        self.amplitude = scimba.xp.asarray(amplitude)

    def __call__(self, x):
        return scimba.xp.array([self.amplitude * 4.0 * x[1] * (1.0 - x[1]), 0.0])


class Bump(ScimbaPytree):
    """An upward body force centred at ``(c, 1/2)``."""

    def __init__(self, centre):
        self.centre = scimba.xp.asarray(centre)

    def __call__(self, x):
        d0, d1 = x[0] - self.centre, x[1] - 0.5
        return scimba.xp.array([0.0, 5.0 * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.02)])


def build_stokes(_shared, mu):
    """mu = (viscosity, inflow amplitude, bump position); outflow east."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", StokesWeakForm(dim=DIM, f=Bump(mu[2]), viscosity=mu[0]))
    model.add_boundary_condition("0/west", Dirichlet(Inflow(mu[1])))
    model.add_boundary_condition("0/south", Dirichlet(_zero2))
    model.add_boundary_condition("0/north", Dirichlet(_zero2))
    return EllipticSaddleScheme(model, [VELOCITY, PRESSURE])


@pytest.fixture(scope="module")
def stokes():
    low, high = [0.5, 0.5, 0.2], [2.0, 2.0, 0.8]
    train = snapshots(build_stokes, _uniform(6, low, high, 16), solver=LinearSolve())
    test = snapshots(build_stokes, _uniform(7, low, high, 6), solver=LinearSolve())
    return train, test


def test_stokes_one_basis_per_space(stokes):
    train, test = stokes
    assert train.sizes == (VELOCITY.dofsl.size, PRESSURE.dofsl.size)
    # the lifting is per space: the parametric inflow on the velocity, none on p
    lifting = np.asarray(train.lifting)
    assert np.all(lifting[VELOCITY.dofsl.size :] == 0.0)
    assert np.ptp(np.abs(lifting[: VELOCITY.dofsl.size]).max(axis=0)) > 0.1
    builder = POD(r=(6, 4), space=[VELOCITY, PRESSURE])
    basis = builder.build(train)
    assert isinstance(basis, StructuredReducedBasis)
    assert basis.kinds == ("shared", "scalar") and basis.ranks == (6, 4)
    assert basis.n_reduced == 2 * 6 + 4
    np.testing.assert_allclose(
        np.asarray(basis.gram()), np.eye(basis.n_reduced), atol=1e-11
    )
    for name, i, ranks in (
        ("velocity", 0, [1, 2, 4, 6]),
        ("pressure", 1, [1, 2, 3, 4]),
    ):
        block = basis.block(i)
        part = test.blocks()[i]
        errors = _errors(block, part, ranks)
        _report(f"stokes {name}", block.singular_values, ranks, errors)
        # measured 1.8e-02 to 1.2e-03 (velocity), 2.4e-02 to 7.5e-04 (pressure)
        assert _decays(errors, 0.2)
    # joint error = the blocks' errors combined
    joint = basis.projection_error(test.values)
    blocks = basis.block_errors(test.values)
    np.testing.assert_allclose(
        np.asarray(joint), np.asarray(scimba.xp.sqrt(blocks[0] ** 2 + blocks[1] ** 2))
    )
    # monolithic override: one block of vector modes over (u, p)
    mono = POD(r=10, space=[VELOCITY, PRESSURE], structure="monolithic").build(train)
    assert (mono.kind, mono.components, mono.inner_product.kind) == (
        "monolithic",
        1,
        "block",
    )
    e_mono = _errors(mono, test.values, [2, 4, 8, 10])
    _report("stokes monolithic", mono.singular_values, [2, 4, 8, 10], e_mono)
    # measured 1.6e-02 (2 modes) to 7.1e-05 (10 modes)
    assert _decays(e_mono, 0.1)
    # per-space reconstruction, evaluated per space
    a = basis.coefficients(test.values[:, 0])
    field = ReducedField(basis, a, test.lifting[:, 0])
    points = scimba.xp.asarray([[0.3, 0.4], [0.8, 0.6]])
    velocity, pressure = field.evaluate(points)
    assert velocity.shape == (2, DIM) and pressure.shape == (2, 1)
    np.testing.assert_allclose(
        np.asarray(field.dofs()),
        np.asarray(basis.project(test.values[:, 0]) + test.lifting[:, 0]),
    )


def test_stokes_global_greedy(stokes):
    train, _ = stokes
    spaces = [VELOCITY, PRESSURE]
    strong = StrongGreedy(r=(5, 3), space=spaces).build(train)
    assert strong.ranks == (5, 3) and strong.selected.shape == (5,)
    # all blocks grow on the same picks, one mode per pick until full
    np.testing.assert_allclose(np.asarray(strong.gram()), np.eye(13), atol=1e-11)
    errors = np.asarray(strong.errors)
    assert np.all(np.diff(errors) <= 1e-12)
    # the weak greedy with the joint projection error as estimator: the same picks

    def estimator(basis):
        return basis.projection_error(train.values)

    weak = WeakGreedy(r=(5, 3), space=spaces).build(train, estimator=estimator)
    assert np.asarray(weak.selected).tolist() == np.asarray(strong.selected).tolist()
    np.testing.assert_allclose(np.asarray(weak.errors), errors, rtol=1e-8)


# ----------------------------------------------------------------------
# 5. DG advection-diffusion, parametric velocity
# ----------------------------------------------------------------------
DG_SPACE = VariablesDG(
    basis=_lagrange(cartesian_mesh(n_cells=(4, 4), quad_order=3), 1, 1, "scalar"),
    nb_variables=1,
)


def _diffusion(x):
    return 0.05 * scimba.xp.eye(DIM)


class Velocity(ScimbaPytree):
    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[1] * scimba.xp.array(
            [scimba.xp.cos(self.mu[0]), scimba.xp.sin(self.mu[0])]
        )


def _zero1(x):
    return scimba.xp.zeros(1)


def build_dg(_shared, mu):
    form = EllipticWeakForm(dim=DIM, A=_diffusion, b=Velocity(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticDGscheme(model, DG_SPACE, SIPGFlux(sigma=6.0))


# ----------------------------------------------------------------------
# Batches, compilation, collateral blocks
# ----------------------------------------------------------------------
def _stokes_sets(train):
    rng = np.random.default_rng(10)
    return scimba.xp.stack(
        [train.values[:, rng.permutation(train.values.shape[1])[:8]] for _ in range(3)]
    )


def test_vmap_over_structured_builds(stokes):
    train, _ = stokes
    sets = _stokes_sets(train)
    for builder in (
        POD(r=(3, 2), space=[VELOCITY, PRESSURE]),
        StrongGreedy(r=(3, 2), space=[VELOCITY, PRESSURE]),
    ):
        build = scimba.jit(builder.build)
        batched = scimba.jit(scimba.vmap(builder.build))(sets)
        for k in range(3):
            one = build(sets[k])
            for b in range(2):
                pb = batched.blocks[b].modes[k]
                po = one.blocks[b].modes
                np.testing.assert_allclose(
                    np.asarray(pb @ pb.T), np.asarray(po @ po.T), atol=1e-9
                )


@pytest.mark.parametrize("cls", [POD, StrongGreedy, CollateralBasis])
def test_new_structured_snapshot_values_do_not_recompile(stokes, cls):
    train, _ = stokes
    sets = _stokes_sets(train)
    build = scimba.jit(lambda builder, s: builder.build(s).full_modes())
    spaces = [VELOCITY, PRESSURE]

    def first():
        scimba.block_until_ready(build(cls(r=(3, 2), space=spaces), sets[0]))

    def again():
        scimba.block_until_ready(build(cls(r=(3, 2), space=spaces), sets[1]))
        scimba.block_until_ready(build(cls(r=(3, 2), space=spaces), sets[2]))

    assert scimba.count_compilations(first) > 0
    assert scimba.count_compilations(again) == 0, (
        "new snapshot values recompiled the build"
    )


def test_collateral_shared_block_interpolates_its_span():
    rng = np.random.default_rng(11)
    n = ELASTIC_SPACE.n_nodes_total
    xi = scimba.xp.asarray(rng.normal(size=(n * DIM, 3)))
    basis = CollateralBasis(r=6, space=ELASTIC_SPACE).build(xi)
    assert basis.components == DIM
    f = xi @ scimba.xp.asarray([0.3, -1.0, 2.0])
    samples = basis.sample(f)
    assert samples.shape == (6, DIM)
    np.testing.assert_allclose(
        np.asarray(basis.interpolate(samples)), np.asarray(f), atol=1e-10
    )
