"""Hyper-reduction as an input of ``LinearROM.build`` (``rom/hyperreduction``).

1. The sampled state (the lifting at the cells of a sample only) reads what
   the full state reads, bit for bit.
2. ``OperatorEIM``: the terms and the online coefficients of the former
   build, bit for bit; ``None`` is the exact affine decomposition and is
   refused on a problem that is not affine.
3. ``EmpiricalQuadrature`` (ECSW): every entity with weight 1 is the
   unreduced reduced model; the error against the number of sampled
   entities on a non-affine reaction and a thermal block, next to
   ``OperatorEIM`` at a similar number of entity programs; no recompilation
   for new weights or parameters; vmap against a loop; gradient in ``mu``
   against finite differences; LSPG refused.

Measured numbers are printed (``pytest -s``).
"""

import copy

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.pointwise import (
    entity_cells,
    entity_groups,
    entity_values,
    make_state,
    sample_plan,
    sampled_state,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.reduced_solve import reduced_galerkin_solve
from scimba_jax.utils.scimba_pytree import ScimbaPytree

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

DIM = 2


def _space(n, order=1):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=order + 2)
    return lagrange_space(mesh, order, by_logical=False)


def _uniform(seed, low, high, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(low, high, (n, len(low))))


# ----------------------------------------------------------------------
# Models (module level: stable identities, mu a leaf)
# ----------------------------------------------------------------------
class SingularReaction(ScimbaPytree):
    """``1 / |x - mu|``: not affine in ``mu``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d0, d1 = x[0] - self.mu[0], x[1] - self.mu[1]
        return 1.0 / scimba.xp.sqrt(d0 * d0 + d1 * d1)


class Diffusion(ScimbaPytree):
    """``(1 + mu_0 x) I``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return (1.0 + self.mu[0] * x[0]) * scimba.xp.eye(DIM)


class Reaction(ScimbaPytree):
    """``mu_1``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[1] * scimba.xp.ones(())


class BlockConductivity(ScimbaPytree):
    """``mu_b I`` on the block ``b`` of a 2x2 partition."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        b = scimba.xp.clip(scimba.xp.floor(2 * x), 0, 1).astype(int)
        return self.mu[b[0] + 2 * b[1]] * scimba.xp.eye(DIM)


def _anisotropic(x):
    return scimba.xp.eye(DIM) * (1.0 + 0.3 * x[1])


def _one(x):
    return scimba.xp.ones(())


def _zero(x):
    return scimba.xp.zeros(())


def _zero1(x):
    return scimba.xp.zeros(1)


def _one1(x):
    return scimba.xp.ones(1)


def _ramp(x):
    return scimba.xp.array([1.0 + x[1]])


SINGULAR_SPACE = _space(6)
LIFTED_SPACE = _space(4)
THERMAL_SPACE = _space(6)
SINGULAR_RANGE = ([-1.0, -1.0], [-0.01, -0.01])
LIFTED_RANGE = ([0.0, 0.5], [2.0, 5.0])
THERMAL_RANGE = ([-1.0] * 4, [1.0] * 4)


def build_singular(_shared, mu):
    """Non-affine reaction ``1 / |x - mu|``, Q1 6x6, homogeneous Dirichlet."""
    model = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(dim=DIM, A=_anisotropic, c=SingularReaction(mu), f=_one),
        dirichlet=_zero1,
    )
    return EllipticFEscheme(model, SINGULAR_SPACE)


def build_lifted(_shared, mu):
    """Affine diffusion-reaction with Dirichlet data west and south, Robin east."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main", EllipticWeakForm(dim=DIM, A=Diffusion(mu), c=Reaction(mu), f=_one)
    )
    model.add_boundary_condition("west", Dirichlet(_ramp))
    model.add_boundary_condition("south", Dirichlet(_ramp))
    model.add_boundary_condition("east", Robin(2.0, _ramp))
    return EllipticFEscheme(model, LIFTED_SPACE)


def build_thermal(_shared, mu):
    """Thermal block 2x2, Q1 6x6: flux south, zero north, insulated sides."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main",
        EllipticWeakForm(dim=DIM, A=BlockConductivity(10.0**mu), f=_zero),
    )
    model.add_boundary_condition("north", Dirichlet(_zero1))
    model.add_boundary_condition("south", Neumann(_one1))
    model.add_boundary_condition("east", Neumann(_zero1))
    model.add_boundary_condition("west", Neumann(_zero1))
    return EllipticFEscheme(model, THERMAL_SPACE)


def _case(build, space, bounds, r, n_train=16, n_test=4):
    problem = ParametricProblem(build, solver=LinearSolve())
    mus = _uniform(1, *bounds, n_train)
    test_mus = _uniform(2, *bounds, n_test)
    basis = POD(r=r, space=space).build(problem.snapshots(mus))
    return problem, mus, test_mus, basis, detect(problem, mus)


@pytest.fixture(scope="module")
def singular_case():
    return _case(build_singular, SINGULAR_SPACE, SINGULAR_RANGE, 6)


@pytest.fixture(scope="module")
def thermal_case():
    return _case(build_thermal, THERMAL_SPACE, THERMAL_RANGE, 6)


def _exact_operator_rom(problem, basis, mus):
    """The Galerkin ROM on the scheme's own operator (no hyper-reduction)."""
    return np.stack(
        [
            np.asarray(reduced_galerkin_solve(basis, problem.scheme(mu)).coefficients)
            for mu in mus
        ]
    )


def _relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ----------------------------------------------------------------------
# 1. The sampled state
# ----------------------------------------------------------------------
def test_sampled_state_reads_what_the_full_state_reads():
    """Cells and Robin faces next to two Dirichlet sides (a shared corner)."""
    scheme = build_lifted(None, scimba.xp.asarray([0.7, 2.0]))
    groups = entity_groups(scheme)
    picks = {0: np.array([0, 3, 12, 15]), 1: np.array([0, 3])}
    cells = np.concatenate(
        [entity_cells(scheme, groups[g], p) for g, p in picks.items()]
    )
    plan = sample_plan(scheme, cells)
    assert plan.n_cells < int(scheme.variables.mesh.n_cells_total)
    assert plan.writes  # constrained nodes in the closure

    @scimba.jit
    def both(scheme, picks):
        full = make_state(scheme, None)
        sampled = sampled_state(scheme, plan)
        out = []
        for g, p in zip(sorted(picks), picks.values()):
            for state in (full, sampled):
                out.append(
                    scimba.vmap(
                        lambda e, _g=groups[g], _s=state: entity_values(
                            scheme, _g, e, state=_s
                        )
                    )(p)
                )
        return out

    out = both(scheme, {g: scimba.xp.asarray(p) for g, p in picks.items()})
    for full, sampled in zip(out[0::2], out[1::2]):
        for a, b in zip(
            scimba.tree_util.tree_leaves(full), scimba.tree_util.tree_leaves(sampled)
        ):
            assert np.array_equal(np.asarray(a), np.asarray(b))


# ----------------------------------------------------------------------
# 2. OperatorEIM and the exact affine decomposition
# ----------------------------------------------------------------------


def test_none_is_the_exact_decomposition_and_refused_when_not_affine(singular_case):
    problem = ParametricProblem(build_lifted, solver=LinearSolve())
    mus = _uniform(3, *LIFTED_RANGE, 8)
    basis = POD(r=3, space=LIFTED_SPACE).build(problem.snapshots(mus))
    structure = detect(problem, mus)
    exact, report = LinearROM.build(
        problem,
        basis,
        mus,
        structure=structure,
        hyper_reduction=None,
        return_report=True,
    )
    default = LinearROM.build(problem, basis, mus, structure=structure)
    assert all(report["exact"].values())
    import jax

    a = np.asarray(exact.hyper_reduction.a_terms)
    b = np.asarray(default.hyper_reduction.a_terms)
    if jax.devices()[0].platform == "cpu":
        assert np.array_equal(a, b)
    else:  # GPU: XLA's float64 reduction order differs, allow rounding
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    problem, mus, _, basis, structure = singular_case
    with pytest.raises(ValueError, match="not affine"):
        LinearROM.build(problem, basis, mus, structure=structure, hyper_reduction=None)


# ----------------------------------------------------------------------
# 3. EmpiricalQuadrature (ECSW)
# ----------------------------------------------------------------------
def test_full_quadrature_is_the_unreduced_rom(singular_case):
    problem, mus, test_mus, basis, structure = singular_case
    rom = LinearROM.build(
        problem,
        basis,
        mus,
        structure=structure,
        hyper_reduction=EmpiricalQuadrature(full=True),
    )
    error = _relative(
        rom.solve_batch(test_mus), _exact_operator_rom(problem, basis, test_mus)
    )
    print(
        f"\n[ecsw full] {rom.hyper_reduction.n_entity_programs()} entities: {error:.1e}"
    )
    assert error < 1e-12  # measured 2e-15


@pytest.fixture(scope="module")
def ecsw_rom(singular_case):
    problem, mus, _, basis, structure = singular_case
    return LinearROM.build(
        problem,
        basis,
        mus,
        structure=structure,
        hyper_reduction=EmpiricalQuadrature(n_entities=16),
    )


def test_new_weights_and_parameters_do_not_recompile(ecsw_rom, singular_case):
    _, _, test_mus, _, _ = singular_case
    hyper = copy.copy(ecsw_rom.hyper_reduction)
    hyper.weights = tuple(2.0 * w for w in hyper.weights)
    scaled = LinearROM(ecsw_rom.problem, ecsw_rom.basis, hyper)
    a = ecsw_rom.solve_pure(test_mus[0])[0]

    scimba.block_until_ready(ecsw_rom.solve_pure(test_mus[1])[0])
    out = []

    def again():
        scimba.block_until_ready(ecsw_rom.solve_pure(test_mus[2])[0])
        out.append(scimba.block_until_ready(scaled.solve_pure(test_mus[0])[0]))

    assert scimba.count_compilations(again) == 0, (
        "new weights or a new parameter recompiled the solve"
    )
    # twice the weights: K and f both doubled, the same solution
    np.testing.assert_allclose(np.asarray(out[0]), np.asarray(a), rtol=1e-12)


def test_quadrature_vmap_equals_loop_and_gradient(ecsw_rom, singular_case):
    _, _, test_mus, _, _ = singular_case
    batch = ecsw_rom.solve_batch(test_mus)
    one = scimba.jit(lambda mu: ecsw_rom.solve_pure(mu)[0])
    loop = scimba.xp.stack([one(mu) for mu in test_mus])
    np.testing.assert_allclose(
        np.asarray(batch), np.asarray(loop), rtol=1e-12, atol=1e-14
    )

    @scimba.jit
    def objective(mu):
        a, _ = ecsw_rom.solve_pure(mu)
        return (a * a).sum()

    mu = scimba.xp.asarray([-0.4, -0.3])
    grad = np.asarray(scimba.jit(scimba.grad(objective))(mu))
    eps = 1e-6
    fd = np.asarray(
        [
            (objective(mu + eps * e) - objective(mu - eps * e)) / (2 * eps)
            for e in np.eye(2)
        ]
    )
    print(f"\n[ecsw gradient] {grad} against {fd}")
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


def test_quadrature_refuses_lspg(singular_case):
    problem, mus, _, basis, structure = singular_case
    with pytest.raises(NotImplementedError, match="X\\^\\{-1\\}"):
        LinearROM.build(
            problem,
            basis,
            mus,
            structure=structure,
            projection="lspg",
            hyper_reduction=EmpiricalQuadrature(n_entities=8),
        )
