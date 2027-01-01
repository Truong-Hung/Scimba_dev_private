"""Phase B1/B2 of the ROM: pointwise tangents, detection, the linear reduced model.

1. The operator and residual assembled from the pointwise ``D`` and ``N``
   are the scheme's (FEM cells and boundary faces, DG cells, interior and
   boundary faces, a two-space Stokes scheme), vmappable in ``mu``.
2. ``detect``: a linear affine diffusion-reaction (``mu`` in the operator and
   the source), a non-affine coefficient, a nonlinear reaction (flagged, and
   refused by ``LinearROM``).
3. ``LinearROM``: exact for a full basis; ROM against FOM error decreasing
   with ``r`` on a FEM diffusion-reaction and a DG advection-diffusion with a
   parametric velocity (faces); Galerkin against LSPG; Stokes with and
   without supremizers; vmap against a loop; gradient in ``mu`` against
   finite differences; no recompilation for new values.

Measured numbers are printed (``pytest -s``).
"""

import copy
import time

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    SIPGFlux,
    SumFlux,
    UpwindFlux,
)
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
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    state_identity_matrix,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import (
    ParametricProblem,
    assemble_from_flux,
    assemble_from_tangents,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

DIM = 2


def _lagrange(mesh, order, out_dim=1, basis_type="scalar"):
    return lagrange_basis(mesh, order, out_dim, basis_type=basis_type, by_logical=False)


def _uniform(seed, low, high, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(low, high, (n, len(low))))


def _relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ----------------------------------------------------------------------
# Models (module level: stable identities, mu a leaf)
# ----------------------------------------------------------------------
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


class Source(ScimbaPytree):
    """``1 + mu_2 y``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return 1.0 + self.mu[2] * x[1]


class ExpReaction(ScimbaPytree):
    """``exp(mu_0 (x + y))``: not affine in ``mu``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return scimba.xp.exp(self.mu[0] * (x[0] + x[1]))


class Velocity(ScimbaPytree):
    """``mu_1 (cos mu_0, sin mu_0)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[1] * scimba.xp.array(
            [scimba.xp.cos(self.mu[0]), scimba.xp.sin(self.mu[0])]
        )


def _ramp(x):
    return scimba.xp.array([x[1]])


def _zero1(x):
    return scimba.xp.zeros(1)


def _zero2(x):
    return scimba.xp.zeros(DIM)


def _one(x):
    return scimba.xp.ones(())


def _anisotropic(x):
    return scimba.xp.eye(DIM) * (1.0 + 0.3 * x[1])


def _small_diffusion(x):
    return 0.05 * scimba.xp.eye(DIM)


def _quadratic(x, u):
    return u[0] * u[0]


FEM_SPACE = VariablesFE(
    basis=_lagrange(cartesian_mesh(n_cells=(4, 4), quad_order=3), 1), nb_variables=1
)
SMALL_FEM = VariablesFE(
    basis=_lagrange(cartesian_mesh(n_cells=(2, 2), quad_order=3), 1), nb_variables=1
)
DG_SPACE = VariablesDG(
    basis=_lagrange(cartesian_mesh(n_cells=(3, 3), quad_order=3), 1), nb_variables=1
)
SMALL_DG = VariablesDG(
    basis=_lagrange(cartesian_mesh(n_cells=(3, 2), quad_order=3), 1), nb_variables=1
)


def _diffusion_reaction(mu, space):
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main", EllipticWeakForm(dim=DIM, A=Diffusion(mu), c=Reaction(mu), f=Source(mu))
    )
    model.add_boundary_condition("west", Dirichlet(_ramp))
    model.add_boundary_condition("east", Robin(2.0, _ramp))
    return EllipticFEscheme(model, space)


def build_fem(_shared, mu):
    """Diffusion-reaction, Q1 4x4: Dirichlet west, Robin east, Neumann 0 else."""
    return _diffusion_reaction(mu, FEM_SPACE)


def build_small_fem(_shared, mu):
    """The same on 2x2 cells (a full basis is small)."""
    return _diffusion_reaction(mu, SMALL_FEM)


def build_exp_fem(_shared, mu):
    """A reaction ``exp(mu (x + y))``: not affine."""
    model = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(dim=DIM, A=_anisotropic, c=ExpReaction(mu), f=_one),
        dirichlet=_zero1,
    )
    return EllipticFEscheme(model, SMALL_FEM)


def build_nonlinear(_shared, mu):
    """``-div(A grad u) + u^3 = f``: not linear in u."""
    model = AbstractPhysicalWeakModel.from_weak_form(
        NLEllipticWeakForm(
            dim=DIM, A=state_identity_matrix(DIM), c=_quadratic, f=Source(mu)
        ),
        dirichlet=_zero1,
    )
    return EllipticFEscheme(model, SMALL_FEM)


DG_FLUX = SumFlux([SIPGFlux(sigma=6.0), UpwindFlux()])


def build_dg(_shared, mu):
    """DG P1 3x3 advection-diffusion, velocity angle and speed, upwind faces."""
    form = EllipticWeakForm(dim=DIM, A=_small_diffusion, b=Velocity(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticDGscheme(model, DG_SPACE, DG_FLUX)


# ----------------------------------------------------------------------
# 1. Pointwise tangents: assembly equals the scheme
# ----------------------------------------------------------------------
def _assembly_errors(scheme, seed=0):
    """Operator and residual from the pointwise data at a random state."""
    from scimba_jax.linear_approximation.galerkin.pointwise import pointwise
    from scimba_jax.rom.reduced_solve import scheme_residual

    n = int(scheme._initial_dofs().size)
    rng = np.random.default_rng(seed)
    u = scimba.xp.asarray(rng.normal(size=n))
    v = scimba.xp.asarray(rng.normal(size=n))
    residual, jvp = scimba.linearize(scheme_residual(scheme), u)
    tangents = pointwise(scheme, u)
    operator = assemble_from_tangents(scheme, tangents)
    columns = scimba.xp.stack([v, 2.0 * v], axis=1)
    return (
        _relative(operator(v), jvp(v)),
        _relative(operator(columns)[:, 1], 2.0 * jvp(v)),
        _relative(assemble_from_flux(scheme, tangents, u), residual),
        [g.kind for g in tangents.groups],
    )


@scimba.jit
def _jitted_assembly(scheme, tangents, u, v):
    return assemble_from_flux(scheme, tangents, u), assemble_from_tangents(
        scheme, tangents
    )(v)


_STOKES_MESH = cartesian_mesh(n_cells=(4, 2), quad_order=4)
VELOCITY = VariablesFE(basis=_lagrange(_STOKES_MESH, 2, DIM, "field"), nb_variables=DIM)
PRESSURE = VariablesFE(basis=_lagrange(_STOKES_MESH, 1), nb_variables=1)


class Inflow(ScimbaPytree):
    def __init__(self, amplitude):
        self.amplitude = scimba.xp.asarray(amplitude)

    def __call__(self, x):
        return scimba.xp.array([self.amplitude * 4.0 * x[1] * (1.0 - x[1]), 0.0])


class Bump(ScimbaPytree):
    """An upward body force centred at ``(c, 1/2)``: not affine in ``c``."""

    def __init__(self, centre):
        self.centre = scimba.xp.asarray(centre)

    def __call__(self, x):
        d0, d1 = x[0] - self.centre, x[1] - 0.5
        return scimba.xp.array([0.0, 5.0 * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.02)])


def build_stokes(_shared, mu):
    """Channel, mu = (viscosity, inflow amplitude, bump position); outflow east."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", StokesWeakForm(dim=DIM, f=Bump(mu[2]), viscosity=mu[0]))
    model.add_boundary_condition("0/west", Dirichlet(Inflow(mu[1])))
    model.add_boundary_condition("0/south", Dirichlet(_zero2))
    model.add_boundary_condition("0/north", Dirichlet(_zero2))
    model.add_boundary_condition("0/east", Neumann(_zero2))
    return EllipticSaddleScheme(model, [VELOCITY, PRESSURE])


# ----------------------------------------------------------------------
# 2. Detection
# ----------------------------------------------------------------------
FEM_RANGE = ([0.0, 0.5, 0.0], [2.0, 5.0, 2.0])


@pytest.fixture(scope="module")
def fem_problem():
    problem = ParametricProblem(build_fem, solver=LinearSolve())
    mus = _uniform(1, *FEM_RANGE, 12)
    structure = detect(problem, mus)
    return problem, mus, structure


def test_detect_linear_affine_diffusion_reaction(fem_problem):
    _, _, structure = fem_problem
    print("\n[detect] checks:", {k: f"{v:.1e}" for k, v in structure.checks.items()})
    assert structure.linear
    assert structure.operator_parametric and structure.rhs_parametric
    assert not structure.lifting_parametric
    cells_d = structure.kind("cells", "D")
    cells_n = structure.kind("cells", "N")
    # D: 1, mu_0 (diffusion), mu_1 (reaction) on the entries that move; the
    # Robin face does not move. N: 1, mu_2 (source) and mu_0, mu_1 acting on
    # the lifting next to the west side.
    assert (cells_d.rank, cells_n.rank) == (3, 4)
    assert cells_d.affine and cells_n.affine and structure.affine
    assert cells_d.n_varying < cells_d.size  # a constant part is split off
    assert structure.kind("boundary_faces", "D").n_varying == 0
    # held-out parameter interpolated exactly (measured 1e-14)
    assert cells_d.holdout_error < 1e-11 and cells_n.holdout_error < 1e-11
    assert max(structure.checks.values()) < 1e-13


def test_detect_non_affine_coefficient():
    problem = ParametricProblem(build_exp_fem, solver=LinearSolve())
    structure = detect(problem, _uniform(2, [0.0, 0.0, 0.0], [2.0, 1.0, 1.0], 8))
    cells_d = structure.kind("cells", "D")
    s = np.asarray(cells_d.singular_values)
    print("\n[detect exp] s_i / s_0:", " ".join(f"{v:.1e}" for v in s))
    assert structure.linear and structure.operator_parametric
    assert not cells_d.affine and not structure.affine
    assert not structure.rhs_parametric


class SingularReaction(ScimbaPytree):
    """``1 / |x - mu|`` (the EIM benchmark of Grepl et al. 2007): not affine."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d0, d1 = x[0] - self.mu[0], x[1] - self.mu[1]
        return 1.0 / scimba.xp.sqrt(d0 * d0 + d1 * d1)


EIM_SPACE = VariablesFE(
    basis=_lagrange(cartesian_mesh(n_cells=(8, 8), quad_order=3), 1), nb_variables=1
)


def build_singular(_shared, mu):
    model = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(dim=DIM, A=_anisotropic, c=SingularReaction(mu), f=_one),
        dirichlet=_zero1,
    )
    return EllipticFEscheme(model, EIM_SPACE)


def test_detect_spectrum_at_round_off_but_held_out_missed():
    """A spectrum that drops on a small set while the held-out is missed: not affine.

    Found by the EIM example: over 39 training parameters the spectrum of
    ``1 / |x - mu|`` drops below 1e-10 after 34 terms, and the held-out
    parameter is interpolated to 7e-7 only; ``detect`` raised a
    ``DetectionError`` instead of answering "not affine".
    """
    problem = ParametricProblem(build_singular, solver=LinearSolve())
    structure = detect(problem, _uniform(0, [-1.0, -1.0], [-0.01, -0.01], 40))
    cells_d = structure.kind("cells", "D")
    print(
        f"\n[detect singular] rank {cells_d.rank}, held-out {cells_d.holdout_error:.1e}"
    )
    assert cells_d.rank < 39 and cells_d.holdout_error > 1e-8
    assert not cells_d.affine and not structure.affine and structure.linear


def test_detect_nonlinear_flagged_and_refused():
    problem = ParametricProblem(build_nonlinear, solver=LinearSolve())
    mus = _uniform(3, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 4)
    structure = detect(problem, mus)
    print(
        "\n[detect nonlinear] D moves with u:",
        f"{structure.checks['D_moves_with_u[0]']:.1e}",
    )
    assert not structure.linear
    basis = POD(r=2, space=SMALL_FEM).build(scimba.xp.ones((SMALL_FEM.dofsl.size, 2)))
    with pytest.raises(NotImplementedError, match="not linear"):
        LinearROM.build(problem, basis, mus, structure=structure)


# ----------------------------------------------------------------------
# 3. The linear reduced model
# ----------------------------------------------------------------------
def _rom_error(rom, basis, test_mus, test_snapshots):
    """Largest relative L2 error of the reduced fields against the FOM."""
    a = rom.solve_batch(test_mus)
    full = rom.field(a, test_mus).dofs()
    ip = basis.full_inner_product()
    error = ip.norm(full.T - test_snapshots.full()) / ip.norm(test_snapshots.values)
    return float(np.max(np.asarray(error)))


def test_basis_with_zero_modes_is_refused():
    """More modes than the snapshots' rank: zero modes, a singular ``K``.

    Found by the elasticity example (a monolithic POD of 12 modes on a set of
    numerical rank 7 gave NaN reduced solutions, silently).
    """
    problem = ParametricProblem(build_small_fem, solver=LinearSolve())
    mus = _uniform(4, *FEM_RANGE, 2)
    train = problem.snapshots(scimba.xp.concatenate([mus, mus]))  # rank 2
    basis = POD(r=4, space=SMALL_FEM).build(train)
    with pytest.raises(ValueError, match="2 zero mode"):
        LinearROM.build(problem, basis, _uniform(5, *FEM_RANGE, 6))
    LinearROM.build(problem, basis.truncate(2), _uniform(5, *FEM_RANGE, 6))


@pytest.fixture(scope="module")
def dg_case():
    problem = ParametricProblem(build_dg, solver=LinearSolve())
    low, high = [0.0, 0.2], [np.pi, 1.0]
    mus = _uniform(8, low, high, 6)  # 8 before; bound not probed at this size
    test_mus = _uniform(9, low, high, 1)
    return problem, mus, test_mus, problem.snapshots(mus), problem.snapshots(test_mus)


@pytest.fixture(scope="module")
def stokes_case():
    problem = ParametricProblem(build_stokes, solver=LinearSolve())
    low, high = [0.5, 0.5, 0.2], [2.0, 2.0, 0.8]
    mus = _uniform(10, low, high, 12)  # >= 12 snapshots (bump term non affine)
    test_mus = _uniform(11, low, high, 1)  # bound not probed at this size
    structure = detect(problem, mus)
    return (
        problem,
        mus,
        test_mus,
        structure,
        problem.snapshots(mus),
        problem.snapshots(test_mus),
    )


# ----------------------------------------------------------------------
# Batches, gradients, compilation
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def fem_rom(fem_problem):
    problem, mus, structure = fem_problem
    basis = POD(r=4, space=FEM_SPACE).build(problem.snapshots(mus[:8]))
    return LinearROM.build(problem, basis, mus, structure=structure)


def test_vmap_equals_loop_and_timings(fem_rom):
    mus = _uniform(12, *FEM_RANGE, 4)
    batch = fem_rom.solve_batch(mus)
    loop = scimba.xp.stack([fem_rom.solve_pure(mu)[0] for mu in mus])
    np.testing.assert_allclose(
        np.asarray(batch), np.asarray(loop), rtol=1e-12, atol=1e-14
    )
    start = time.perf_counter()
    scimba.block_until_ready(fem_rom.solve_pure(mus[1])[0])
    one = time.perf_counter() - start
    start = time.perf_counter()
    scimba.block_until_ready(fem_rom.solve_batch(mus))
    print(
        f"\n[online] one solve {1e3 * one:.2f} ms, batch of 4 "
        f"{1e3 * (time.perf_counter() - start):.2f} ms"
    )
    # the reduced field puts the coefficients back in the FE space
    field = fem_rom.solve(mus[0])
    assert field.evaluate(scimba.xp.asarray([[0.3, 0.4]])).shape == (1, 1)


def test_gradient_in_mu_matches_finite_differences(fem_rom):
    def objective(mu):
        a, _ = fem_rom.solve_pure(mu)
        return (a * a).sum()

    mu = scimba.xp.asarray([0.7, 2.0, 1.1])
    grad = np.asarray(scimba.grad(objective)(mu))
    eps = 1e-5
    fd = np.asarray(
        [
            (objective(mu + eps * e) - objective(mu - eps * e)) / (2 * eps)
            for e in np.eye(3)
        ]
    )
    print(f"\n[gradient] {grad} against {fd}")
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-10)


def test_new_parameters_and_terms_do_not_recompile(fem_rom):
    solve = scimba.jit(lambda rom, mu: rom.solve_pure(mu)[0])
    mus = _uniform(13, *FEM_RANGE, 3)
    hyper = copy.copy(fem_rom.hyper_reduction)
    hyper.a_terms = 2.0 * hyper.a_terms
    hyper.b_terms = 3.0 * hyper.b_terms
    scaled = LinearROM(
        fem_rom.problem,
        fem_rom.basis,
        hyper,
        fem_rom.projection,
        fem_rom.lifting_vector,
    )
    scimba.block_until_ready(hyper.a_terms)

    def again():
        scimba.block_until_ready(solve(fem_rom, mus[1]))
        scimba.block_until_ready(solve(scaled, mus[2]))

    first = scimba.count_compilations(
        lambda: scimba.block_until_ready(solve(fem_rom, mus[0]))
    )
    assert first > 0
    assert scimba.count_compilations(again) == 0, (
        "a new parameter or new terms recompiled the solve"
    )


def test_uncovered_schemes_are_refused():
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (  # noqa: E501
        EllipticFEschemeMonoSpace,
    )
    from scimba_jax.linear_approximation.galerkin.pointwise import pointwise

    class WithExtraTerms(EllipticFEschemeMonoSpace):
        """A subclass may add terms the pointwise reading does not know."""

    scheme = build_small_fem(None, scimba.xp.ones(3))
    scheme.__class__ = WithExtraTerms
    with pytest.raises(NotImplementedError, match="subclass"):
        pointwise(scheme)
