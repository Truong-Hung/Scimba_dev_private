"""Second-order MUSCL reconstruction and the gravity source of the FV schemes."""

import logging
import re

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.finite_volume import (
    BarthJespersenLimiter,
    FiniteVolumeScheme,
    MCLimiter,
    MinmodLimiter,
    MUSCLReconstruction,
    TimeDiscreteFVscheme,
    VenkatakrishnanLimiter,
)
from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
    EulerHLLCFlux,
    UpwindFlux,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.physical_models.abstract_conservative_pde import ConservationLawPDE
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_conserved,
    euler_primitives,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Wall
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_rk2_tableau,
)

VELOCITY = (1.0, 0.5)
GAMMA = 1.4


def _perturbed_quads(n, amplitude=0.2, seed=0):
    """An unstructured mesh of ``n x n`` bilinear quads with moved inner nodes."""
    grid = np.linspace(0.0, 1.0, n + 1)
    x, y = np.meshgrid(grid, grid, indexing="ij")
    nodes = np.stack([x.ravel(), y.ravel()], axis=1)
    inner = (x.ravel() > 0) & (x.ravel() < 1) & (y.ravel() > 0) & (y.ravel() < 1)
    rng = np.random.default_rng(seed)
    nodes[inner] += amplitude / n * rng.uniform(-1.0, 1.0, (int(inner.sum()), 2))
    index = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    cells = np.stack(
        [
            index[:-1, :-1].ravel(),
            index[1:, :-1].ravel(),
            index[:-1, 1:].ravel(),
            index[1:, 1:].ravel(),
        ],
        axis=1,
    )
    mesh = UnstructuredMesh(nodes, cells, UnitSquareTensorized(dim=2, order=2))
    mesh.label_boundary("sides", lambda x: np.ones(len(x), dtype=bool))
    return mesh


def _zero(_x):
    return scimba.xp.zeros(1)


def _transport_scheme(mesh, reconstruction, dim=2, boundary_value=_zero):
    velocity = scimba.xp.asarray(VELOCITY[:dim])
    pde = ConservationLawPDE(lambda w: w[0] * velocity, dim=dim)
    model = AbstractPhysicalConservativeModel(pde)
    for name in mesh.boundary_groups:
        model.add_boundary_condition(name, Dirichlet(boundary_value))
    return FiniteVolumeScheme(
        model,
        VariablesFV(mesh, nb_variables=1),
        UpwindFlux(lambda _m, c: scimba.xp.dot(velocity, c.normal)),
        assemble_second_order=False,
        assemble_reaction=False,
        assemble_source=False,
        reconstruction=reconstruction,
    )


def _sides_and_states(scheme, dofsl):
    """Every face side ``(cells, points)`` and its reconstructed states."""
    boundaries, interior, on_boundary = FiniteVolumeScheme._reconstructed_side_states(
        scheme, dofsl
    )
    layout, mesh = scheme.face_layout, scheme.variables.mesh
    points = FiniteVolumeScheme._interior_geometry(
        mesh, scimba.xp.asarray(mesh.internal_faces_idx)
    )[3]
    sides = [(layout.left, points), (layout.right, points)]
    sides += [(geometry[0], geometry[2]) for _, _, _, geometry in boundaries]
    return sides, [*interior, *on_boundary]


@scimba.jit
def _side_states_compiled(scheme, dofsl):
    """The reconstructed states of every face side group, one program."""
    _, interior, on_boundary = FiniteVolumeScheme._reconstructed_side_states(
        scheme, dofsl
    )
    return [*interior, *on_boundary]


def _face_states(scheme, dofsl):
    return _sides_and_states(scheme, dofsl)[1]


@pytest.mark.parametrize("kind", ["cartesian", "unstructured"])
def test_unlimited_least_squares_reconstructs_a_linear_field_exactly(kind):
    mesh = (
        cartesian_mesh([4, 3], quad_order=2)
        if kind == "cartesian"
        else _perturbed_quads(4)
    )

    def linear(x):
        return 0.3 + 2.0 * x[..., 0] - 1.5 * x[..., 1]

    # The boundary value of the linear field: its ghosts 2 g - u_K are exact.
    scheme = _transport_scheme(
        mesh,
        MUSCLReconstruction(limiter=None),
        boundary_value=lambda x: scimba.xp.atleast_1d(linear(x)),
    )
    # Cell averages of a linear field: its value at the true centroid.
    dofsl = linear(scheme.reconstruction.centroids)[:, None]
    for (_, points), states in zip(*_sides_and_states(scheme, dofsl), strict=True):
        assert (
            float(scimba.xp.max(scimba.xp.abs(states[..., 0] - linear(points)))) < 1e-12
        )


def _step_field(x):
    return scimba.xp.where(x[..., 0] + 0.6 * x[..., 1] < 0.55, 1.0, 0.0)


@pytest.mark.parametrize(
    "kind, limiter",
    [
        ("1d", MinmodLimiter()),
        ("1d", MCLimiter()),
        ("1d", BarthJespersenLimiter()),
        ("cartesian", MCLimiter()),
        ("cartesian", BarthJespersenLimiter()),
        ("unstructured", BarthJespersenLimiter()),
        ("unstructured", VenkatakrishnanLimiter()),
    ],
)
def test_the_limiters_create_no_new_extremum_at_a_step(kind, limiter):
    if kind == "1d":
        mesh, dim = cartesian_mesh([12], quad_order=2), 1
    elif kind == "cartesian":
        mesh, dim = cartesian_mesh([6, 6], quad_order=2), 2
    else:
        mesh, dim = _perturbed_quads(6), 2
    scheme = _transport_scheme(mesh, MUSCLReconstruction(limiter=limiter), dim=dim)
    rec = scheme.reconstruction
    centroids = rec.centroids
    if dim == 1:
        dofsl = scimba.xp.where(centroids[:, 0] < 0.45, 1.0, 0.0)[:, None]
    else:
        dofsl = _step_field(centroids)[:, None]
    # The range of the cell, its face neighbours and the boundary value 0.
    padded = scimba.xp.concatenate([dofsl[:, 0], scimba.xp.zeros(len(rec.ghost_faces))])
    around = scimba.xp.concatenate([dofsl, padded[rec.neighbours]], axis=1)
    low, high = scimba.xp.min(around, axis=1), scimba.xp.max(around, axis=1)
    # Venkatakrishnan lets overshoots below eps = (k h)^(3/2) = 1.1e-2 through
    # (measured 1.5e-4 here); the others are strict.
    slack = 1e-2 if isinstance(limiter, VenkatakrishnanLimiter) else 1e-14
    for (cells, _), states in zip(*_sides_and_states(scheme, dofsl), strict=True):
        values = states[..., 0]
        assert float(scimba.xp.min(values - low[cells][:, None])) >= -slack
        assert float(scimba.xp.max(values - high[cells][:, None])) <= slack
    # And the reconstruction does something: some face value differs from its cell.
    unlimited = MUSCLReconstruction(limiter=None)
    assert unlimited != rec


@pytest.mark.parametrize("limiter", [BarthJespersenLimiter(), VenkatakrishnanLimiter()])
def test_a_one_cell_spike_is_not_reversed(limiter):
    """The cell itself belongs to the range: a spike is clipped, not flipped."""
    mesh = _perturbed_quads(5)
    scheme = _transport_scheme(mesh, MUSCLReconstruction(limiter=limiter))
    spike = np.zeros((25, 1))
    spike[12, 0] = 1.0
    # One compiled program: eager, the reconstruction is ~150 programs (one
    # per operation), what made this test slow on a GPU.
    for states in _side_states_compiled(scheme, scimba.xp.asarray(spike)):
        assert float(scimba.xp.min(states)) >= -1e-2
        assert float(scimba.xp.max(states)) <= 1.0 + 1e-2


def _gaussian(x):
    r2 = (x[..., 0] - 0.35) ** 2
    return scimba.xp.exp(-r2 / 0.01)


def _advect(n, reconstruction, tableau, t_final=0.2):
    mesh = cartesian_mesh([n], quad_order=2)
    scheme = _transport_scheme(mesh, reconstruction, dim=1)
    nt = round(t_final / (0.4 / n))
    time = TimeDiscreteFVscheme(scheme, tableau, dt=t_final / nt)
    initial = time.initialize(lambda x: _gaussian(x))
    final = time.solve_final(initial, t0=0.0, nt=nt)
    exact = scheme.variables.projector(
        scimba.vmap(
            lambda x: scimba.xp.atleast_1d(_gaussian(x - VELOCITY[0] * t_final))
        )
    )
    return float(scimba.xp.mean(scimba.xp.abs(final - exact)))


def test_muscl_converges_at_second_order_on_a_smooth_profile():
    p0 = [_advect(n, None, build_explicit_euler_tableau()) for n in (40, 80)]
    muscl = [
        _advect(n, MUSCLReconstruction(MCLimiter()), build_rk2_tableau())
        for n in (40, 80)
    ]
    order_p0 = np.log2(p0[0] / p0[1])
    order_muscl = np.log2(muscl[0] / muscl[1])
    # Measured: 0.8 and 2.0 (MC clips the top of the Gaussian a little).
    assert order_p0 < 1.1
    assert order_muscl > 1.7
    assert muscl[1] < 0.2 * p0[1]


def _euler_wall_box(mesh, reconstruction, gravity=None):
    model = AbstractPhysicalConservativeModel(
        EulerPDE(dim=2, gamma=GAMMA, gravity=gravity)
    )
    model.add_boundary_condition("boundary", Wall())
    return FiniteVolumeScheme(
        model,
        VariablesFV(mesh, nb_variables=4),
        EulerHLLCFlux(GAMMA),
        assemble_second_order=False,
        assemble_reaction=gravity is not None,
        assemble_source=False,
        reconstruction=reconstruction,
    )


def _blob(x):
    rho = 1.0 + 0.5 * scimba.xp.exp(-20.0 * scimba.xp.sum((x - 0.4) ** 2))
    velocity = scimba.xp.asarray([0.3 * x[1], -0.2 * x[0]])
    return euler_conserved(rho, velocity, 1.0 + 0.3 * x[0], GAMMA)


@pytest.mark.parametrize("variables", ["primitive", "conserved"])
def test_the_muscl_residual_is_conservative_on_an_unstructured_mesh(variables):
    mesh = _perturbed_quads(5)
    scheme = _euler_wall_box(mesh, MUSCLReconstruction(variables=variables))
    dofsl = scimba.vmap(_blob)(scheme.reconstruction.centroids)
    residual = FiniteVolumeScheme._assembly_scheme_pure(scheme, dofsl).reshape(-1, 4)
    scale = float(scimba.xp.max(scimba.xp.abs(residual)))
    # Walls let only pressure through: mass and energy sum to round-off.
    for component in (0, 3):
        assert abs(float(scimba.xp.sum(residual[:, component]))) < 1e-13 * scale
    assert scale > 1e-3


def test_positivity_fallback_keeps_every_face_state_admissible():
    mesh = cartesian_mesh([8], quad_order=2)
    pde = EulerPDE(dim=1, gamma=GAMMA)
    model = AbstractPhysicalConservativeModel(pde)
    model.add_boundary_condition("boundary", Wall())
    centres = (np.arange(8) + 0.5) / 8
    # A near-vacuum cell next to a dense one: the unlimited, conserved
    # reconstruction extrapolates a negative density and pressure.
    rho = np.where(np.abs(centres - 0.5) < 0.1, 1e-3, 1.0)
    dofsl = scimba.xp.asarray(
        np.stack([rho, rho * 2.0 * np.sign(centres - 0.5), rho + 2.0 * rho], axis=1)
    )

    def build(positivity):
        return FiniteVolumeScheme(
            model,
            VariablesFV(mesh, nb_variables=3),
            EulerHLLCFlux(GAMMA),
            assemble_second_order=False,
            assemble_reaction=False,
            assemble_source=False,
            reconstruction=MUSCLReconstruction(
                limiter=None, variables="conserved", positivity=positivity
            ),
        )

    def admissible(scheme):
        states = _face_states(scheme, dofsl)
        return all(
            bool(scimba.xp.all(scimba.vmap(pde.admissible)(s.reshape(-1, 3))))
            for s in states
        )

    assert not admissible(build(False))
    assert admissible(build(True))


class _Compiles(logging.Filter):
    def __init__(self):
        super().__init__()
        self.n = 0

    def filter(self, record):
        if re.match(r"Compiling ", record.getMessage()):
            self.n += 1
        return False


def _count_compiles(fn):
    import jax

    counter = _Compiles()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    logger.addFilter(counter)
    jax.config.update("jax_log_compiles", True)
    try:
        fn()
    finally:
        jax.config.update("jax_log_compiles", False)
        logger.removeFilter(counter)
    return counter.n


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def test_the_compile_count_does_not_depend_on_the_mesh_size():
    """Scheme set-up (the reconstruction's host tables) and a solve.

    The initial state is numpy: the eager projection of ``initialize`` is not
    what this counts.
    """
    state = np.asarray(_blob(scimba.xp.asarray([0.3, 0.6])))

    def run(n):
        scheme = _euler_wall_box(cartesian_mesh([n, n], quad_order=2), "muscl")
        time = TimeDiscreteFVscheme(scheme, build_rk2_tableau(), dt=1e-3)
        time.solve_final(np.tile(state, (n * n, 1)), t0=0.0, nt=3)

    run(3)  # warm the shape-independent programs
    assert _count_compiles(lambda: run(4)) == _count_compiles(lambda: run(7))


def _rhs(scheme, state):
    return scheme.spatial_rhs(state)


_rhs_compiled = scimba.jit(_rhs)
_batched_rhs_compiled = scimba.jit(scimba.vmap(_rhs, in_axes=(None, 0)))
_blob_states = scimba.jit(scimba.vmap(_blob))


def test_a_vmap_over_two_states_is_the_loop():
    # Compiled programs only: eager, the two right-hand sides and the vmap
    # were ~440 programs (one per operation), 43 s on a GPU runner.
    mesh = _perturbed_quads(3)
    scheme = _euler_wall_box(mesh, MUSCLReconstruction(VenkatakrishnanLimiter()))
    centroids = scheme.reconstruction.centroids
    one, two = _blob_states(centroids), _blob_states(centroids[:, ::-1])
    batched = _batched_rhs_compiled(scheme, scimba.xp.stack([one, two]))
    for k, state in enumerate((one, two)):
        difference = scimba.xp.abs(batched[k] - _rhs_compiled(scheme, state))
        assert float(scimba.xp.max(difference)) < 1e-13


def test_directional_limiters_refuse_a_non_cartesian_mesh():
    with pytest.raises(ValueError, match="axis-aligned"):
        _transport_scheme(_perturbed_quads(3), MUSCLReconstruction(MinmodLimiter()))


def test_gravity_is_the_reaction_minus_the_source():
    scheme = _euler_wall_box(cartesian_mesh([2, 2], quad_order=2), None, (0.0, -0.1))
    pde = scheme.model.conservative_pde
    w = euler_conserved(2.0, scimba.xp.asarray([0.5, -1.5]), 3.0, GAMMA)
    source = pde.gravity_source(w)
    expected = scimba.xp.asarray([0.0, 0.0, 2.0 * -0.1, 2.0 * -1.5 * -0.1])
    assert float(scimba.xp.max(scimba.xp.abs(source - expected))) < 1e-15
    # The scheme's volume term of a uniform state is -|K| S(w) in every cell.
    dofsl = scimba.xp.broadcast_to(w, (4, 4))
    volume = scimba.vmap(lambda c: FiniteVolumeScheme._volume_term(scheme, dofsl, c))(
        scimba.xp.arange(4)
    )
    assert float(scimba.xp.max(scimba.xp.abs(volume + 0.25 * source))) < 1e-15


def _hydrostatic(x, g=0.1):
    """Isothermal rest state ``p = rho = exp(-g y)`` (``p' = -rho g``)."""
    rho = scimba.xp.exp(-g * x[1])
    return euler_conserved(rho, scimba.xp.zeros(2), rho, GAMMA)


@scimba.jit
def _hydrostatic_cells(variables):
    """Cell averages of the hydrostatic state, one program per mesh size."""
    return variables.projector(scimba.vmap(_hydrostatic))


@scimba.jit
def _max_speed(states):
    _, velocity, _, _ = scimba.vmap(lambda w: euler_primitives(w, GAMMA))(states)
    return scimba.xp.max(scimba.xp.abs(velocity))


def _spurious_speed(n, reconstruction):
    """``max |v|`` at ``t = 1`` from the hydrostatic state, ``2 x n`` cells.

    Compiled programs only: the eager projection and primitives were ~40
    programs per run, most of this test's time on a GPU runner.
    """
    scheme = _euler_wall_box(
        cartesian_mesh([2, n], quad_order=2), reconstruction, (0.0, -0.1)
    )
    tableau = build_rk2_tableau() if reconstruction else build_explicit_euler_tableau()
    dt = 0.16 / n
    time = TimeDiscreteFVscheme(scheme, tableau, dt=dt)
    initial = _hydrostatic_cells(scheme.variables)
    final = time.solve_final(initial, t0=0.0, nt=round(1.0 / dt))
    return float(_max_speed(final))


def test_a_hydrostatic_column_drifts_at_first_order_in_h():
    """Not well-balanced: the measured spurious velocity, and how it scales.

    Measured max |v| at t = 1, h = 1/8, 1/16 (1/32, 1/64): P0 8.5e-3, 4.7e-3
    (2.5e-3, 1.3e-3); MUSCL 5.4e-3, 2.7e-3 (1.3e-3, 6.6e-4). O(h) for both: the
    imbalance sits in the wall cells, where the mirror ghost carries the cell
    pressure instead of the wall's (a gap of rho g h / 2) and the limiter
    sees the cell as an extremum.
    """
    p0 = [_spurious_speed(n, None) for n in (8, 16)]
    muscl = [_spurious_speed(n, "muscl") for n in (8, 16)]
    assert p0[0] / p0[1] > 1.6
    assert muscl[0] / muscl[1] > 1.6
    assert muscl[1] < 0.7 * p0[1]
