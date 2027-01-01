"""The two face paths of the finite-volume schemes, and their compilations."""

import logging
import re

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.finite_volume import (
    BarthJespersenLimiter,
    FiniteVolumeScheme,
    MCLimiter,
    MUSCLReconstruction,
    TimeDiscreteFVscheme,
    march_to_steady_state,
)
from scimba_jax.linear_approximation.finite_volume.face_layout import FVFaceLayout
from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
    EulerHLLCFlux,
    RusanovFlux,
    euler_wave_speed,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_conserved,
    euler_primitives,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Wall
from scimba_jax.time_discrete.butcher_tableau import build_rk2_tableau

GAMMA = 1.4


def _far_state(x):
    dim = x.shape[0]
    return euler_conserved(1.0, scimba.xp.full((dim,), 0.2), 1.0, GAMMA)


def _scheme(mesh, reconstruction, structured=None):
    """Euler with walls on the low sides, a far field on the high ones, gravity."""
    dim = mesh.dim
    model = AbstractPhysicalConservativeModel(
        EulerPDE(dim=dim, gamma=GAMMA, gravity=(0.0,) * (dim - 1) + (-0.3,))
    )
    for name in mesh.boundary_groups:
        low = name in ("west", "south", "bottom")
        model.add_boundary_condition(name, Wall() if low else Dirichlet(_far_state))
    scheme = FiniteVolumeScheme(
        model,
        VariablesFV(mesh, nb_variables=dim + 2),
        EulerHLLCFlux(GAMMA),
        assemble_second_order=False,
        assemble_reaction=True,
        assemble_source=False,
        reconstruction=None,
    )
    if structured is False:
        scheme.face_layout = FVFaceLayout(mesh, structured=False)
    if reconstruction is not None:
        scheme.reconstruction = reconstruction.prepare(mesh, scheme.face_layout)
    return scheme


def _state(scheme):
    centres = FiniteVolumeScheme._cell_centers(scheme.variables.mesh)

    def one(x):
        dim = x.shape[0]
        rho = 1.0 + 0.5 * scimba.xp.exp(-8.0 * scimba.xp.sum((x - 0.4) ** 2))
        rho = rho + 0.4 * (x[0] > 0.55)
        velocity = 0.3 * scimba.xp.sin(3.0 * x[::-1][:dim])
        return euler_conserved(rho, velocity, 1.0 + 0.3 * x[0], GAMMA)

    return scimba.vmap(one)(centres)


RECONSTRUCTIONS = {
    "P0": None,
    "MUSCL-MC": MUSCLReconstruction(MCLimiter(), variables="primitive"),
    "MUSCL-BJ": MUSCLReconstruction(BarthJespersenLimiter()),
}


@pytest.mark.parametrize("n_cells", [[5], [4, 3]])
@pytest.mark.parametrize("kind", list(RECONSTRUCTIONS))
def test_the_structured_path_is_the_face_path(n_cells, kind):
    """Shifts and slices on a Cartesian mesh give the indexed face assembly."""
    mesh = cartesian_mesh(n_cells, quad_order=2)
    fast = _scheme(mesh, RECONSTRUCTIONS[kind])
    oracle = _scheme(mesh, RECONSTRUCTIONS[kind], structured=False)
    assert fast.face_layout.structured
    assert not oracle.face_layout.structured
    dofsl = _state(fast)
    a = FiniteVolumeScheme._assembly_scheme_pure(fast, dofsl)
    b = FiniteVolumeScheme._assembly_scheme_pure(oracle, dofsl)
    scale = float(scimba.xp.max(scimba.xp.abs(b)))
    # Measured below 1e-15 relative (summation order only).
    assert float(scimba.xp.max(scimba.xp.abs(a - b))) <= 1e-13 * scale
    assert scale > 1e-2


def test_one_point_faces_compile_to_the_eager_residual():
    """One quadrature point per face, P0: the jitted residual is the eager one.

    Rusanov reads the whole cell state and its components; with a size-1
    quadrature vmap axis XLA:CPU wrote the boundary fluxes in place over the
    gathered states (0.04 off on the wall cells, NOTES.md "HLLC in scalars").
    """
    scheme = _scheme(cartesian_mesh([4, 3], quad_order=1), None)
    scheme.flux = RusanovFlux(euler_wave_speed(GAMMA))
    dofsl = _state(scheme)
    eager = scheme.spatial_rhs(dofsl)
    compiled = scimba.jit(lambda s, u: s.spatial_rhs(u))(scheme, dofsl)
    assert float(scimba.xp.max(scimba.xp.abs(compiled - eager))) < 1e-12


def test_the_layout_follows_the_mesh():
    """Structured on a Cartesian mesh; padded tables and slots otherwise."""
    layout = FVFaceLayout(cartesian_mesh([3, 2], quad_order=1))
    assert layout.structured and layout.n_slots == 4
    assert layout.slot_present.all()
    forced = FVFaceLayout(cartesian_mesh([3, 2], quad_order=1), structured=False)
    assert not forced.structured
    # Every cell sees each of its faces once, with +1 when it is the left cell.
    signs = np.zeros((6, forced.n_interior))
    rows = np.repeat(np.arange(6)[:, None], forced.cell_faces.shape[1], axis=1)
    valid = forced.cell_faces < forced.n_interior
    signs[rows[valid], forced.cell_faces[valid]] = forced.cell_signs[valid]
    expected = np.zeros_like(signs)
    expected[forced.left, np.arange(forced.n_interior)] = 1.0
    expected[forced.right, np.arange(forced.n_interior)] = -1.0
    assert np.array_equal(signs, expected)
    # Equal by value: two identical builds share their compiled programs.
    assert layout == FVFaceLayout(cartesian_mesh([3, 2], quad_order=1))
    assert layout != forced


def test_a_vmap_over_two_states_is_the_loop_on_the_structured_path():
    scheme = _scheme(cartesian_mesh([4, 3], quad_order=1), RECONSTRUCTIONS["MUSCL-MC"])
    one = _state(scheme)
    two = one[::-1]
    batched = scimba.vmap(scheme.spatial_rhs)(scimba.xp.stack([one, two]))
    for k, state in enumerate((one, two)):
        difference = scimba.xp.abs(batched[k] - scheme.spatial_rhs(state))
        assert float(scimba.xp.max(difference)) < 1e-13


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
@pytest.mark.parametrize("kind", ["P0", "MUSCL-MC"])
def test_an_identical_rebuild_compiles_nothing(kind):
    """Same run: the second build and solve reuse every program of the first."""
    state = np.asarray(_far_state(scimba.xp.zeros(2)))

    def run():
        scheme = _scheme(cartesian_mesh([4, 4], quad_order=1), RECONSTRUCTIONS[kind])
        time = TimeDiscreteFVscheme(scheme, build_rk2_tableau(), dt=1e-3)
        scimba.block_until_ready(
            time.solve_final(np.tile(state, (16, 1)), t0=0.0, nt=3)
        )

    run()
    assert _count_compiles(run) == 0


def _wave_speed(w):
    _, velocity, _, sound = euler_primitives(w, GAMMA)
    return scimba.xp.linalg.norm(velocity) + sound


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def test_a_second_march_compiles_nothing():
    scheme = _scheme(cartesian_mesh([4, 3], quad_order=1), None)
    state = _state(scheme)

    def march():
        return march_to_steady_state(
            scheme, state, _wave_speed, n_steps=4, report_every=2, verbose=False
        )

    first, _ = march()
    assert _count_compiles(march) == 0
    again, _ = march()
    assert float(scimba.xp.max(scimba.xp.abs(first - again))) == 0.0
