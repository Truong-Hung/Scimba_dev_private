"""Independent section problems, one per frequency (``schwarz/frequencies``).

A section x factor operator with angle-independent coefficients is
``sum_t S_t (x) F_t``; the transform of the factor (modes grouped, or the
real DFT of a uniform periodic Lagrange factor, applied by FFT)
block-diagonalises it, and ``FrequencyMG`` solves each block with one
section multigrid refreshed per frequency. Small sections (2 x 2 to 8 x 8
Q2 cells), Fourier modes 0..2 and Q2 on 6 / 12 periodic cells.
"""

import logging

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
    periodic_lagrange_dof_map,
)
from scimba_jax.linear_approximation.basis.fourier_basis import (
    fourier_basis,
    periodic_angle_mesh,
)
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.basis.tensor_dof_map import (
    glued_tensor_dof_map,
    tensor_dof_map,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (
    _affine_mapping,
    cartesian_mesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import frequencies as fr
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.functional_fields import ParametricField

jax.config.update("jax_enable_x64", True)

TWO_PI = 2.0 * np.pi
QUAD = 4


def _section(n):
    return cartesian_mesh((n, n), quad_order=QUAD, bounds=[(1, 2), (0, 1)])


def _space(kind, n_section=2, n_phi=6):
    """Q2 section x (Fourier modes 0..2 | Q2 on ``n_phi`` periodic cells)."""
    section = _section(n_section)
    if kind == "modes":
        angle = periodic_angle_mesh(7)
        factor = fourier_basis(angle, (0, 1, 2))
        dof_map = tensor_dof_map(LagrangeDofMap)
    else:
        angle = Mesh(
            dim=1,
            n_cells=(n_phi,),
            ref_quad=UnitSquareTensorized(dim=1, order=QUAD),
            mapping=Mapping([_affine_mapping(((0.0, TWO_PI),))]),
            is_identity_mapping=False,
        )
        factor = lagrange_basis(angle, 2, value_equal=True)
        dof_map = glued_tensor_dof_map(LagrangeDofMap, periodic_lagrange_dof_map((0,)))
    mesh = tensor_mesh(section, angle)
    basis = TensorBasis(lagrange_basis(section, 2, value_equal=True), factor, mesh)
    return VariablesFE(basis=basis, nb_variables=1, dof_map=dof_map)


def _reaction(params, x):
    return params[0] * x[0]


def _tensor(x):
    k = scimba.xp.diag(scimba.xp.asarray([x[0], x[0], 1.0 / x[0]]))
    return k + 0.3 * scimba.xp.asarray([[0, 0, 1.0], [0, 0, 0.5], [1.0, 0.5, 0]])


def _tensor_of_phi(x):
    return _tensor(x) * (1.0 + 0.3 * scimba.xp.sin(x[2]))


def _source(x):
    return x[0] * scimba.xp.cos(x[1] + x[2])


def _scheme(space, phi_dependent=False, mass=1.0):
    """Torus metric, ``R-phi`` and ``Z-phi`` cross terms (the helix couples
    the cos and sin of a frequency), a reaction ``mass R`` (a stage's mass);
    module-level coefficients, so that two schemes share their treedef."""
    form = EllipticWeakForm(
        dim=3,
        A=_tensor_of_phi if phi_dependent else _tensor,
        c=ParametricField(_reaction, scimba.xp.asarray([mass])),
        f=_source,
    )
    return EllipticFEscheme(AbstractPhysicalWeakModel.from_weak_form(form), space)


def _section_variables(width):
    def make(n_cells):
        n = int(np.atleast_1d(n_cells)[0])
        basis_type = "scalar" if width == 1 else "vec"
        return lagrange_space(_section(n), 2, width, basis_type, value_equal=True)

    return make


def _mg(width, n_section, coarse="lu"):
    template = fr.frequency_template(_section_variables(width), width)
    hierarchy = build_hierarchy_structured(
        template, (n_section, n_section), 2, coarse_blocks="galerkin"
    )
    return MG(
        hierarchy,
        smoothers.DampedJacobiSmoother(0.6),
        nu_pre=2,
        nu_post=2,
        coarse=coarse,
    )


def _dense(scheme):
    zero = scheme._initial_dofs().reshape(-1)
    return np.asarray(
        scimba.jacfwd(lambda d: EllipticFEscheme._assembly_scheme_pure(scheme, d))(zero)
    )


def _iterations(scheme, preconditioner):
    solver = LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=preconditioner)
    _, report = EllipticFEscheme.solve(scheme, solver=solver, return_report=True)
    assert bool(report.converged)
    return int(report.n_linear)


@pytest.mark.parametrize("kind", ["modes", "dft"])
def test_the_transform_is_the_orthonormal_q_and_block_diagonalises(kind):
    """The FFT (or the gather of the modes) applies ``Q^T`` and ``Q``; ``Q`` is
    orthonormal on the used slots and every ``Q^T F_t Q`` block diagonal."""
    space = _space(kind)
    frequencies = fr.factor_frequencies(space)
    q = frequencies.q.reshape(frequencies.n_factor, -1)
    np.testing.assert_allclose(
        q.T @ q, np.diag(frequencies.active.reshape(-1)), atol=1e-14
    )
    x = np.random.default_rng(0).normal(
        size=frequencies.n_section * frequencies.n_factor
    )
    y = np.asarray(frequencies.forward(scimba.xp.asarray(x)))
    dense = (x.reshape(frequencies.n_section, -1) @ q).reshape(
        frequencies.n_section, frequencies.n_groups, frequencies.width
    )
    np.testing.assert_allclose(y, dense.transpose(1, 0, 2), atol=1e-13)
    back = np.asarray(frequencies.backward(scimba.xp.asarray(y)))
    np.testing.assert_allclose(back, x, atol=1e-13)
    fr.frequency_factors(space, frequencies)  # raises when off-block


def test_a_swept_coarse_level_matches_the_lu_on_a_time_step():
    """``MG(coarse="smoother")``: no coarse factorisation (``n_coarse^2`` per
    frequency). On a mass-dominated operator (a stage's ``R / dt`` mass)
    measured 8 iterations with the LU and with 4 + 4 Jacobi sweeps (4 and 8
    section cells); on the unit reaction the swept coarse level degrades
    (11 / 20 against 8 / 8): the option is for time steps."""
    for n_section in (4,):
        scheme = _scheme(_space("dft", n_section), mass=100.0)
        counts = [
            _iterations(scheme, fr.FrequencyMG(_mg(4, n_section, c)).freeze(scheme))
            for c in ("lu", "smoother")
        ]
        assert counts[1] <= counts[0] + 1, counts


def test_single_precision_values_keep_the_count():
    """``precision="float32"``: half the memory, measured the same 8."""
    scheme = _scheme(_space("dft", 4))
    counts = [
        _iterations(scheme, fr.FrequencyMG(_mg(4, 4), precision=p).freeze(scheme))
        for p in (None, "float32")
    ]
    assert counts[1] <= counts[0] + 1, counts


def test_the_contraction_is_reported_per_frequency():
    """One V(2, 2) Jacobi cycle: measured 0.15-0.16 on modes 0, 1, 2 and
    0.16-0.29 on the four DFT frequencies of 6 cells (8 x 8 section)."""
    for kind, width in (("modes", 2), ("dft", 4)):
        frozen = fr.FrequencyMG(_mg(width, 8)).freeze(_scheme(_space(kind, 8)))
        rates = frozen.contraction(10)
        assert rates.shape == (frozen.config.frequencies.n_groups,)
        assert rates.max() < 0.4, rates


def test_phi_averaged_blocks_precondition_coupled_frequencies():
    """``1 + 0.3 sin phi`` on the tensor: the frequencies couple, the blocks
    are those of the averaged tangent. Measured 13 iterations against 112."""
    space = _space("dft", n_section=4)
    scheme = _scheme(space, phi_dependent=True)
    frozen = fr.FrequencyMG(_mg(4, 4)).freeze(scheme)
    plain = _iterations(scheme, None)
    assert _iterations(scheme, frozen) < plain / 5


class _Count(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("Compiling "):
            self.count += 1


def test_new_values_compile_nothing():
    """Another reaction (another time step): the set-up and the solve reuse
    their programs (the structure is the multigrid's, set up once)."""
    space = _space("modes", n_section=4)
    mg = _mg(2, 4)
    first = fr.FrequencyMG(mg).freeze(_scheme(space))
    _iterations(_scheme(space), first)
    counter = _Count()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    logger.addHandler(counter)
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        other = _scheme(space, mass=3.0)
        frozen = fr.FrequencyMG(mg).freeze(other)
        scimba.block_until_ready(frozen.values)
        set_up = counter.count
    finally:
        jax.config.update("jax_log_compiles", previous)
        logger.removeHandler(counter)
    assert set_up == 0, f"{set_up} compilations for new values"


def test_a_multigrid_on_another_section_is_refused():
    space = _space("modes", n_section=2)
    with pytest.raises(ValueError, match="DOFs"):
        fr.FrequencyMG(_mg(2, 4)).freeze(_scheme(space))
