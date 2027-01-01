"""The four suspected issues of the assembly-engines audit (2026-11-18).

``notes/assembly_engines_audit.md``, "2.3" and "2.10": a zero pattern of
``D`` shared across meshes, the tensor assembly without a fallback for a
second derivative, the sum-factorisation fallback inside a trace, and the
frequency blocks' tangent taken by differences of unit jets. Each case is
checked against the general path (or ``jacfwd``), on 2 x 2 meshes.
"""

import copy

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.basis.fourier_basis import (
    fourier_basis,
    periodic_angle_mesh,
)
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.basis.tensor_dof_map import tensor_dof_map
from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (
    cartesian_mesh,
    rectilinear_mesh,
)
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.solvers.schwarz import frequencies as fr
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)

jax.config.update("jax_enable_x64", True)


def _section_x_modes():
    """Q2 on a 2 x 2 section x Fourier modes 0..2 (product Gauss rule)."""
    section = cartesian_mesh((2, 2), quad_order=4, bounds=[(1, 2), (0, 1)])
    angle = periodic_angle_mesh(7)
    basis = TensorBasis(
        lagrange_basis(section, 2, value_equal=True),
        fourier_basis(angle, (0, 1, 2)),
        tensor_mesh(section, angle),
    )
    return VariablesFE(
        basis=basis, nb_variables=1, dof_map=tensor_dof_map(LagrangeDofMap)
    )


def _q2_rectilinear():
    """Q2 on 2 x 2 cells of unequal sizes: a sum-factorised space."""
    mesh = rectilinear_mesh([(0.0, 0.3, 1.0), (-1.0, 0.1, 0.5)], quad_order=3)
    return lagrange_space(mesh, 2, dof_map=LagrangeDofMap, value_equal=True)


def _tensor(x):
    """An anisotropic torus-like tensor with R-phi and Z-phi cross terms."""
    k = scimba.xp.diag(scimba.xp.asarray([x[0], x[0], 1.0 / x[0]]))
    return k + 0.3 * scimba.xp.asarray([[0, 0, 1.0], [0, 0, 0.5], [1.0, 0.5, 0]])


class _HessianForm(AbstractWeakForm):
    """``-lap u v + u v``: reads a second derivative of the unknown."""

    def __init__(self, dim):
        super().__init__(dim=dim)

    def bilinear_form(self, u, v):
        return -u.laplacian("x") * v + u * v

    def linear_form(self, v):
        return 1.0 * v


def _hessian_model(dim):
    return AbstractPhysicalWeakModel.from_weak_form(
        _HessianForm(dim), dirichlet=lambda x: 0.1 + 0.0 * x[..., :1]
    )


def _gap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _blocks_and_residual(scheme, dofs):
    return scimba.jit(EllipticFEscheme.element_matrices_and_residual)(scheme, dofs)


def _dofs(scheme):
    shape = scheme.variables.dofsl.shape
    return 0.3 * scimba.random.normal(scimba.random.key(0), shape)


def test_the_zero_pattern_of_one_mesh_is_not_used_on_another(monkeypatch):
    """A reaction that vanishes on ``[0, 1]^2`` and not on ``[1, 2] x [0, 1]``:
    the second mesh keeps its value-value entry of ``D``. The pattern was
    cached by the form's structure (and program) alone: the second mesh's
    blocks lost the reaction, a gap of 0.17."""
    monkeypatch.setattr(fast_assembly, "PROBE_SCALAR", True)
    model = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(
            dim=2,
            A=lambda x: scimba.xp.eye(2),
            b=lambda x: scimba.xp.zeros(2),
            c=lambda x: scimba.xp.where(x[0] > 1.0, 5.0, 0.0),
            f=lambda x: scimba.xp.ones(1),
        ),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )

    def space(x0):
        bounds = [(x0, x0 + 1.0), (0.0, 1.0)]
        mesh = cartesian_mesh((2, 2), quad_order=3, bounds=bounds)
        return VariablesFE(basis=lagrange_basis(mesh, 1), nb_variables=1)

    kept = []
    for x0 in (0.0, 1.0):
        general = EllipticFEscheme(model, space(x0), assembly="general")
        fast = EllipticFEscheme(model, space(x0)).prepare()
        kept.append(fast._fast_plan[0].pairs[0].kept)
        dofs = _dofs(general)
        blocks_g, res_g = _blocks_and_residual(general, dofs)
        blocks_f, res_f = _blocks_and_residual(fast, dofs)
        assert _gap(blocks_f, blocks_g) < 1e-13
        assert _gap(res_f, res_g) < 1e-13
    # gradient diagonal only, then with the reaction (value-value entry 0)
    assert kept == [((4, 8),), ((0, 4, 8),)]


def test_a_second_derivative_on_a_tensor_basis_takes_the_general_path():
    """The factorised rows carry first derivatives only: they raised
    ``SecondDerivativeError``; the general path serves the form now."""
    general = EllipticFEscheme(
        _hessian_model(3), _section_x_modes(), assembly="general"
    )
    fast = EllipticFEscheme(_hessian_model(3), _section_x_modes())
    dofs = _dofs(general)
    pure = scimba.jit(EllipticFEscheme._assembly_scheme_pure)
    assert _gap(pure(fast, dofs), pure(general, dofs)) < 1e-13
    blocks_g, res_g = _blocks_and_residual(general, dofs)
    blocks_f, res_f = _blocks_and_residual(fast, dofs)
    assert _gap(blocks_f, blocks_g) < 1e-13
    assert _gap(res_f, res_g) < 1e-13


@pytest.mark.skipif(
    scimba.get_backend() != "jax",
    reason="JAX only: on torch a prepared scheme assembles with relaxed jet probes "
    "(fast_assembly._probes_for), which take the form as probed at its plan's "
    "order; a stale plan is then not detected",
)
def test_a_stale_factorised_plan_falls_back_in_every_trace(monkeypatch):
    """A prepared scheme copied with a second-order form keeps its order-1
    plan (no library path does this: a fresh scheme gets an order-2 plan).
    Each trace tries the plan, meets the ``JetOrderError`` and assembles by
    the general path: same residual; the concrete scheme keeps its plan."""
    own = EllipticFEscheme(_hessian_model(2), _q2_rectilinear()).prepare()
    assert own._sumfact_plan.order == 2
    laplace = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)),
        dirichlet=lambda x: 0.1 + 0.0 * x[..., :1],
    )
    fast = EllipticFEscheme(laplace, _q2_rectilinear()).prepare()
    assert fast._sumfact_plan.order == 1
    stale = copy.copy(fast)
    stale.pde = _hessian_model(2)
    general = EllipticFEscheme(_hessian_model(2), _q2_rectilinear(), assembly="general")
    tried = []
    original = sf.volume_rows

    def counting(*args):
        tried.append(1)
        return original(*args)

    monkeypatch.setattr(sf, "volume_rows", counting)
    dofs = _dofs(general)
    want = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(general, dofs)
    for trace in range(2):
        got = scimba.jit(lambda s, d: EllipticFEscheme._assembly_scheme_pure(s, d))(
            stale, dofs
        )
        assert _gap(got, want) < 1e-13
        assert len(tried) == trace + 1
        assert stale._sumfact_plan is not None


def test_the_section_operators_are_the_tangent_of_a_nonlinear_form():
    """``(1 + u^2) K grad u . grad v + (1 + u^2) u v`` has, at ``u = 0``, the
    tangent of the linear form ``K grad u . grad v + u v``. Differences of
    unit jets read ``(1 + 1) u v`` and ``(1 + 1) K``-terms instead: 7e-3 of
    the largest entry (measured), 1e-16 with the tangent by JVP."""
    space = _section_x_modes()

    def scheme(form):
        model = AbstractPhysicalWeakModel.from_weak_form(form)
        return EllipticFEscheme(model, space)

    nonlinear = NLEllipticWeakForm(
        dim=3,
        A=lambda x, u: (1.0 + u[0] * u[0]) * _tensor(x),
        c=lambda x, u: 1.0 + u[0] * u[0],
        f=lambda x: scimba.xp.ones(1),
    )
    linear = EllipticWeakForm(
        dim=3, A=_tensor, c=lambda x: 1.0, f=lambda x: scimba.xp.ones(1)
    )
    got = fr.section_operators(scheme(nonlinear))
    want = fr.section_operators(scheme(linear))
    assert _gap(got, want) < 1e-13
