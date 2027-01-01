"""Global quantities of the solution in a Galerkin residual: ``pre_computation``.

The problem: ``-Laplace(u) = 1 + alpha * mean(u)`` on the unit square,
``u = 0`` on the boundary, ``mean`` the mean of the DOFs -- a linear
functional of the whole solution, which no cell can compute from its own DOFs.
It is affine in ``u``, and its discrete solution is known exactly: with ``w``
the discrete solution of ``-Laplace(w) = 1`` (same scheme), ``u = (1 + alpha
m) w`` and ``m = mean(w) / (1 - alpha mean(w))``.

The hook belongs to the Galerkin base: the same models run on continuous Q2
(FEM, Dirichlet lifted before the model sees the DOFs), discontinuous Q2 (DG,
SIPG) and a two-space FEM (the model receives the lists).

What is checked:

- both hooks give that solution;
- ``pre_computation`` (differentiated) makes Newton exact: ONE step, whatever
  the route -- matrix-free, dense Jacobian;
- ``pre_computation_without_diff`` freezes the mean in the linearisation: a
  fixed point, several steps, and it runs in the block mode too;
- the block mode refuses the differentiated hook, which it cannot represent.

A 3 x 3 Q2 mesh: the property is algebraic, not a convergence.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

ALPHA = 5.0
_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def _one(x):
    return scimba.xp.ones(1)


def _zero(x):
    return scimba.xp.zeros(1)


class _MeanSourceForm(LaplacianWeakForm):
    """``grad u . grad v = (1 + alpha mean(u)) v``, the mean pre-computed.

    A Laplacian, so that the SIPG flux reads its ``A``.
    """

    def __init__(self):
        super().__init__(dim=2)

    def linear_form(self, v):
        return (1.0 + ALPHA * self.pre_computed("mean")) * v


class _FrozenMean(AbstractPhysicalWeakModel):
    def __init__(self):
        super().__init__(dim=2)
        self.weak_forms = {"main": _MeanSourceForm()}
        self.boundary_conditions = {"boundary": Dirichlet(_zero)}

    def pre_computation_without_diff(self, field, samples=None):
        return {"mean": scimba.xp.mean(field.dofsl)}


class _DifferentiatedMean(_FrozenMean):
    def pre_computation(self, field, samples=None):
        return {"mean": scimba.xp.mean(field.dofsl)}


class _TwoSpaceForm(AbstractWeakForm):
    """Two copies of the problem, both sources read the first space's mean."""

    def __init__(self):
        super().__init__(dim=2)

    def bilinear_form(self, u, v):
        return ParamVecFunction.cat(
            [ui.gradient("x").dot(vi.gradient("x")) for ui, vi in zip(u, v)]
        )

    def linear_form(self, v):
        source = 1.0 + ALPHA * self.pre_computed("mean")
        return ParamVecFunction.cat([source * vi for vi in v])


class _TwoSpaceFrozen(AbstractPhysicalWeakModel):
    def __init__(self):
        super().__init__(dim=2)
        self.weak_forms = {"main": _TwoSpaceForm()}
        self.boundary_conditions = {"boundary": Dirichlet(_zero)}

    def pre_computation_without_diff(self, field, samples=None):
        assert len(field) == 2
        return {"mean": scimba.xp.mean(field[0].dofsl)}


class _TwoSpaceDifferentiated(_TwoSpaceFrozen):
    def pre_computation_without_diff(self, field, samples=None):
        return {}

    def pre_computation(self, field, samples=None):
        return {"mean": scimba.xp.mean(field[0].dofsl)}


KINDS = ["fe", "dg", "fe2"]
_MODELS = {
    "frozen": {"fe": _FrozenMean, "dg": _FrozenMean, "fe2": _TwoSpaceFrozen},
    "differentiated": {
        "fe": _DifferentiatedMean,
        "dg": _DifferentiatedMean,
        "fe2": _TwoSpaceDifferentiated,
    },
}


def _basis():
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    return lagrange_basis(mesh, 2)


def _scheme(model, linearization="blocks", kind="fe"):
    basis = _basis()
    if kind == "dg":
        return EllipticDGscheme(
            model,
            VariablesDG(basis=basis, nb_variables=1),
            SIPGFlux(sigma=10.0),
            linearization=linearization,
        )
    if kind == "fe2":
        return EllipticFEscheme(
            model,
            [VariablesFE(basis=basis, nb_variables=1) for _ in range(2)],
            linearization=linearization,
        )
    return EllipticFEscheme(
        model, VariablesFE(basis=basis, nb_variables=1), linearization=linearization
    )


def _solver(kind):
    return EllipticDGscheme if kind == "dg" else EllipticFEscheme


def _dofs(scheme):
    return np.concatenate(
        [np.asarray(v.dofsl).reshape(-1) for v in scheme.variables_list]
    )


@pytest.fixture(scope="module")
def exact():
    """``(1 + alpha m) w`` per scheme, from the plain Poisson solution ``w``."""
    out = {}
    for kind in ("fe", "dg"):
        poisson = _solver(kind).solve(
            _scheme(
                AbstractPhysicalWeakModel.from_weak_form(
                    LaplacianWeakForm(dim=2, f=_one), dirichlet=_zero
                ),
                kind=kind,
            )
        )
        w = _dofs(poisson)
        w_mean = w.mean()
        assert ALPHA * w_mean < 1.0  # the frozen version's fixed point contracts
        out[kind] = (1.0 + ALPHA * w_mean / (1.0 - ALPHA * w_mean)) * w
    out["fe2"] = np.concatenate([out["fe"], out["fe"]])
    return out


def _solve(model, linearization="blocks", kind="fe", **kwargs):
    scheme, report = _solver(kind).solve(
        _scheme(model, linearization, kind), return_report=True, **kwargs
    )
    return _dofs(scheme), report


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("matrix_free", [True, False])
def test_differentiated_hook_makes_newton_exact(exact, kind, matrix_free):
    u, report = _solve(
        _MODELS["differentiated"][kind](), "jvp", kind, matrix_free=matrix_free
    )
    # Affine in u, derivative included: one Newton step, matrix-free (jvp) or
    # with the dense Jacobian.
    assert int(report.n_iter) == 1
    assert np.max(np.abs(u - exact[kind])) < 1e-12


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("linearization", ["blocks", "jvp"])
def test_frozen_hook_converges_as_a_fixed_point(exact, kind, linearization):
    u, report = _solve(_MODELS["frozen"][kind](), linearization, kind)
    assert bool(report.converged)
    # The mean is a constant for the linearisation: a fixed point of rate
    # alpha * mean(w) = 0.12, not one step -- measured 15 steps (0.12^15 ~ 2e-14),
    # blocks and jvp alike.
    assert int(report.n_iter) > 2
    assert np.max(np.abs(u - exact[kind])) < 1e-12


@pytest.mark.parametrize("kind", KINDS)
def test_blocks_refuse_the_differentiated_hook(kind):
    with pytest.raises(NotImplementedError, match="pre_computation"):
        _solver(kind).solve(_scheme(_MODELS["differentiated"][kind](), "blocks", kind))


@pytest.mark.parametrize("kind", ["fe", "dg"])
def test_a_form_reading_values_nobody_computed_says_so(kind):
    class _NoHook(AbstractPhysicalWeakModel):
        def __init__(self):
            super().__init__(dim=2)
            self.weak_forms = {"main": _MeanSourceForm()}
            self.boundary_conditions = {"boundary": Dirichlet(_zero)}

    with pytest.raises(RuntimeError, match="pre_computation_without_diff"):
        _solver(kind).solve(_scheme(_NoHook(), kind=kind))
