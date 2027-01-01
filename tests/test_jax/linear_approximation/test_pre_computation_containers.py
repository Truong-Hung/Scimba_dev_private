"""The model's pre-computation on a multi-patch container: once, on the whole field.

The problem of ``test_pre_computation.py``: ``-Laplace(u) = 1 + alpha *
mean(u)``, ``u = 0`` on the boundary, ``mean`` the mean of the DOFs the model
sees. On a container it must be the mean over every patch: a patch computing
it on its own DOFs would solve another problem. The model sees the container's
variables holding the DOFs (``with_dofs(container.variables, dofs)``), whose
``dofsl`` is every patch's block in patch order. Affine in ``u``: with ``w``
the container's Poisson solution and ``L w`` those DOFs,
``u = (1 + alpha m) w`` and ``m = mean(L w) / (1 - alpha mean(L w))``.

2 x 2 straight Q2 patches, glued three ways: shared DOFs (conforming FEM),
Nitsche (FEM) and SIPG (DG).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

ALPHA = 5.0
ORDER = 1
KINDS = ["conforming", "nitsche", "dg"]
# The solves compile a container each: one kind in the pipeline, all in the
# benchmark (benchmarks/slow_tests/.../pre_computation_containers.py).
SOLVE_KINDS = ["dg"]


def _zero(x):
    return scimba.xp.zeros(1)


def _one(x):
    return scimba.xp.array(1.0)


class _MeanSourceForm(LaplacianWeakForm):
    """``grad u . grad v = (1 + alpha mean(u)) v``, the mean pre-computed."""

    def __init__(self):
        super().__init__(dim=2)

    def linear_form(self, v):
        return (1.0 + ALPHA * self.pre_computed("mean")) * v


class _Frozen(AbstractPhysicalWeakModel):
    def __init__(self, sides, form=None):
        super().__init__(dim=2)
        self.add_weak_form("main", form or _MeanSourceForm())
        for side in sides:
            self.add_boundary_condition(side, Dirichlet(_zero))

    def pre_computation_without_diff(self, field, samples=None):
        return {"mean": scimba.xp.mean(field.dofsl)}


class _Differentiated(_Frozen):
    def pre_computation_without_diff(self, field, samples=None):
        return {}

    def pre_computation(self, field, samples=None):
        return {"mean": scimba.xp.mean(field.dofsl)}


def _container(kind, make_model, linearization="blocks"):
    """2 x 2 patches, ONE model object for all of them."""
    xs = np.linspace(0.0, 1.0, 3)
    nodes = np.array([[x, y] for x in xs for y in xs])
    cells = [[i * 3 + j, i * 3 + j + 1, (i + 1) * 3 + j, (i + 1) * 3 + j + 1]
             for i in range(2) for j in range(2)]  # fmt: skip
    macro = MacroMesh.from_lagrange(nodes, np.array(cells), order=1)
    block = BlockStructuredMesh(macro, 1, UnitSquareTensorized(dim=2, order=6))
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    all_sides = tuple(sorted({s for patch in sides for s in patch}))
    model = make_model(all_sides)
    scale = [[1.0 if s in patch else 0.0 for s in all_sides] for patch in sides]

    flux = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)
    if kind == "dg":
        schemes = [
            EllipticDGscheme(
                model,
                VariablesDG(basis=lagrange_basis(mesh, ORDER), nb_variables=1),
                flux,
                boundary_scale=scale[p],
                linearization=linearization,
            )
            for p, mesh in enumerate(block.meshes)
        ]
        return BlockStructuredDGscheme(block, schemes)
    schemes = [
        EllipticFEscheme(
            model,
            lagrange_space(mesh, ORDER),
            boundary_scale=scale[p],
            linearization=linearization,
        )
        for p, mesh in enumerate(block.meshes)
    ]
    if kind == "conforming":
        return ConformingBlockStructuredFEscheme(block, schemes)
    return BlockStructuredFEscheme(block, schemes, flux=flux)


def _dofs(container):
    """What the model sees at the stored solution: every patch's block, flat."""
    return np.asarray(container.variables.dofsl).reshape(-1)


_EXACT = {}


def exact_solution(kind):
    """The mean-dependent problem solved by hand from the plain Poisson solve."""
    if kind not in _EXACT:
        poisson = _container(
            kind, lambda sides: _Frozen(sides, LaplacianWeakForm(dim=2, f=_one))
        )
        w = _dofs(poisson.solve(tol=1e-12))
        mean = w.mean()
        _EXACT[kind] = (1.0 + ALPHA * mean / (1.0 - ALPHA * mean)) * w
    return _EXACT[kind]


@pytest.mark.parametrize("kind", SOLVE_KINDS)
def test_differentiated_hook_makes_newton_exact(kind):
    container, report = _container(kind, _Differentiated, "jvp").solve(
        tol=1e-12, max_iter_linear=400, return_report=True
    )
    # Affine in u, derivative of the whole-field mean included: one step. The
    # Krylov cap raised: at its default, Nitsche and DG stop short of 1e-12
    # (measured 63 and 86 Krylov iterations, 2 and 3 Newton steps).
    assert int(report.n_iter) == 1
    assert np.max(np.abs(_dofs(container) - exact_solution(kind))) < 1e-10


@pytest.mark.parametrize("kind", SOLVE_KINDS)
def test_frozen_hook_sees_every_patch(kind):
    container, report = _container(kind, _Frozen).solve(tol=1e-12, return_report=True)
    assert bool(report.converged) and int(report.n_iter) > 2
    # A patch-wise mean would solve another problem: the gap would be O(1).
    assert np.max(np.abs(_dofs(container) - exact_solution(kind))) < 1e-10


@pytest.mark.parametrize("kind", KINDS)
def test_blocks_refuse_the_differentiated_hook(kind):
    with pytest.raises(NotImplementedError, match="pre_computation"):
        _container(kind, _Differentiated).solve()
