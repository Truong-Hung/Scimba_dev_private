"""The CG-FEM time loop on a conforming multi-patch container.

``TimeDiscreteFEschemeContainer`` solves each Runge-Kutta stage with a
``ConformingBlockStructuredFEscheme``; the known stages are global DOF vectors
read on each patch as ``E_p g``. Two C^0 Lagrange patches carry exactly the Q2
space of one ``4 x 2`` mesh, so the container's trajectory must be the
single-mesh one to round-off (the sharp test: a wrong gather of a known field
shows at once). A C^1 spline container has no single-mesh twin: it is checked
by convergence on a manufactured solution. Then the gradient through a few
steps and a ``vmap`` over a coefficient.
"""

import logging

import jax
import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
    TimeDiscreteFEschemeContainer,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.time_discrete.butcher_tableau import (
    build_pareschi_russo_tableau,
)
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

jax.config.update("jax_enable_x64", True)


class _CompileCounter(logging.Handler):
    """Counts the ``Compiling ...`` records of the pxla logger."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def emit(self, record):
        if record.getMessage().startswith("Compiling "):
            self.n += 1


xp = scimba.xp
N, ORDER = 2, 2
QUAD = UnitSquareTensorized(dim=2, order=2 * ORDER + 2)
# shared objects: they live in the aux_data (one group for both patches)
_LAMBDAS = (
    lambda y, i, m: local_lagrange_basis(y, i, m, order=ORDER, out_dim=1),
    lambda y, i, m: local_lagrange_basis_by_logical(y, i, m, order=ORDER, out_dim=1),
)
_LOCAL_BASES = (
    LocalBasis(local_lagrange_basis, order=ORDER, out_dim=1),
    LocalBasis(local_lagrange_basis_by_logical, order=ORDER, out_dim=1),
)
POINTS = xp.asarray(np.random.default_rng(0).uniform(0.02, 0.98, (40, 2)))


def _zero(x):
    return xp.zeros(1)


def _source(x):
    return xp.array([1.0 + x[0] * x[1]])


def _u0(x):
    return xp.sin(np.pi * x[0:1]) * xp.sin(np.pi * x[1:2]) + 0.3 * x[0:1]


def _datum(t):
    return lambda x: (0.3 + t) * x[0:1]


_FORM = LaplacianWeakForm(dim=2, f=_source)
_SQUARE = MacroMesh.from_lagrange(
    np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float),
    np.array([[0, 3, 1, 4], [1, 4, 2, 5]]),
    1,
)
_SIDES = [physical_boundary_sides(_SQUARE, p) for p in range(_SQUARE.n_cells)]
_EVERY = tuple(sorted({s for patch in _SIDES for s in patch}))
_SCALES = [[1.0 if s in _SIDES[p] else 0.0 for s in _EVERY] for p in range(2)]


def _model(form):
    """Dirichlet on every physical side; ``boundary_scale`` releases interfaces."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", form)
    for side in _EVERY:
        model.add_boundary_condition(side, Dirichlet(_zero))
    return model


_MODEL = _model(_FORM)


def _basis(mesh, local):
    return AnalyticBasis(
        nb_basis=(ORDER + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=local[0],
        local_basis_by_logical=local[1],
    )


def _lagrange_container(local=_LAMBDAS, model=_MODEL):
    block = BlockStructuredMesh(_SQUARE, N, QUAD)
    schemes = [
        EllipticFEscheme(
            model,
            VariablesFE(basis=_basis(mesh, local), nb_variables=1),
            boundary_scale=scale,
        )
        for mesh, scale in zip(block.meshes, _SCALES)
    ]
    return ConformingBlockStructuredFEscheme(block, schemes)


def _single_space(local):
    mesh = Mesh(
        dim=2,
        n_cells=(2 * N, N),
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return VariablesFE(basis=_basis(mesh, local), nb_variables=1)


def _container_values(container, dofs, points=POINTS):
    container.store(dofs)
    return np.asarray(container.variables.evaluate(points))


@pytest.fixture
def _factorised(monkeypatch):
    """The sum-factorised operator at every cell size (small Q2 cells here)."""
    monkeypatch.setattr(sf, "POINTS_DENSE_RATIO", 0.0)
    fast_assembly._SUMFACT_PLANS.clear()
    yield
    fast_assembly._SUMFACT_PLANS.clear()


def _matches_the_single_mesh(tableau, dt, local):
    """Both loops, three steps; the largest pointwise gap, and the container."""
    kwargs = dict(solver=NewtonKrylov(tol=1e-13), dirichlet_factory=_datum)
    single = TimeDiscreteFEscheme(_FORM, _single_space(local), tableau, dt, **kwargs)
    container = _lagrange_container(local)
    scheme = TimeDiscreteFEschemeContainer(_FORM, container, tableau, dt, **kwargs)
    start_s, start_c = single.initialize(_u0), scheme.initialize(_u0)
    end_s, _ = single.solve(start_s, 0.0, 3, no_tqdm=True)
    end_c, _ = scheme.solve(start_c, 0.0, 3, no_tqdm=True)
    single.variables.dofsl = end_s
    gap = np.abs(
        np.asarray(single.variables.evaluate(POINTS))
        - _container_values(container, end_c)
    ).max()
    return gap, scheme, container, end_c


# ── C^1 splines: convergence on a manufactured heat solution ────────────────


def _exact(x, t):
    return np.exp(-2 * np.pi**2 * t) * np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])


def _sine(x):
    return xp.sin(np.pi * x[0:1]) * xp.sin(np.pi * x[1:2])


_HEAT = LaplacianWeakForm(dim=2, f=_zero)
_HEAT_MODEL = _model(_HEAT)


def _c1_error(n, nt, final=0.04):
    block = g1._block(_SQUARE, n, 4)
    spaces, _, extraction, _ = g1._glued(block, "bs", 1)
    schemes = [
        EllipticFEscheme(_HEAT_MODEL, v, boundary_scale=scale)
        for v, scale in zip(spaces, _SCALES)
    ]
    container = ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)
    assert not container.extraction.is_permutation  # weighted rows: C^1
    scheme = TimeDiscreteFEschemeContainer(
        _HEAT,
        container,
        build_pareschi_russo_tableau(),
        final / nt,
        solver=NewtonKrylov(tol=1e-12),
    )
    end, _ = scheme.solve(scheme.initialize(_sine), 0.0, nt, no_tqdm=True)
    values = _container_values(container, end)[:, 0]
    return np.abs(values - _exact(np.asarray(POINTS), final)).max()


# ── Gradient and vmap over a coefficient ────────────────────────────────────


class _Diffusion(AbstractWeakForm):
    """``k grad u . grad v``, ``k = exp(log_k)`` learned."""

    log_k: NDARRAY_TYPE = trainable(True)

    def __init__(self, log_k):
        super().__init__(dim=2)
        self.log_k = xp.asarray(log_k)

    def bilinear_form(self, u, v):
        return xp.exp(self.log_k) * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v * 0.0


_DIFFUSION_MODEL = _model(_Diffusion(0.0))


def _diffusion_scheme():
    container = _lagrange_container(model=_DIFFUSION_MODEL)
    return TimeDiscreteFEschemeContainer(
        _Diffusion(np.log(0.8)),
        container,
        build_pareschi_russo_tableau(),
        0.01,
        dirichlet=_zero,
        solver=NewtonKrylov(tol=1e-13),
    )


def test_grad_through_the_container_time_loop():
    """One active real (``log_k``, held once), the gradient a central difference."""
    scheme = _diffusion_scheme()
    start = scheme.initialize(_sine)

    def objective(scheme):
        end, _ = scheme.solve(start, 0.0, 3, no_tqdm=True, keep_history=False)
        return xp.sum(end**2)

    active, frozen = auto_partition(scheme)
    theta, unravel = scimba.ravel(active)
    assert theta.shape == (1,)

    def f(t):
        return objective(auto_combine(unravel(t), frozen))

    grad = scimba.jit(scimba.grad(f))(theta)
    eps = 1e-5
    fd = (f(theta + eps) - f(theta - eps)) / (2 * eps)
    # measured equal to 11 digits (6e-12 relative)
    np.testing.assert_allclose(float(grad[0]), float(fd[()]), rtol=1e-6)
