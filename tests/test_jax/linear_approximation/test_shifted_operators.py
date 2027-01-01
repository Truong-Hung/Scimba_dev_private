"""One API for ``A + sigma M`` (``solvers/shifted.py``), whatever the discretisation.

Small checks only (the iteration counts against ``h`` and ``omega`` on JET are
in the plasma benchopt family ``spline_shifted_flux``):

* Lagrange Q1 Helmholtz: ``solve_shifted`` with the CSL factory is the old
  ``shifted_laplacian_solver`` (same iterations, same solution);
* spline H(curl) / H(div) on a curved patch: the lifting holds the
  commuting projection's boundary values, the manufactured shifted problem
  (``grad phi + curl psi``, both parts of the operator) converges with the
  ASP on the positive part, and a second ``omega`` compiles nothing.

The Nedelec shifted Maxwell case (the API against the old
``LinearKrylov(preconditioner=MG)`` path) is in ``test_multigrid_maxwell.py``.
"""

import contextlib
import logging

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import (
    csl_multigrid,
    pencil,
    shifted_laplacian_solver,
    solve_shifted,
    spline_asp_factory,
)
from scimba_jax.linear_approximation.solvers.shifted import system_of
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (
    HodgeWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Sommerfeld

jax.config.update("jax_enable_x64", True)
xp = scimba.xp


# -- Lagrange H1: the CSL factory is the old solver ----------------------------------

K, N = 10.0, 16
SIDES = ("west", "east", "south", "north")


def _identity(x):
    return x


def _source(x):
    bump = xp.exp(-xp.sum((x - xp.array([0.5, 0.3])) ** 2) / 0.005)
    return xp.array([bump, 0.0])


def _helmholtz(n_cells, shift=0.0):
    mesh = Mesh(
        dim=2,
        n_cells=tuple(n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", HelmholtzWeakForm(2, K**2, _source, kappa_im=shift))
    for side in SIDES:
        model.add_boundary_condition(side, Sommerfeld(K))
    space = lagrange_space(mesh, 1, 2, basis_type="vec", by_logical=False)
    return EllipticFEscheme(model, space)


def test_the_csl_factory_is_the_old_shifted_laplacian_solver():
    """BiCGSTAB + the CSL two-level V-cycle at ``eps = 2 k``: same its, same field."""
    tol = 1e-9
    scheme = _helmholtz((N, N))
    old = shifted_laplacian_solver(_helmholtz, (N, N), 2 * K, tol=tol)
    dofs_old, report = EllipticFEscheme.solve_pure(scheme, solver=old)
    u, mine = solve_shifted(
        lambda sigma: _helmholtz((N, N)),
        -(K**2),
        csl_multigrid(_helmholtz, (N, N)),
        eps=2 * K,
        krylov="bicgstab",
        # the old tolerance is absolute
        tol=tol / float(xp.linalg.norm(system_of(scheme).rhs)),
    )
    ref = np.asarray(dofs_old).reshape(-1)
    assert np.linalg.norm(np.asarray(u) - ref) <= 1e-6 * np.linalg.norm(ref)
    assert abs(int(mine.n_iter) - int(report.n_linear)) <= 1, (
        int(mine.n_iter),
        int(report.n_linear),
    )


# -- splines: lifting, manufactured shifted problem, a second omega ------------------


def _curved(p, params):
    return xp.stack(
        [p[0] + 0.2 * p[1] * p[1] + 0.3 * p[0] * p[1], p[1] + 0.1 * xp.sin(3 * p[0])]
    )


def _layout(n):
    macro = MacroMesh.from_segments([FunctionQuadMapping(_curved, np.zeros(1))], [])
    g = np.linspace(0.0, 1.0, n + 1)
    return BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=5), breaks=[(g, g)]
    )


def _phi(x):
    return scimba.xp.sin(2 * x[0]) * scimba.xp.cos(1.5 * x[1])


def _psi(x):
    return scimba.xp.cos(1.3 * x[0] + 0.4) * scimba.xp.sin(1.7 * x[1] + 0.2)


def _exact(x):
    """``grad phi + curl psi``: a gradient and a divergence-free part."""
    g, h = scimba.grad(_phi)(x), scimba.grad(_psi)(x)
    return g + scimba.xp.array([h[1], -h[0]])


_VECTOR = scimba.jit(scimba.vmap(_exact))


def _exact_points(x):
    return np.asarray(_VECTOR(scimba.xp.asarray(x)))


def _problem(kind, omega2):
    """The stiffness with the source of ``u*`` at ``omega2``, the mass, the sequence."""

    def derivative(x):
        jac = scimba.jacfwd(_exact)(x)
        return jac[1, 0] - jac[0, 1] if kind == "hcurl" else jac[0, 0] + jac[1, 1]

    def source(x):
        g = scimba.grad(derivative)(x)
        adjoint = scimba.xp.array([g[1], -g[0]]) if kind == "hcurl" else -g
        return adjoint - omega2 * _exact(x)

    seq = SplineDeRham(_layout(4), 2)
    stiffness = seq.container(
        kind, HodgeWeakForm(2, kind, alpha=1.0, tau=None, f=source), essential=False
    )
    mass = seq.container(
        kind, HodgeWeakForm(2, kind, alpha=None, tau=1.0), essential=False
    )
    return seq, stiffness, mass


@contextlib.contextmanager
def _compiles():
    names = []

    class _Handler(logging.Handler):
        def emit(self, record):
            if "Compiling" in record.getMessage():
                names.append(record.getMessage())

    handler, logger = _Handler(), logging.getLogger("jax")
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(handler)
    try:
        yield names
    finally:
        logger.removeHandler(handler)
        jax.config.update("jax_log_compiles", previous)


@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def test_the_spline_shifted_problem_with_lifted_data(kind):
    """Curved patch, p = 2, n = 4, ``omega^2 = 5``: MINRES + ASP on the positive part.

    The lifting's held values are the commuting projection's; the solve meets
    its tolerance in a bounded count (measured 16 at n = 4, 8, 16: flat), the
    L2 error is the spline's (measured 1.5e-2 at n = 4, rate 2.1); a second
    ``omega^2`` (the same pencil, the cycles shared) compiles no program.
    """
    omega2 = 5.0
    seq, stiffness, mass = _problem(kind, omega2)
    lifting = seq.boundary_lifting(kind, _exact_points)
    held = seq.boundary_dofs(kind)
    np.testing.assert_allclose(
        np.asarray(lifting.lift)[held], seq.projection(kind, _exact_points)[held]
    )
    problem = pencil(stiffness, mass, lifting)
    factory = spline_asp_factory(_layout, 2, kind, 4, 2)
    u, report = solve_shifted(problem, -omega2, factory)
    assert float(report.residual) < 1e-8 and int(report.n_iter) <= 25
    from scimba_jax.linear_approximation.error_analysis import l2_error

    stiffness._store_dofs(u)

    def exact(x):
        x = scimba.xp.asarray(x)
        return _VECTOR(x.reshape(-1, 2)).reshape(x.shape[:-1] + (2,))

    assert float(l2_error(stiffness, exact, True)) < 3e-2
    with _compiles() as names:
        _, again = solve_shifted(problem, -2 * omega2, factory)
    assert float(again.residual) < 1e-8
    assert not names, names


def _c2(x):
    return scimba.xp.reshape(
        1.0 + 99.0 * scimba.xp.exp(-8 * scimba.xp.sum((x - 0.5) ** 2)), (1,)
    )


def test_galbrun_with_a_coefficient_field_in_the_auxiliary_cycle():
    """``-grad(c^2 div u) - omega^2 u``, ``c^2`` from 1 to 100 (curved patch, n = 4).

    The vector auxiliary cycle weighted by ``c^2(x)`` itself
    (``spline_asp_factory(alpha=field)``): measured 13 / 14 / 16 MINRES
    iterations at n = 4 / 8 / 16, against 16 / 20 / 27 with the mean of ``c^2``.
    """
    omega2 = 5.0

    def div(x):
        jac = scimba.jacfwd(_exact)(x)
        return jac[0, 0] + jac[1, 1]

    def source(x):
        return -scimba.grad(lambda y: _c2(y)[0] * div(y))(x) - omega2 * _exact(x)

    seq = SplineDeRham(_layout(4), 2)
    stiffness = seq.container(
        "hdiv", HodgeWeakForm(2, "hdiv", alpha=_c2, tau=None, f=source), essential=False
    )
    mass = seq.container(
        "hdiv", HodgeWeakForm(2, "hdiv", alpha=None, tau=1.0), essential=False
    )
    problem = pencil(stiffness, mass, seq.boundary_lifting("hdiv", _exact_points))
    factory = spline_asp_factory(_layout, 2, "hdiv", 4, 2, alpha=_c2)
    _, report = solve_shifted(problem, -omega2, factory)
    assert float(report.residual) < 1e-8 and int(report.n_iter) <= 15
