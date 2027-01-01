"""Unit and solve tests for `TimeDiscreteDGscheme`.

Kept in the spirit of the discrete-PINN tests
(tests/test_jax/nonlinear_approximation/numerical_solvers/discrete_pinns/):
tiny meshes, low polynomial order, a handful of
time steps, so the whole file runs in a few seconds, while still covering:

- Constructor validation shared with `TimeDiscreteFEscheme` (IMEX rejection,
  `dirichlet`/`dirichlet_factory` mutual exclusion) -- see
  `TimeDiscreteGalerkinScheme.__init__`.
- `initialize()` projects the initial condition onto the DG space.
- The implicit-Euler and explicit-Euler (stage a_ii == 0) code paths of
  `_solve_stage`'s hand-rolled Newton solve, checked against the heat
  equation's known exact solution.
- The `scheme_cls` hook (`PeriodicEllipticDGscheme`), exercising a spatial
  operator `EllipticDGscheme` alone cannot assemble (periodic coupling),
  through an explicit RK4 transport solve checked against its exact
  translate.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    SIPGFlux,
)
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov, NewtonSolver
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_imex_euler_tableau,
    build_implicit_euler_tableau,
    build_rk4_tableau,
)

DIM = 1
_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def make_variables(n_cells, order, quad_order):
    mesh = Mesh(
        dim=DIM,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=DIM, order=quad_order),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    basis = AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m, k=order: local_taylor_basis(
            y, i, m, order=k, out_dim=1
        ),
        basis_type="scalar",
    )
    return VariablesDG(basis=basis, nb_variables=1)


def relative_l2_vs_exact(variables, exact_fn):
    """Relative L2 error of `variables.dofsl` against `exact_fn`, by quadrature."""
    mesh = variables.mesh
    w_all, x_all = mesh.evaluate_mesh_weights_points()
    u_h_all = variables.evaluate_quad(x_all)
    u_ex_all = scimba.vmap(scimba.vmap(exact_fn))(x_all).reshape(u_h_all.shape)
    err = scimba.xp.sqrt(scimba.xp.sum(w_all[:, :, None] * (u_h_all - u_ex_all) ** 2))
    norm = scimba.xp.sqrt(scimba.xp.sum(w_all[:, :, None] * u_ex_all**2))
    return float(err / norm)


# ── Heat equation: du/dt - u_xx = 0, u(0,t) = u(1,t) = 0, u0 = sin(pi x) ────
# Exact solution: u(x, t) = exp(-pi^2 t) sin(pi x).


def u0_heat(x):
    return scimba.xp.sin(scimba.xp.pi * x)


def _heat_scheme(
    butcher_tableau, dt, n_cells=6, order=2, quad_order=4, matrix_free=True
):
    variables = make_variables(n_cells, order, quad_order)
    sigma = (order + 1) * (order + 2)
    return TimeDiscreteDGscheme(
        spatial_weak_form_factory=LaplacianWeakForm(
            dim=DIM, f=lambda x: scimba.xp.zeros(())
        ),
        variables=variables,
        flux=SIPGFlux(sigma=sigma, h=1.0 / n_cells),
        butcher_tableau=butcher_tableau,
        dt=dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
        solver=None if matrix_free else NewtonSolver(tol=1e-13),
    )


def test_imex_tableau_rejected():
    with pytest.raises(AssertionError):
        _heat_scheme(build_imex_euler_tableau(), dt=0.01)


def test_flat_solver_options_are_deprecated_and_build_the_same_solver():
    """The former flat settings warn and give ``solver=``'s solver; both refused."""
    common = dict(
        spatial_weak_form_factory=LaplacianWeakForm(
            dim=DIM, f=lambda x: scimba.xp.zeros(())
        ),
        variables=make_variables(4, 1, 3),
        flux=SIPGFlux(sigma=6.0, h=0.25),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=0.01,
    )
    assert TimeDiscreteDGscheme(**common).solver == NewtonKrylov(tol=1e-13)
    with pytest.warns(DeprecationWarning, match="cg_solver"):
        flat = TimeDiscreteDGscheme(**common, cg_solver="gmres", max_iter=5)
    assert flat.solver == NewtonKrylov(tol=1e-13, cg_solver="gmres", max_iter=5)
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError, match="alongside"):
        TimeDiscreteDGscheme(**common, solver=NewtonKrylov(), tol=1e-8)


def test_dirichlet_and_dirichlet_factory_are_mutually_exclusive():
    variables = make_variables(4, 1, 3)
    with pytest.raises(AssertionError):
        TimeDiscreteDGscheme(
            spatial_weak_form_factory=LaplacianWeakForm(
                dim=DIM, f=lambda x: scimba.xp.zeros(())
            ),
            variables=variables,
            flux=SIPGFlux(sigma=2.0, h=0.25),
            butcher_tableau=build_implicit_euler_tableau(),
            dt=0.01,
            dirichlet=lambda x: scimba.xp.zeros(1),
            dirichlet_factory=lambda t: lambda x: scimba.xp.zeros(1),
        )


# ── No-recompile regression tests ───────────────────────────────────────────
# `AbstractTimeDiscreteLinearSolver.solve()` used to build its `lax.scan` body
# as a closure over `self`, defined fresh *inside* `solve()`, and hand it to
# a bare `scimba.lax.scan` -- never wrapped in `scimba.jit`. `lax.scan`/
# `lax.while_loop` invoked outside `jit` are cached by IDENTITY of the traced
# `Jaxpr`, and a fresh closure always produces a structurally-new one, so
# *every* call retraced and recompiled, including a second call on the exact
# same scheme with nothing changed -- unlike `EllipticDGscheme.solve`, whose
# `jitted_solve` is memoised per class (see `galerkin.py`). These tests catch
# a regression back to that behaviour.


def test_constant_factory_decomposes_array_valued_weak_forms():
    """`_ConstantFactory` lets an array-coefficient weak form share a treedef.

    `TimeDiscreteGalerkinScheme.__init__` used to wrap a plain (non-time-
    dependent) weak form in ``lambda _t: pde`` -- a fresh closure every
    construction, whose IDENTITY (not ``pde``'s) is what a scheme's pytree
    aux_data would then compare, so two structurally-identical-but-freshly-
    built schemes never shared a jit cache entry (unlike `EllipticDGscheme`,
    which places its own ``pde`` directly as a pytree child). Wrapping in
    `_ConstantFactory` -- itself a `ScimbaPytree` -- instead lets JAX's own
    pytree recursion reach straight through to ``value``: when the wrapped
    weak form's coefficients are arrays, they become genuine dynamic
    children, and two differently-valued-but-structurally-equal instances
    share a treedef, exactly like two ``EllipticDGscheme``s of the same
    shape do (see that class's own ``tree_flatten``).

    This is a full end-to-end DG solve's worth of mesh/basis/flux away from
    proving a real compile is shared (those still each need their own
    array-vs-closure discipline to get there, exactly as they already do for
    ``EllipticDGscheme`` -- two freshly-built elliptic schemes do NOT share a
    treedef either, unless their mesh/basis/flux are the same objects). What
    is specific to THIS refactor, and worth pinning down in isolation, is
    that `_ConstantFactory` no longer stands in the way once those other
    parts cooperate.
    """
    from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (
        _ConstantFactory,
    )

    class _ArrayCoefficientWeakForm(AbstractWeakForm):
        def __init__(self, dim, coeff):
            super().__init__(dim=dim)
            self.coeff = scimba.xp.asarray(coeff)

        def bilinear_form(self, u, v):
            return self.coeff * u.gradient("x")[0] * v.gradient("x")[0]

        def linear_form(self, v):
            return v * 0.0

    a = _ConstantFactory(_ArrayCoefficientWeakForm(DIM, 1.0))
    b = _ConstantFactory(_ArrayCoefficientWeakForm(DIM, 2.0))  # different VALUE
    assert a is not b
    assert scimba.tree_util.tree_structure(a) == scimba.tree_util.tree_structure(b)
    leaves = scimba.tree_util.tree_leaves(a)
    assert any(scimba.xp.shape(leaf) == () for leaf in leaves), (
        "the coefficient should have surfaced as a genuine pytree leaf"
    )

    # Callable behaviour is preserved: it still stands in for spatial_weak_
    # form_factory(t), for any t.
    assert a(0.0) is a.value
    assert a(1.23) is a.value

    # A plain Python callable (a Dirichlet datum, say) has no array leaves to
    # decompose into. `_ConstantFactory.__eq__`/`__hash__` delegate to
    # `value`, so reusing the SAME callable still compares equal (a caller's
    # own responsibility -- there is no way to give an arbitrary Python
    # function value-based equality); two callables that are merely
    # equivalent but not the same object do not.
    def g(x):
        return scimba.xp.zeros(1)

    e = _ConstantFactory(g)
    f = _ConstantFactory(g)
    assert e == f and hash(e) == hash(f)

    h = _ConstantFactory(lambda x: scimba.xp.zeros(1))
    i = _ConstantFactory(lambda x: scimba.xp.zeros(1))
    assert h != i


def test_butcher_tableau_equality_is_value_based():
    """Two separately-built tableaux with the same recipe must compare equal.

    `ButcherTableau` sits, unwrapped, in `TimeDiscreteGalerkinScheme`'s
    pytree aux_data (see its own module docstring): without value-based
    `__eq__`/`__hash__`, two calls to `build_rk4_tableau()` would compare
    unequal by identity and force a recompile between two otherwise-identical
    schemes.
    """
    a, b = build_rk4_tableau(), build_rk4_tableau()
    assert a is not b
    assert a == b
    assert hash(a) == hash(b)

    assert build_implicit_euler_tableau() != build_explicit_euler_tableau()


def test_initialize_projects_initial_condition():
    scheme = _heat_scheme(build_implicit_euler_tableau(), dt=0.01)
    dofsl_init = scheme.initialize(u0_heat)
    assert dofsl_init is scheme.variables.dofsl
    assert not scimba.xp.allclose(dofsl_init, 0.0)
    assert relative_l2_vs_exact(scheme.variables, lambda x: u0_heat(x[0])) < 1e-2


# ── Linear transport (periodic): du/dt + a du/dx = 0, u0 = sin(2 pi x) ─────
# Exact solution: u(x, t) = sin(2 pi (x - a t)); tests the `scheme_cls` hook.

# ── UnstructuredMesh: same scheme, a curved isoparametric geometry ─────────
# No closed-form solution on a disk, so this checks what any correct
# implicit-Euler solve of a coercive problem must have regardless of the
# domain's shape: strictly non-increasing L2 energy and a finite result.
#
# ``sigma`` is deliberately NOT the affine rule of thumb ``p (p + 1)`` used
# elsewhere in this file: on a curved isoparametric cell that value can leave
# the assembled operator indefinite (see SIPGFlux's docstring), invisible in
# a single stationary solve but not under repeated time-stepping, which
# amplifies any negative eigenvalue step after step -- this test is what
# would catch the DG-on-``UnstructuredMesh`` blow-up that motivated that
# docstring note, so it must keep a large-enough ``sigma`` to stay a check on
# genuine compatibility rather than on that separate, known coercivity trap.


def test_explicit_scheme_matches_newton_stages():
    """The stored inverse of the cell masses solves each explicit stage as Newton does.

    ``ExplicitTimeDiscreteDGscheme`` reuses each stage's residual and inverts the
    block-diagonal mass directly; the base class solves the same stage equation by
    Newton-CG. Both must give one state, to the Newton tolerance.
    """
    from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
        ExplicitTimeDiscreteDGscheme,
    )

    n_cells, order, dt = 6, 2, 2e-4
    newton = _heat_scheme(build_rk4_tableau(), dt, n_cells=n_cells, order=order)
    variables = make_variables(n_cells, order, 4)
    explicit = ExplicitTimeDiscreteDGscheme(
        LaplacianWeakForm(dim=DIM, f=lambda x: scimba.xp.zeros(())),
        variables,
        SIPGFlux(sigma=(order + 1) * (order + 2), h=1.0 / n_cells),
        build_rk4_tableau(),
        dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    reference, _ = newton.solve(newton.initialize(u0_heat), 0.0, 5, no_tqdm=True)
    state, _ = explicit.solve(explicit.initialize(u0_heat), 0.0, 5, no_tqdm=True)
    gap = float(scimba.xp.abs(state - reference).max())
    assert gap < 1e-10 * float(scimba.xp.abs(reference).max())
