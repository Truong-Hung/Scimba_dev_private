"""Slow runs moved from tests/test_jax/linear_approximation/test_time_discrete_inverse.py (each took more than 10 s)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_time_discrete_inverse import (
    MLP,
    ApproximationSpace,
    SIPGFlux,
    TimeDiscreteDGscheme,
    TimeDiscreteFEscheme,
    VariablesDG,
    VariablesFE,
    _basis,
    _check,
    _ConstantDiffusion,
    _learned_mesh_basis,
    _LearnedDiffusion,
    _readings,
    auto_combine,
    auto_partition,
    local_lagrange_basis,
    local_taylor_basis,
    np,
    scimba,
    u0,
)

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    ExplicitTimeDiscreteDGscheme,
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.time_discrete.butcher_tableau import (
    build_implicit_euler_tableau,
    build_rk4_tableau,
)
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


@pytest.mark.parametrize("method", ["fem", "dg"])
def bench_the_discrete_time_adjoint_gives_the_autodiff_gradient(method):
    """``DiscreteTimeAdjoint``: reverse sweep written out, stage adjoints warm.

    Crank-Nicolson (two stages, one of them explicit for the FEM mass solve):
    the gradients agree to rounding (measured 2e-16 to 5e-16, direct solves).
    """
    from scimba_jax.time_discrete.butcher_tableau import build_crank_nicolson_tableau
    from scimba_jax.time_discrete.time_adjoint import (
        AutodiffTimeAdjoint,
        DiscreteTimeAdjoint,
    )

    if method == "fem":
        network = MLP(in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
        k = ApproximationSpace(
            {"x": 1},
            [(network, "scalar", None)],
            post_processing=lambda *a: scimba.nn.softplus(a[0]),
        )
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=_LearnedDiffusion(k),
            variables=VariablesFE(
                basis=_basis(6, 1, local_lagrange_basis), nb_variables=1
            ),
            butcher_tableau=build_crank_nicolson_tableau(),
            dt=0.01,
            dirichlet=lambda x: scimba.xp.zeros(1),
        )
    else:
        scheme = TimeDiscreteDGscheme(
            spatial_weak_form_factory=_ConstantDiffusion(np.log(0.8)),
            variables=VariablesDG(
                basis=_basis(6, 1, local_taylor_basis), nb_variables=1
            ),
            flux=SIPGFlux(sigma=6.0, h=None),
            butcher_tableau=build_crank_nicolson_tableau(),
            dt=0.01,
            dirichlet=lambda x: scimba.xp.zeros(1),
        )
    start = scheme.initialize(u0)

    def gradient(adjoint):
        scheme.time_adjoint = adjoint
        active, frozen = auto_partition(scheme)
        theta, unravel = scimba.ravel(active)

        def f(t):
            moved = auto_combine(unravel(t), frozen)
            _, history = moved.solve(start, t0=0.0, nt=8, no_tqdm=True)
            return scimba.xp.sum(_readings(moved.variables, history) ** 2)

        return np.asarray(scimba.jit(scimba.grad(f))(theta))

    reference = gradient(AutodiffTimeAdjoint())
    discrete = gradient(DiscreteTimeAdjoint())
    np.testing.assert_allclose(discrete, reference, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("kind", ["dg_explicit", "dg_implicit", "fem"])
def bench_grad_through_a_learned_geometry(kind):
    """The mass depends on the mapping: a cache built once would go stale.

    The domain is ``[0, a]``; ``a`` is the only active parameter.
    """
    if kind == "fem":
        variables = VariablesFE(
            basis=_learned_mesh_basis(6, 1, local_lagrange_basis), nb_variables=1
        )
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=_ConstantDiffusion(np.log(0.8)),
            variables=variables,
            butcher_tableau=build_implicit_euler_tableau(),
            dt=0.01,
            dirichlet=lambda x: scimba.xp.zeros(1),
        )
    else:
        variables = VariablesDG(
            basis=_learned_mesh_basis(6, 1, local_taylor_basis), nb_variables=1
        )
        explicit = kind == "dg_explicit"
        cls = ExplicitTimeDiscreteDGscheme if explicit else TimeDiscreteDGscheme
        scheme = cls(
            spatial_weak_form_factory=_ConstantDiffusion(np.log(0.8)),
            variables=variables,
            flux=SIPGFlux(sigma=6.0, h=None),
            butcher_tableau=build_rk4_tableau()
            if explicit
            else build_implicit_euler_tableau(),
            dt=1e-3 if explicit else 0.01,
            dirichlet=lambda x: scimba.xp.zeros(1),
        )
    # only the geometry learns here: freeze the diffusivity
    scheme.spatial_weak_form_factory.value.log_k = trainable(
        scheme.spatial_weak_form_factory.value.log_k, False
    )
    start = scheme.initialize(u0)

    def objective(scheme) -> NDARRAY_TYPE:
        _, history = scheme.solve(start, t0=0.0, nt=8, no_tqdm=True)
        return scimba.xp.sum(_readings(scheme.variables, history) ** 2)

    assert _check(objective, scheme) == 1
