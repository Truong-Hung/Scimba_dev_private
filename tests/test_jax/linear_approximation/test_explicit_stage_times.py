"""Stage data of explicit tableaux are read at the stage's own time.

The explicit Euler tableau is written ``A_exp = [[1]]``: its one stored row is
the final stage, ``u_{n+1}``, whose node is ``1``. It used to be given
``c_exp = [0]``, so the stage data (``dirichlet_factory(t_i)``, the weak form
built at ``t_i``) were read at ``t_n``: a one-step lag in the boundary datum,
invisible whenever ``g`` does not depend on time.

Manufactured solution ``u = (1 + x) t`` of ``du/dt - u_xx = 1 + x``: linear in
``x`` (a P1 FE space and a P1 DG space hold it exactly) and in ``t`` (explicit
Euler integrates it exactly), so any error left is the stage time of the
Dirichlet datum. Measured before the fix: 3.6e-3 on CG-FEM (the lag; DG
imposes the datum through the flux of the known slot, at ``t_n``, and was
right); after, rounding.
"""

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.time_discrete_collocation_scheme import (  # noqa: E501
    TimeDiscreteCollocationScheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianResidual
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_imex_euler_tableau,
)


def test_explicit_euler_stage_node_is_the_end_of_the_step():
    """Stage 1 of explicit Euler is ``u_{n+1}``: node 1, its RHS read at 0."""
    bt = build_explicit_euler_tableau()
    assert bt.n_stages == 1
    assert bt.compute_c_exp(1) == 1.0
    (term,), () = bt.stage_terms(1)
    weight, slot, c_idx = term
    assert (weight, slot) == (1.0, 0)
    assert bt.slot_node_exp(c_idx) == 0.0
    imex = build_imex_euler_tableau()
    assert imex.compute_c_exp(1) == 1.0 and imex.compute_c_imp(1) == 1.0


def _mesh(n_cells, quad_order=3):
    return Mesh(
        dim=1,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=1, order=quad_order),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _u_exact(t):
    return lambda x: scimba.xp.reshape((1.0 + x[..., 0]) * t, (1,))


def _source():
    return LaplacianWeakForm(dim=1, f=lambda x: 1.0 + x[..., 0])


def _galerkin_scheme(kind, dt, n_cells=4):
    mesh = _mesh(n_cells)
    local = local_lagrange_basis if kind == "fem" else local_taylor_basis
    basis = AnalyticBasis(
        nb_basis=2,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local(y, i, m, order=1, out_dim=1),
        basis_type="scalar",
    )
    common = dict(
        spatial_weak_form_factory=_source(),
        butcher_tableau=build_explicit_euler_tableau(),
        dt=dt,
        dirichlet_factory=_u_exact,
    )
    if kind == "fem":
        return TimeDiscreteFEscheme(
            variables=VariablesFE(basis=basis, nb_variables=1), **common
        )
    return TimeDiscreteDGscheme(
        variables=VariablesDG(basis=basis, nb_variables=1),
        flux=SIPGFlux(sigma=6.0),
        **common,
    )


def _max_error(variables, t):
    _, x_all = variables.mesh.evaluate_mesh_weights_points()
    u_h = np.asarray(variables.evaluate_quad(x_all)).reshape(-1)
    u_ex = np.asarray(scimba.vmap(scimba.vmap(_u_exact(t)))(x_all)).reshape(-1)
    return float(np.max(np.abs(u_h - u_ex)))


def _max_error_of(variables, exact):
    _, x_all = variables.mesh.evaluate_mesh_weights_points()
    u_h = np.asarray(variables.evaluate_quad(x_all)).reshape(-1)
    u_ex = np.asarray(scimba.vmap(scimba.vmap(exact))(x_all)).reshape(-1)
    return float(np.max(np.abs(u_h - u_ex)))


def test_collocation_explicit_euler_boundary_value_has_no_lag():
    """Kernel collocation: the boundary value at ``T`` is ``g(T)``, not ``g(T - dt)``.

    ``u = x + 10 t`` (``du/dt = 10``, ``u_xx = 0``); a lag would leave
    ``10 dt = 0.02`` at the boundary.
    """
    n_points = 12
    x_centers = scimba.xp.linspace(0.0, 1.0, n_points).reshape(-1, 1)
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=3.0 / (n_points - 1)),
        centers=x_centers,
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    domain = Segment1D(scimba.xp.array([[0.0, 1.0]]), is_main_domain=True)

    def exact(x, t):
        return scimba.xp.reshape(x[..., 0] + 10.0 * t, (1,))

    dt, nt = 2e-3, 5
    scheme = TimeDiscreteCollocationScheme(
        spatial_residual_factory=lambda t: LaplacianResidual(
            domain=domain, f_rhs=lambda x, mu: 10.0 + 0.0 * x[..., 0]
        ),
        variables=variables,
        collocation_points=x_centers,
        bc_collocation_points=scimba.xp.array([[0.0], [1.0]]),
        main_domain=domain,
        butcher_tableau=build_explicit_euler_tableau(),
        dt=dt,
        dirichlet_factory=lambda t: (lambda x, n, mu: exact(x, t)),
    )
    dofsl0 = scheme.initialize(lambda x, mu=None: x[..., 0] + 0.0)
    scheme.solve(dofsl0, t0=0.0, nt=nt, keep_history=False)
    t_end = nt * dt
    for xb in (0.0, 1.0):
        value = float(scheme.variables.evaluate(scimba.xp.array([[xb]])).reshape(-1)[0])
        # measured 2.6e-3 (kernel fit of the boundary row), 1.9e-2 with the lag
        assert abs(value - (xb + 10.0 * t_end)) < 7e-3, (xb, value)
