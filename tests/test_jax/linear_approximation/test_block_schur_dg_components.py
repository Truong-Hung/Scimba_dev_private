"""Block Schur preconditioning of a one-space DG system, by components.

A two-component reaction-diffusion system in one broken space (the layout of the
shallow water state ``(h, q)`` on the sphere): the component layout must read the
same Jacobian as the scheme, and a block sweep handed to the implicit DG time
scheme through ``solver=NewtonKrylov(...)`` must leave the solution unchanged.
"""

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    CellBlockJacobiInverse,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

N_CELLS, ORDER, COUPLING = 5, 2, 3.0


class _CoupledDiffusion(LaplacianWeakForm):
    """``-u_xx + c v`` and ``-v_xx - c u``: two components coupled cell-wise."""

    def bilinear_form(self, u, v):
        u0, u1 = u.components()
        v0, v1 = v.components()
        rows = [
            u0.gradient("x").dot(v0.gradient("x")) + COUPLING * u1 * v0,
            u1.gradient("x").dot(v1.gradient("x")) - COUPLING * u0 * v1,
        ]
        return ParamVecFunction.cat(rows)

    def linear_form(self, v):
        return v * 0.0


def _variables():
    mesh = Mesh(
        dim=1,
        n_cells=[N_CELLS],
        ref_quad=UnitSquareTensorized(dim=1, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    basis = AnalyticBasis(
        nb_basis=ORDER + 1,
        out_dim=2,
        mesh=mesh,
        local_basis=lambda y, i, m, k=ORDER: local_taylor_basis(
            y, i, m, order=k, out_dim=2
        ),
        basis_type="vec",
    )
    return VariablesDG(basis=basis, nb_variables=2)


def _flux():
    return SIPGFlux(sigma=(ORDER + 1) * (ORDER + 2), h=1.0 / N_CELLS)


def _solve(preconditioner):
    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=_CoupledDiffusion(dim=1),
        variables=_variables(),
        flux=_flux(),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=0.05,
        dirichlet=lambda x: scimba.xp.zeros(2),
        solver=NewtonKrylov(
            cg_solver="bicgstab",
            max_iter=5,
            tol=1e-11,
            max_iter_linear=200,
            preconditioner=preconditioner,
        ),
    )
    initial = scheme.initialize(
        lambda x: scimba.xp.stack(
            [scimba.xp.sin(scimba.xp.pi * x[0]), x[0] * (1.0 - x[0])]
        )
    )
    final, _ = scheme.solve(initial, t0=0.0, nt=3, keep_history=False, no_tqdm=True)
    return final


class _CountedInverse(CellBlockJacobiInverse):
    """Counts the traces of ``apply``: the sweep must be reached."""

    traces = 0

    def relinearised(self, dofsl, blocks=None, scheme=None):
        inverse = super().relinearised(dofsl, blocks, scheme)
        return _CountedInverse(inverse.component, inverse.inverse_blocks)

    def apply(self, r):
        _CountedInverse.traces += 1
        return super().apply(r)


def test_block_sweep_through_the_dg_time_scheme_keeps_the_solution():
    plain = _solve(None)
    sweep = BlockSchurPreconditioner(
        sweep=[0, 1],
        inverses={0: _CountedInverse(0), 1: _CountedInverse(1)},
    )
    preconditioned = _solve(sweep)
    assert _CountedInverse.traces > 0
    assert scimba.xp.all(scimba.xp.isfinite(preconditioned))
    assert scimba.xp.max(scimba.xp.abs(preconditioned - plain)) < 1e-9
