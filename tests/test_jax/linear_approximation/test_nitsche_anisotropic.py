"""Nitsche with an anisotropic diffusion: conormal terms, penalty scaled by ``|A|``.

``-div(A grad u) = f`` with a constant SPD ``A`` (off-diagonal coupling),
``u = g`` on the whole boundary imposed by Nitsche. The consistent terms are
``(A grad u) . n``; with ``grad u . n`` (the former form, right for ``A = I``
only) the discrete problem is not consistent and the error stalls. Q1 must
converge at order 2 in L2.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Nitsche

A = ((3.0, 1.0), (1.0, 0.5))  # SPD, anisotropic, coupled
PI = np.pi


def _diffusion(x):
    return scimba.xp.asarray(A) + 0.0 * x[0]


def _u(x):
    return scimba.xp.reshape(
        scimba.xp.sin(PI * x[0]) * scimba.xp.cos(PI * x[1]) + x[0] * x[1], (1,)
    )


def _f(x):
    """``-div(A grad u)`` of ``_u``, from the closed-form Hessian."""
    s0, c0 = scimba.xp.sin(PI * x[0]), scimba.xp.cos(PI * x[0])
    s1, c1 = scimba.xp.sin(PI * x[1]), scimba.xp.cos(PI * x[1])
    u_xx = -(PI**2) * s0 * c1
    u_yy = -(PI**2) * s0 * c1
    u_xy = -(PI**2) * c0 * s1 + 1.0
    return -(A[0][0] * u_xx + 2.0 * A[0][1] * u_xy + A[1][1] * u_yy)


def _error(n):
    mesh = Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    space = lagrange_space(mesh, 1, by_logical=False)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", EllipticWeakForm(dim=2, A=_diffusion, f=_f))
    for side in ("west", "east", "south", "north"):
        model.add_boundary_condition(side, Nitsche(_u, sigma=20.0, A=_diffusion))
    scheme = EllipticFEscheme(model, space)
    scheme = EllipticFEscheme.solve(scheme, solver=LinearSolve())
    w_all, x_all = mesh.evaluate_mesh_weights_points()
    u_h = np.asarray(scheme.variables.evaluate_quad(x_all)).reshape(w_all.shape)
    u_ex = np.asarray(scimba.vmap(scimba.vmap(_u))(x_all)).reshape(w_all.shape)
    return float(np.sqrt(np.sum(np.asarray(w_all) * (u_h - u_ex) ** 2)))


def test_nitsche_with_a_coupled_diffusion_is_exact_on_a_q1_solution(monkeypatch):
    """``u = x y + x`` lies in Q1: with the conormal terms the Nitsche solution
    is exact (``f = -2 A_01``); with ``grad u . n`` it would not be."""
    import sys

    module = sys.modules[__name__]
    monkeypatch.setattr(
        module,
        "_u",
        lambda x: scimba.xp.reshape(x[0] * x[1] + x[0], (1,)),
    )
    monkeypatch.setattr(module, "_f", lambda x: -2.0 * A[0][1] + 0.0 * x[0])
    assert _error(2) < 1e-12
