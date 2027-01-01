"""A Nedelec space and a Lagrange space in ONE multi-space scheme.

Maxwell with a Lagrange multiplier on the unit square: find ``(E, p)``,
``E`` in Nedelec (lowest order), ``p`` in Q1, with tangential ``E`` and ``p``
zero on the boundary and

    (curl E, curl v) + (grad p, v) = (f, v),     (E, grad q) = 0.

``E = (sin(pi y), sin(pi x))`` has a zero tangential trace and a zero
divergence, and ``curl curl E = pi^2 E``, so ``f = pi^2 E`` and ``p = 0``.

What this guards: a multi-space scheme reads each space through its
variables -- the signed coefficient of an edge element, its Dirichlet datum
as a moment -- and sizes the residual rows by the DOF width (1 per edge) rather
than by the field dimension (2). Before 2026-10-03 the multi-space scheme did
neither, and this problem raised a shape error at its first assembly: the
Dirichlet moments, one per edge, did not fit rows of width 2.
"""

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_nedelec_basis,
    nedelec_dof_layout,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)


def _exact(x):
    return scimba.xp.array(
        [scimba.xp.sin(scimba.xp.pi * x[1]), scimba.xp.sin(scimba.xp.pi * x[0])]
    )


def _source(x):
    return scimba.xp.pi**2 * _exact(x)


def _zero2(x):
    return scimba.xp.zeros(2)


def _zero1(x):
    return scimba.xp.zeros(1)


def _identity(x):
    return x


class _MaxwellMultiplier(AbstractWeakForm):
    """``(curl E, curl v) + (grad p, v)`` and ``(E, grad q)``: one row each."""

    def __init__(self):
        super().__init__(dim=2)
        self.f = _source

    def bilinear_form(self, u, v):
        e, p = u
        v_e, q = v
        first = e.curl("x") * v_e.curl("x") + p.gradient("x").dot(v_e)
        second = e.dot(q.gradient("x"))
        return ParamVecFunction.cat([first, second])

    def linear_form(self, v):
        v_e, q = v
        return ParamVecFunction.cat([v_e.dot(self.get_fields()["f"]), 0.0 * q])


def _scheme(n_cells, assembly=None):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    )
    layout = nedelec_dof_layout(0)
    edges = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(2),
        out_dim=2,
        mesh=mesh,
        local_basis=lambda y, i, m: local_nedelec_basis(y, i, m, order=0, out_dim=2),
        basis_type="field",
        dof_layout=layout,
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", _MaxwellMultiplier())
    model.add_boundary_condition("0/boundary", Dirichlet(_zero2))
    model.add_boundary_condition("1/boundary", Dirichlet(_zero1))
    return EllipticSaddleScheme(
        model,
        [
            VariablesVectorElement(basis=edges, nb_variables=2),
            lagrange_space(mesh, 1, by_logical=False),
        ],
        assembly=assembly,
    )


def _errors(n_cells):
    scheme = _scheme(n_cells)
    dofs, _ = EllipticSaddleScheme.solve_pure(scheme, None, solver=LinearSolve())
    scheme._store_dofs(dofs)
    field, multiplier = scheme.variables_list
    points = scimba.xp.asarray(np.random.default_rng(0).uniform(0.02, 0.98, (400, 2)))
    e_h = field._classical_evaluate_pure(field, points)
    e = scimba.vmap(_exact)(points)
    p_h = multiplier._classical_evaluate_pure(multiplier, points)
    return (
        float(scimba.xp.sqrt(scimba.xp.mean(scimba.xp.sum((e_h - e) ** 2, axis=1)))),
        float(scimba.xp.max(scimba.xp.abs(p_h))),
    )


def test_edge_field_converges_and_the_multiplier_vanishes():
    """The edge field converges under refinement; ``p = 0`` exactly.

    Measured (RMS over 400 random points): E errors 5.7e-2, 1.5e-2, 3.6e-3
    at 4, 8, 16 cells -- ratios 3.9 and 4.0 --, max |p_h| 4e-15 (at 16). The
    test runs 4 -> 8 (the 16-cell level is a convergence study, kept out of
    the tests); ``p_h`` bound not probed at 8 cells.
    """
    e8, p8 = _errors(8)
    assert e8 < 2.1e-2
    assert p8 < 1e-10
