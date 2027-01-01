"""Dirichlet data of a mono-patch spline space: collocation of the trace.

A boundary coefficient set to the datum at its Greville abscissa is the
Schoenberg quasi-interpolant of the trace, second order whatever the degree
(fem NOTES, "Mono-patch Dirichlet data collocated"). The coefficients now
solve the collocation of the trace at those points (``BSplineDofMap.
dirichlet_trace_solver``): the spline interpolant of the datum, order p + 1.
Quarter annulus ``r in [1, 2]``, ``theta in [0, pi/2]``, Poisson with the
manufactured ``u = sin(2x) cos(1.5y)``, Dirichlet on the four sides.

The rate test (p + 1 in L2, p in H1) lives in
``benchmarks/slow_tests/.../dirichlet_trace_mono_patch.py``; this module keeps the
shared helpers.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_bspline_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.error_analysis import (
    h1_seminorm_error,
    l2_error,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp


def _forward(s):
    r, t = 1.0 + s[..., 0], 0.5 * np.pi * s[..., 1]
    return xp.stack([r * xp.cos(t), r * xp.sin(t)], axis=-1)


def _inverse(x):
    r, t = xp.sqrt(x[..., 0] ** 2 + x[..., 1] ** 2), xp.arctan2(x[..., 1], x[..., 0])
    return xp.stack([r - 1.0, t / (0.5 * np.pi)], axis=-1)


def _exact(x):
    return xp.sin(2.0 * x[..., 0:1]) * xp.cos(1.5 * x[..., 1:2])


def _source(x):
    return 6.25 * _exact(x)


def _errors(n_cells, order):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=Mapping(mappings=[InvertibleFunction(_forward, _inverse)]),
    )
    regularity = order - 1
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_bspline_basis(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
        spline_regularity=regularity,
    )
    space = VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    model.add_boundary_condition("boundary", Dirichlet(_exact))
    scheme = EllipticFEscheme(model, space)
    scheme = EllipticFEscheme.solve(scheme, solver=LinearSolve())
    return float(l2_error(scheme, _exact)), float(h1_seminorm_error(scheme, _exact))


def test_a_constant_datum_is_reproduced_exactly_on_the_mapped_patch(monkeypatch):
    """Cubic splines, 2 x 2 cells: the collocated trace of ``u = 1`` and the
    interior solve give ``u_h = 1`` (partition of unity), so no error."""
    import sys

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_exact", lambda x: 1.0 + 0.0 * x[..., 0:1])
    monkeypatch.setattr(module, "_source", lambda x: 0.0 * x[..., 0:1])
    l2, h1 = _errors(2, 3)
    assert l2 < 1e-10 and h1 < 1e-9, (l2, h1)
