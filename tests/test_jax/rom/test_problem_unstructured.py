"""ParametricProblem.solve_batch on an unstructured mesh, the scheme built in ``build``.

The batched program takes the problem as an argument, so the mesh handed to
``build`` through ``shared`` is traced: the Dirichlet positions of an
``UnstructuredLagrangeDofMap`` must be read with the array namespace there
(TracerArrayConversionError before 2026-11-11).
"""

import itertools

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree

ORDER, N_CELLS = 2, 3


def _space():
    """``N_CELLS^2`` curved Q2 cells of a warped square."""
    side = N_CELLS * ORDER + 1
    axis = np.linspace(0.0, 1.0, side)
    p = np.array([[a, b] for a in axis for b in axis])
    nodes = p + 0.05 * np.stack(
        [np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1])] * 2, axis=1
    )
    cells = np.array(
        [
            [
                (r * ORDER + a) * side + (c * ORDER + b)
                for a, b in itertools.product(range(ORDER + 1), repeat=2)
            ]
            for r in range(N_CELLS)
            for c in range(N_CELLS)
        ]
    )
    mesh = UnstructuredMesh(
        nodes=nodes,
        cells=cells,
        ref_quad=UnitSquareTensorized(dim=2, order=ORDER + 1),
        order=ORDER,
    )
    return lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap)


class _Diffusivity(ScimbaPytree):
    def __init__(self, mu):
        self.mu = mu

    def __call__(self, x):
        return self.mu[0] * scimba.xp.eye(2)


class _Boundary(ScimbaPytree):
    """``g = mu_1 (x + y)``: the Dirichlet data read at the (traced) positions."""

    def __init__(self, mu):
        self.mu = mu

    def __call__(self, x):
        return self.mu[1] * (x[..., :1] + x[..., 1:2])


def _one(x):
    return scimba.xp.ones_like(x[..., :1])


def _zero(x):
    return scimba.xp.zeros_like(x[..., :1])


def build(space, mu):
    """``-div(mu_0 grad u) = 1``, ``u = mu_1 (x + y)`` on the boundary."""
    model = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(dim=2, A=_Diffusivity(mu), c=_zero, f=_one),
        dirichlet=_Boundary(mu),
    )
    return EllipticFEscheme(model, space)


def test_solve_batch_on_an_unstructured_mesh_equals_the_loop():
    space = _space()
    mus = scimba.xp.asarray([[1.0, 0.0], [2.0, 0.5], [0.5, -1.0]])
    problem = ParametricProblem(build, shared=space, solver=LinearSolve())
    dofs, _ = problem.solve_batch(mus)
    for j in range(mus.shape[0]):
        one, _ = EllipticFEscheme.solve_pure(build(space, mus[j]), solver=LinearSolve())
        np.testing.assert_allclose(
            np.asarray(dofs[j]), np.asarray(one).reshape(-1), atol=1e-12
        )
