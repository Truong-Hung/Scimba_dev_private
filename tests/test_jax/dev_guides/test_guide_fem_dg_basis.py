"""Worked example of doc_dev/guide_fem_dg_basis.html.

A new local basis (orthonormal Legendre, DG) and a new element with its own
DOF map (hierarchical P2, continuous), both in 1D, both checked against the
Lagrange elements spanning the same polynomial space.
"""

# --8<-- [start:imports]
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import DofMap, DofTable
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.linear_approximation.transfer.hierarchy import (
    assemble_level_operator,
    level_from_scheme,
    transfer_between_spaces,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

# --8<-- [end:imports]


# --8<-- [start:legendre]
def _legendre_1d(s, order):
    """Orthonormal Legendre on [0, 1]: ``sqrt(2j+1) P_j(2t - 1)``, ``(order+1,)``.

    The degree is a static Python int, so the loop unrolls at trace time.
    """
    s = 2.0 * s - 1.0
    p = [scimba.xp.ones_like(s), s]
    for j in range(1, order):
        p.append(((2 * j + 1) * s * p[j] - j * p[j - 1]) / (j + 1))
    return scimba.xp.stack([np.sqrt(2 * j + 1.0) * p[j] for j in range(order + 1)])


def local_legendre_basis_by_logical(y, i, mesh, order, out_dim):
    """Tensor Legendre at a unit-cell point ``y``: ``((k+1)^dim, out_dim)``."""
    phi = _legendre_1d(y[0], order)
    for d in range(1, mesh.dim):  # C order: the first axis varies slowest
        phi = (phi[:, None] * _legendre_1d(y[d], order)[None, :]).reshape(-1)
    return scimba.xp.repeat(phi[:, None], out_dim, axis=-1)


def local_legendre_basis(coords, i, mesh, order, out_dim):
    """The same functions at a physical point: invert the map, then reference."""
    x_logical = mesh.mapping.local_inverse_mapping(coords[None, :])[0]
    y = mesh._cell_to_unit_hypercube(i, x_logical)
    return local_legendre_basis_by_logical(y, i, mesh, order, out_dim)


def legendre_basis(mesh, order):
    return AnalyticBasis(
        nb_basis=(order + 1) ** mesh.dim,
        out_dim=1,
        mesh=mesh,
        local_basis=LocalBasis(local_legendre_basis, order=order, out_dim=1),
        local_basis_by_logical=LocalBasis(
            local_legendre_basis_by_logical, order=order, out_dim=1
        ),
        basis_type="scalar",
    )


# --8<-- [end:legendre]


# --8<-- [start:hierarchical]
def _hier_p2_1d(t):
    """Hierarchical P2 on [0, 1]: ``(1 - t, t, 4 t (1 - t))``."""
    return scimba.xp.stack([1.0 - t, t, 4.0 * t * (1.0 - t)])


def local_hier_basis_by_logical(y, i, mesh):
    return _hier_p2_1d(y[0])[:, None]  # (3, 1)


def local_hier_basis(coords, i, mesh):
    x_logical = mesh.mapping.local_inverse_mapping(coords[None, :])[0]
    return local_hier_basis_by_logical(
        mesh._cell_to_unit_hypercube(i, x_logical), i, mesh
    )


class HierarchicalP2DofMap(DofMap):
    """1D: N+1 vertex DOFs shared by neighbours, then N cell-interior bubbles."""

    def build(self):
        n = int(self.mesh.n_cells_total)
        cells = np.arange(n)
        connectivity = np.stack([cells, cells + 1, n + 1 + cells], axis=1)
        return DofTable(
            connectivity=connectivity,  # (n_cells, 3), numpy, concrete
            signs=None,  # scalar nodal DOFs carry no orientation
            n_dofs_total=2 * n + 1,
            n_coeff_per_dof=1,
        )

    def boundary_dofs(self, name="boundary"):
        n = int(self.mesh.n_cells_total)
        return np.array({"boundary": [0, n], "left": [0], "right": [n]}[name])

    def boundary_dof_positions(self, bnd_indices):
        n = int(self.mesh.n_cells_total)
        return np.asarray(bnd_indices, dtype=float)[:, None] / n  # unit interval


def hier_basis(mesh):
    return AnalyticBasis(
        nb_basis=3,
        out_dim=1,
        mesh=mesh,
        local_basis=LocalBasis(local_hier_basis),
        local_basis_by_logical=LocalBasis(local_hier_basis_by_logical),
        basis_type="scalar",
    )


# --8<-- [end:hierarchical]


# --8<-- [start:transfer]
class HierarchicalP2Transfer(AbstractTransfer):
    """Coarse to fine (2 children per cell) for the hierarchical P2 DOFs.

    Linear in the coarse DOFs, as ``prolong`` must be: with vertex values ``V``
    (``N+1``) and bubbles ``B`` (``N``) on the coarse mesh,

    * fine vertex ``2k``     = ``V[k]``;
    * fine vertex ``2k + 1`` = ``(V[k] + V[k+1]) / 2 + B[k]``  (the coarse
      function at the middle of coarse cell ``k``; the bubble equals 1 there);
    * fine bubbles of the children of ``k``: ``B[k] / 4`` (the surplus of a
      quadratic scales with the square of the cell size).
    """

    def prolong(self, dofs_coarse):
        n = int(self.coarse.mesh.n_cells_total)
        v, b = dofs_coarse[: n + 1, 0], dofs_coarse[n + 1 :, 0]
        middle = 0.5 * (v[:-1] + v[1:]) + b
        vertices = scimba.xp.stack([v[:-1], middle], axis=1).reshape(-1)
        fine = scimba.xp.concatenate([vertices, v[-1:], scimba.xp.repeat(b / 4.0, 2)])
        return fine[:, None]

    def restrict_primal(self, dofs_fine):
        """Injection of a solution (FAS): coarse vertices, bubble = surplus."""
        n = int(self.coarse.mesh.n_cells_total)
        v = dofs_fine[: 2 * n + 1 : 2, 0]
        b = dofs_fine[1 : 2 * n : 2, 0] - 0.5 * (v[:-1] + v[1:])
        return scimba.xp.concatenate([v, b])[:, None]


# --8<-- [end:transfer]


def _mesh(n_cells, quad_order=4, dim=1):
    identity = InvertibleFunction(lambda x: x, lambda y: y)
    return Mesh(
        dim=dim,
        n_cells=(n_cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=Mapping(mappings=[identity]),
    )


# -u'' = 1 on (0, 1), u(0) = u(1) = 0: u = x (1 - x) / 2, in the P2 space.
_MODEL = AbstractPhysicalWeakModel.from_weak_form(
    LaplacianWeakForm(dim=1, f=lambda x: scimba.xp.ones(1)),
    dirichlet=lambda x: scimba.xp.zeros(1),
)


def _exact(x):
    return 0.5 * x * (1.0 - x)


# --8<-- [start:tests]
def test_legendre_is_orthonormal_and_by_logical_matches_physical():
    mesh = _mesh(3, quad_order=4, dim=2)
    basis = legendre_basis(mesh, order=2)
    weights, points = mesh.evaluate_mesh_weights_points()  # (n_cells, n_q[, dim])
    cell = 4  # an interior cell of the 3x3 grid
    phi = scimba.vmap(lambda x: basis(cell, x[None, :])[0])(points[cell])
    gram = np.einsum("q,qi,qj->ij", np.asarray(weights[cell]), phi[..., 0], phi[..., 0])
    h2 = 1.0 / 9.0  # cell area: unit-cell orthonormal => Gram = |K| * I
    np.testing.assert_allclose(gram, h2 * np.eye(9), atol=1e-13)
    # physical-point and unit-cell evaluators are the same functions
    y = mesh._cell_to_unit_hypercube(
        cell, mesh.mapping.local_inverse_mapping(points[cell, :1])[0]
    )
    a = basis.local_basis(points[cell, 0], cell, mesh)
    b = basis.local_basis_by_logical(y, cell, mesh)
    np.testing.assert_allclose(a, b, atol=1e-13)


def test_dg_legendre_projects_and_solves_like_the_taylor_space():
    mesh = _mesh(6)
    variables = VariablesDG(basis=legendre_basis(mesh, 2), nb_variables=1)
    variables.dofsl = variables.projector(lambda x: 1.0 + 2.0 * x**2)
    # orthonormal: coefficient 0 is sqrt(h) times the cell mean
    got = variables.evaluate_quad(mesh.evaluate_mesh_points())
    want = 1.0 + 2.0 * mesh.evaluate_mesh_points() ** 2
    np.testing.assert_allclose(got, want.reshape(got.shape), atol=1e-12)

    h = 1.0 / 6
    scheme = EllipticDGscheme(_MODEL, variables, SIPGFlux(sigma=6.0, h=h))
    solved = EllipticDGscheme.solve(scheme, max_iter=3)
    xs = mesh.evaluate_mesh_points()
    u = solved.variables.evaluate_quad(xs)
    np.testing.assert_allclose(u, _exact(xs).reshape(u.shape), atol=1e-8)


def test_hierarchical_p2_fe_matches_lagrange_q2():
    mesh = _mesh(5)
    hier = VariablesFE(
        basis=hier_basis(mesh), nb_variables=1, dof_map=HierarchicalP2DofMap
    )
    assert hier.n_nodes_total == 11 and hier.connectivity.shape == (5, 3)
    solved = EllipticFEscheme.solve(EllipticFEscheme(_MODEL, hier), matrix_free=False)

    lag = lagrange_space(mesh, 2, by_logical=False, value_equal=True)
    solved_lag = EllipticFEscheme.solve(
        EllipticFEscheme(_MODEL, lag), matrix_free=False
    )

    xs = mesh.evaluate_mesh_points()
    u_h = solved.variables.evaluate_quad(xs)
    u_l = solved_lag.variables.evaluate_quad(xs)
    np.testing.assert_allclose(u_h, u_l, atol=1e-10)  # same space, same solution
    np.testing.assert_allclose(u_h, _exact(xs).reshape(u_h.shape), atol=1e-10)
    # hierarchical DOFs: vertex values then bubbles; vertex = u(x_j)
    d = np.asarray(solved.variables.dofsl)[:, 0]
    np.testing.assert_allclose(d[:6], _exact(np.linspace(0, 1, 6)), atol=1e-10)


def _hier_space(n_cells):
    mesh = _mesh(n_cells)
    return VariablesFE(
        basis=hier_basis(mesh), nb_variables=1, dof_map=HierarchicalP2DofMap
    )


def test_hierarchical_transfer_is_exact_and_galerkin():
    coarse, fine = _hier_space(3), _hier_space(6)
    transfer = HierarchicalP2Transfer(coarse, fine)
    n_c, n_f = coarse.n_nodes_total, fine.n_nodes_total
    # a random coarse function, seen on the fine space, is the same function
    u = scimba.random.normal(scimba.random.key(0), (n_c, 1))
    xs = scimba.xp.linspace(0.01, 0.99, 37)[:, None]
    coarse.dofsl, fine.dofsl = u, transfer.prolong(u)
    np.testing.assert_allclose(fine.evaluate(xs), coarse.evaluate(xs), atol=1e-13)
    # restrict_primal is a left inverse of prolong; restrict_dual is P^T
    np.testing.assert_allclose(
        transfer.restrict_primal(transfer.prolong(u)), u, atol=1e-13
    )
    p = np.asarray(scimba.vmap(transfer.prolong)(scimba.xp.eye(n_c)[:, :, None]))[
        :, :, 0
    ].T
    w = scimba.random.normal(scimba.random.key(1), (n_f, 1))
    np.testing.assert_allclose(
        transfer.restrict_dual(w)[:, 0], p.T @ np.asarray(w)[:, 0], atol=1e-13
    )
    # Galerkin: P^T A_h P = A_H on the free DOFs (nested spaces, same operator)
    a_h = np.asarray(
        assemble_level_operator(level_from_scheme(EllipticFEscheme(_MODEL, fine)))
    )
    a_c = np.asarray(
        assemble_level_operator(level_from_scheme(EllipticFEscheme(_MODEL, coarse)))
    )
    free_c = np.setdiff1d(np.arange(n_c), coarse.boundary_dofs())
    free_f = np.setdiff1d(np.arange(n_f), fine.boundary_dofs())
    galerkin = (
        p.T[np.ix_(free_c, free_f)]
        @ a_h[np.ix_(free_f, free_f)]
        @ p[np.ix_(free_f, free_c)]
    )
    np.testing.assert_allclose(galerkin, a_c[np.ix_(free_c, free_c)], atol=1e-12)


def test_the_dispatcher_does_not_know_a_new_element():
    # an element the dispatcher has no rule for used to fall through to the nodal
    # StructuredTransfer, which interpolates at nodes and silently moves the
    # function: it is now an error that names the element
    import pytest

    coarse, fine = _hier_space(3), _hier_space(6)
    with pytest.raises(ValueError, match="no rule for the continuous element"):
        transfer_between_spaces(coarse, fine)


def test_boundary_dofs_refuse_a_map_that_is_not_tensor_lagrange():
    # the node-grid fallback of VariablesFE.boundary_dofs assumes tensor Lagrange
    import pytest

    from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap

    class BareMap(DofMap):  # same table, but no boundary_dofs of its own
        def build(self):
            return LagrangeDofMap(self.basis).build()

    space = VariablesFE(basis=hier_basis(_mesh(3)), nb_variables=1, dof_map=BareMap)
    with pytest.raises(NotImplementedError, match="defines no boundary_dofs"):
        space.boundary_dofs()
    with pytest.raises(NotImplementedError, match="boundary_dof_positions"):
        space.boundary_dof_positions(np.array([0]))


def test_dg_legendre_gets_the_l2_transfer_and_keeps_the_function():
    # no Kronecker property at the nodes: the dispatcher picks the L2 projection
    coarse = VariablesDG(basis=legendre_basis(_mesh(3), 2), nb_variables=1)
    fine = VariablesDG(basis=legendre_basis(_mesh(6), 2), nb_variables=1)
    transfer = transfer_between_spaces(coarse, fine)
    assert type(transfer).__name__ == "CellwiseL2Transfer"
    coarse.dofsl = coarse.projector(lambda x: 1.0 + x**2)  # in both spaces
    fine.dofsl = transfer.prolong(coarse.dofsl)
    xs = scimba.xp.linspace(0.01, 0.99, 37)[:, None]
    np.testing.assert_allclose(fine.evaluate(xs), coarse.evaluate(xs), atol=1e-12)


# --8<-- [end:tests]
