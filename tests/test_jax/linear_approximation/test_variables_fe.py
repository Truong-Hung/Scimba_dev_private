"""Unit tests for VariablesFE: connectivity, projection, trial/test pairs.

For a Q{k} mesh, each cell has (k+1)^dim nodes. The connectivity table maps
each cell index to its global node indices, following the ordering of
itertools.product(range(k+1), repeat=dim). The last two tests come from the
former examples ``fem/variables/variable.py`` and ``variable_mixed_basis.py``.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import (
    CellwiseParametricBasis,
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.networks.mlp import MLP

_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def _make_variables(dim, n_cells, basis_order=1):
    mesh = Mesh(
        dim=dim,
        n_cells=tuple(n_cells),
        ref_quad=UnitSquareTensorized(dim=dim, order=basis_order + 1),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    return mesh, lagrange_space(mesh, basis_order, by_logical=False)


def test_connectivity_q1_1d():
    # Nodes 0-1-2-3, cell i -> [i, i+1]
    mesh, var = _make_variables(dim=1, n_cells=[3], basis_order=1)
    assert var.n_nodes_total == 4
    assert var.connectivity.shape == (3, 2)
    assert scimba.xp.array_equal(
        var.connectivity, scimba.xp.array([[0, 1], [1, 2], [2, 3]])
    )
    # Adjacent cells share exactly one node
    for i in range(mesh.n_cells_total - 1):
        shared = scimba.xp.intersect1d(var.connectivity[i], var.connectivity[i + 1])
        assert shared.shape == (1,)


def test_connectivity_q1_2d():
    # Global node index = ix*(Ny+1) + iy; corner order = itertools.product
    _, var = _make_variables(dim=2, n_cells=[2, 2], basis_order=1)
    assert var.n_nodes_total == 9
    assert var.connectivity.shape == (4, 4)
    expected = scimba.xp.array(
        [
            [0, 1, 3, 4],
            [1, 2, 4, 5],
            [3, 4, 6, 7],
            [4, 5, 7, 8],
        ]
    )
    assert scimba.xp.array_equal(var.connectivity, expected)
    # Center node (1,1) = global 4 is shared by all 4 cells
    assert scimba.xp.all(scimba.xp.any(var.connectivity == 4, axis=1))


def test_connectivity_q2_1d():
    # Nodes 0..6, cell i -> [2i, 2i+1, 2i+2]
    _, var = _make_variables(dim=1, n_cells=[3], basis_order=2)
    assert var.n_nodes_total == 7
    assert scimba.xp.array_equal(
        var.connectivity, scimba.xp.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]])
    )


def test_connectivity_q2_2d():
    # Node (ix*2+dx)*5 + (iy*2+dy) on the 5x5 node grid
    _, var = _make_variables(dim=2, n_cells=[2, 2], basis_order=2)
    assert var.n_nodes_total == 25
    assert var.connectivity.shape == (4, 9)
    expected = scimba.xp.array(
        [
            [0, 1, 2, 5, 6, 7, 10, 11, 12],
            [2, 3, 4, 7, 8, 9, 12, 13, 14],
            [10, 11, 12, 15, 16, 17, 20, 21, 22],
            [12, 13, 14, 17, 18, 19, 22, 23, 24],
        ]
    )
    assert scimba.xp.array_equal(var.connectivity, expected)
    # Interior node (2,2) = global 12 is shared by all 4 cells
    assert scimba.xp.all(scimba.xp.any(var.connectivity == 12, axis=1))


def test_n_nodes_total_general():
    # Q{order}: n_nodes_total == prod(n_cells * order + 1), also anisotropic
    for order, dim, n_cells in [(1, 2, [3, 4]), (2, 2, [2, 5]), (2, 1, [5])]:
        _, var = _make_variables(dim=dim, n_cells=n_cells, basis_order=order)
        expected = 1
        for nc in n_cells:
            expected *= nc * order + 1
        assert var.n_nodes_total == expected
        assert var.connectivity.shape == (
            var.mesh.n_cells_total,
            (order + 1) ** dim,
        )
        # All node indices in range
        assert scimba.xp.all(var.connectivity >= 0)
        assert scimba.xp.all(var.connectivity < var.n_nodes_total)


def test_lagrange_basis_nodal_on_cell():
    # phi_j(node_i) = delta_ij on the reference cell nodes (Q2, first cell)
    mesh, var = _make_variables(dim=2, n_cells=[2, 2], basis_order=2)
    # Nodes of cell 0 in physical coords: (dx/4, dy/4), product order
    import itertools

    nodes = scimba.xp.array(
        [[dx / 4.0, dy / 4.0] for dx, dy in itertools.product(range(3), repeat=2)]
    )
    b = var.trial_basis(0, nodes)  # (9, 9, 1)
    assert scimba.xp.allclose(b[:, :, 0], scimba.xp.eye(9), atol=1e-12)


# ── Projection and trial/test pairs ───────────────────────────────────────────


def _mesh_1d(n_cells, quad_order):
    return Mesh(
        dim=1,
        n_cells=(n_cells,),
        ref_quad=UnitSquareTensorized(dim=1, order=quad_order),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )


@pytest.mark.parametrize(
    "f",
    [
        lambda x: scimba.xp.ones((x.shape[0], 2)),
        lambda x: x + scimba.xp.ones((2,)),
        lambda x: 2 * x**2 - 0.2 * x + 1,
    ],
    ids=["constant", "affine", "quadratic"],
)
def test_the_l2_projection_reproduces_q2(f):
    """The global L2 projection onto Q2 is exact on polynomials of degree <= 2."""
    mesh = _mesh_1d(3, 5)
    variables = lagrange_space(mesh, 2, 2, basis_type="vec", by_logical=False)
    variables.project(f)
    x = mesh.evaluate_mesh_points()
    got = variables.evaluate_quad(x)
    assert got.shape == (mesh.n_cells_total, mesh.ref_quad.n_points, 2)
    assert scimba.xp.allclose(got, scimba.vmap(f)(x), atol=1e-10)


def _q1(coords, i, mesh):
    return local_lagrange_basis(coords, i, mesh, order=1, out_dim=1)


def _q1_times_network(u, coords, i, mesh):
    return _q1(coords, i, mesh) * u


_PAIR_MESH = _mesh_1d(3, 6)


def _analytic():
    return lagrange_basis(_PAIR_MESH, 1, by_logical=False)


def _patchwise(seed):
    return PatchwiseParametricBasis(
        nb_basis=2,
        out_dim=1,
        mesh=_PAIR_MESH,
        patchwise_parametric_function=MLP(
            in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(seed)
        ),
        local_basis=_q1_times_network,
        basis_type="scalar",
    )


def _cellwise(seed):
    keys = scimba.random.split(scimba.random.key(seed), _PAIR_MESH.n_cells_total)

    return CellwiseParametricBasis(
        nb_basis=2,
        out_dim=1,
        mesh=_PAIR_MESH,
        cellwise_parametric_functions=scimba.vmap(
            lambda k: MLP(in_size=1, out_size=1, hidden_sizes=[4], key=k)
        )(keys),
        local_basis=_q1_times_network,
        basis_type="scalar",
    )


@pytest.mark.parametrize(
    "trial, test",
    [
        (_analytic, _analytic),
        (lambda: _patchwise(0), _analytic),
        (lambda: _patchwise(0), lambda: _patchwise(1)),
        (lambda: _cellwise(0), _analytic),
        (lambda: _cellwise(0), lambda: _cellwise(1)),
    ],
    ids=[
        "galerkin",
        "patchwise-analytic",
        "patchwise",
        "cellwise-analytic",
        "cellwise",
    ],
)
def test_allowed_trial_test_pairs_project(trial, test):
    """Petrov-Galerkin pairs: the test basis is analytic or of the trial's type."""
    variables = VariablesFE(trial_basis=trial(), nb_variables=1, test_basis=test())
    dofs = variables.projector(lambda x: scimba.xp.sin(2 * scimba.xp.pi * x))
    assert bool(scimba.xp.all(scimba.xp.isfinite(dofs)))


def test_a_patchwise_trial_refuses_a_cellwise_test():
    with pytest.raises(TypeError):
        VariablesFE(trial_basis=_patchwise(0), nb_variables=1, test_basis=_cellwise(0))
