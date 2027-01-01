"""The extraction operator ``c_p = E_p g`` (plan step S0).

Its two halves are each other's transpose, its master gather is a left
inverse, the permutation case is the block DOF table read as it was (same
solution bit for bit, same treedef on a rebuilt container), and a container
given the same space through weighted rows solves the same problem.
"""

import numpy as np
import pytest
import scipy.sparse as sp

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import BlockStructuredNodalDofMap
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
ORDER = 2
QUAD = UnitSquareTensorized(dim=2, order=2 * ORDER + 2)


def _source(x):
    return 1.0 + x[..., 0:1] * x[..., 1:2]


def _datum(x):
    return x[..., 0:1] - 0.5 * x[..., 1:2]


@pytest.fixture(scope="module")
def disk():
    """The O-grid disk (5 curved patches, a vertex shared by three)."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    return BlockStructuredMesh(macro, 2, QUAD)


_MODELS = {}


def _model(every):
    """One model per side set, shared: it sits in the containers' treedef."""
    if every not in _MODELS:
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
        for side in every:
            model.add_boundary_condition(side, Dirichlet(_datum))
        _MODELS[every] = model
    return _MODELS[every]


def _schemes(block):
    macro = block.macro
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _model(every)
    schemes = []
    for patch, mesh in enumerate(block.meshes):
        scale = [1.0 if s in sides[patch] else 0.0 for s in every]
        schemes.append(
            EllipticFEscheme(model, lagrange_space(mesh, ORDER), boundary_scale=scale)
        )
    return schemes


def _container(block, extraction=None, schemes=None):
    schemes = _schemes(block) if schemes is None else schemes
    return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)


def _random_weighted(seed=0):
    """A weighted E on 3 patches: identity on masters, random rows elsewhere."""
    rng = np.random.default_rng(seed)
    sizes, n_global = (5, 5, 4), 9
    offsets = np.cumsum((0,) + sizes)
    masters = rng.choice(offsets[-1], n_global, replace=False)
    masters.sort()
    full = rng.standard_normal((offsets[-1], n_global))
    full[rng.random(full.shape) < 0.6] = 0.0
    full[masters] = np.eye(n_global)
    full[1] = 0.0
    full[1, 3] = -1.0  # a signed gather row (if not a master)
    blocks = [full[offsets[p] : offsets[p + 1]] for p in range(3)]
    return ExtractionOperator.from_matrices(blocks, masters), blocks


@pytest.mark.parametrize("n_b", [1, 3])
def test_the_two_halves_are_each_others_transpose(n_b):
    """``<E g, l> = <g, E^T l>``; the gather is the dense ``E`` (kron too)."""
    operator, blocks = _random_weighted()
    operator = operator.kron(n_b)
    assert not operator.is_permutation
    rng = np.random.default_rng(1)
    g = xp.asarray(rng.standard_normal((operator.n_dofs, 2)))
    parts = [
        xp.asarray(rng.standard_normal((operator.patch_size(p), 2)))
        for p in range(operator.n_patches)
    ]
    applied = operator.apply(g)
    for p, block in enumerate(blocks):
        dense = np.kron(block, np.eye(n_b)) @ np.asarray(g)
        assert np.abs(np.asarray(applied[p]) - dense).max() < 1e-14
    left = sum(float(xp.sum(a * b)) for a, b in zip(applied, parts))
    right = float(xp.sum(g * operator.transpose_apply(parts)))
    assert abs(left - right) < 1e-12 * abs(left)


def test_a_product_with_a_factor_operator_is_the_kronecker_product():
    """``E.kron(F)``: ``E_p x F`` applied, transposed and inverted; ``expanded``
    gives the same rows explicitly (plan S7, a periodic 1D factor)."""
    operator, blocks = _random_weighted()
    factor_op, factor_blocks = _random_weighted(5)
    factor_matrix = np.vstack(factor_blocks)
    factor = ExtractionOperator.from_matrices([factor_matrix], factor_op.masters.array)
    product = operator.kron(factor)
    explicit = product.expanded()
    assert product.is_product and not explicit.is_product
    rng = np.random.default_rng(1)
    g = xp.asarray(rng.standard_normal((product.n_dofs, 2)))
    parts = [
        xp.asarray(rng.standard_normal((product.patch_size(p), 2)))
        for p in range(product.n_patches)
    ]
    for p, block in enumerate(blocks):
        dense = np.kron(block, factor_matrix) @ np.asarray(g)
        assert np.abs(np.asarray(product.patch(g, p)) - dense).max() < 1e-13
        assert np.abs(np.asarray(explicit.patch(g, p)) - dense).max() < 1e-13
    dense_t = sum(
        np.kron(b, factor_matrix).T @ np.asarray(c) for b, c in zip(blocks, parts)
    )
    assert np.abs(np.asarray(product.transpose_apply(parts)) - dense_t).max() < 1e-13
    stacked = xp.concatenate(product.apply(g))
    assert np.abs(np.asarray(product.left_inverse(stacked) - g)).max() == 0.0
    assert np.abs(np.asarray(explicit.left_inverse(stacked) - g)).max() == 0.0


def test_the_master_gather_is_a_left_inverse():
    """``R E = I``: the masters read the global DOFs back, signs included."""
    operator, _ = _random_weighted()
    g = xp.asarray(np.random.default_rng(2).standard_normal((operator.n_global, 1)))
    back = operator.left_inverse(xp.concatenate(operator.apply(g)))
    assert np.abs(np.asarray(back - g)).max() == 0.0


def test_a_block_table_is_a_permutation_with_the_same_tables(disk):
    """``from_block_table``: no weighted block, the tables themselves."""
    table = BlockStructuredNodalDofMap(disk, ORDER).build()
    operator = ExtractionOperator.from_block_table(table)
    assert operator.is_permutation and operator.signs is None
    assert operator.block_table() == table
    dense = operator.matrix().toarray()
    assert set(np.unique(dense)) <= {0.0, 1.0}
    assert np.all(dense.sum(axis=1) == 1.0)


def test_the_permutation_case_is_bit_identical(disk):
    """The default container and one given the same E: same solution, same treedef.

    The rebuilt container reuses the patches (a ``VariablesFE`` built twice has
    a treedef of its own): what is rebuilt is the numbering and its E.
    """
    schemes = _schemes(disk)
    default = _container(disk, schemes=schemes)
    rebuilt = _container(disk, schemes=schemes)
    assert default.extraction is not rebuilt.extraction
    structure = scimba.tree_util.tree_structure
    assert structure(default) == structure(rebuilt)
    given = _container(disk, ExtractionOperator.from_block_table(default.dof_table))
    a = np.asarray(default.solve_linear(tol=1e-12))
    b = np.asarray(given.solve_linear(tol=1e-12))
    import jax

    if jax.devices()[0].platform == "cpu":
        assert np.array_equal(a, b)
    else:  # GPU: XLA's float64 reduction order differs, allow rounding
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def test_weighted_rows_solve_the_same_problem(disk):
    """The same space written with weighted rows (sign 0, weight 1): same solution.

    The interface DOFs of the second copy (not on the Dirichlet boundary) go
    through the weighted block instead of the gather: the residual, the
    scatter and the master read-back all take the weighted path.
    """
    default = _container(disk)
    direct = np.asarray(default.solve(solver=LinearSolve()).gather_global())
    table = default.dof_table
    counts = np.bincount(
        np.concatenate(table.patch_to_global), minlength=table.n_nodes_total
    )
    constrained = set(default._boundary_node_indices.tolist())
    owner = np.asarray(table.owner)
    offsets = np.cumsum([0] + [len(g) for g in table.patch_to_global])
    matrices = []
    for patch, to_global in enumerate(table.patch_to_global):
        rows = np.arange(len(to_global))
        m = sp.coo_matrix(
            (np.ones(len(rows)), (rows, to_global)),
            shape=(len(rows), table.n_nodes_total),
        ).tolil()
        matrices.append(m)
    operator = ExtractionOperator.from_matrices(matrices, owner)
    # Move the shared, unconstrained non-master copies to the weighted block.
    index = [t.array for t in operator.index]
    signs = [np.ones(len(i), dtype=np.int8) for i in index]
    rows, cols, weights = [], [], []
    for patch, to_global in enumerate(index):
        flat = offsets[patch] + np.arange(len(to_global))
        move = (counts[to_global] > 1) & (owner[to_global] != flat)
        move &= ~np.isin(to_global, list(constrained))
        signs[patch][move] = 0
        rows.append(np.where(move)[0])
        cols.append(to_global[move][:, None])
        weights.append(np.ones((int(move.sum()), 1)))
    assert sum(len(r) for r in rows) > 0
    weighted = ExtractionOperator(
        index=index,
        n_global=operator.n_global,
        masters=owner,
        signs=signs,
        rows=rows,
        cols=cols,
        weights=weights,
    )
    assert not weighted.is_permutation
    given = _container(disk, weighted)
    solved = np.asarray(given.solve(solver=LinearSolve()).gather_global())
    assert np.abs(solved - direct).max() < 1e-12
    with pytest.raises(NotImplementedError, match="S6"):
        given.patch_to_global


def _all_copies_weighted(default, leak=None):
    """Every non-master copy of a shared DOF as a weighted row (weight 1).

    ``leak``: also add this weight on a global DOF that no Dirichlet site
    constrains to the first constrained such row.
    """
    table = default.dof_table
    constrained = default._boundary_node_indices
    free = np.setdiff1d(np.arange(table.n_nodes_total), constrained)
    owner = np.asarray(table.owner)
    offsets = np.cumsum([0] + [len(g) for g in table.patch_to_global])
    counts = np.bincount(
        np.concatenate(table.patch_to_global), minlength=table.n_nodes_total
    )
    index, signs, rows, cols, weights = [], [], [], [], []
    leaked = False
    for patch, to_global in enumerate(table.patch_to_global):
        to_global = np.asarray(to_global)
        flat = offsets[patch] + np.arange(len(to_global))
        move = (counts[to_global] > 1) & (owner[to_global] != flat)
        sign = np.ones(len(to_global), dtype=np.int8)
        sign[move] = 0
        c = np.stack([to_global[move], to_global[move]], 1)
        w = np.stack([np.ones(int(move.sum())), np.zeros(int(move.sum()))], 1)
        if leak is not None and not leaked:
            hit = np.where(np.isin(to_global[move], constrained))[0]
            if hit.size:
                c[hit[0], 1], w[hit[0], 1] = free[0], leak
                leaked = True
        index.append(to_global)
        signs.append(sign)
        rows.append(np.where(move)[0])
        cols.append(c)
        weights.append(w)
    return ExtractionOperator(
        index=index,
        n_global=table.n_nodes_total,
        masters=owner,
        signs=signs,
        rows=rows,
        cols=cols,
        weights=weights,
    )


def test_a_weighted_dirichlet_row_follows_its_masters(disk):
    """Boundary copies on weighted rows: their datum comes from the masters.

    A slave of a C^1 gluing on the boundary (the tangential derivative of
    one patch, a multiple of its neighbour's) has no global DOF of its own;
    when the global DOFs it reads are Dirichlet DOFs of the same datum, it is
    left to them. One that reads an unconstrained DOF is refused (Q6).
    """
    default = _container(disk)
    direct = np.asarray(default.solve(solver=LinearSolve()).gather_global())
    given = _container(disk, _all_copies_weighted(default))
    assert np.array_equal(given._boundary_node_indices, default._boundary_node_indices)
    solved = np.asarray(given.solve(solver=LinearSolve()).gather_global())
    assert np.abs(solved - direct).max() < 1e-12
    with pytest.raises(NotImplementedError, match="Q6"):
        _container(disk, _all_copies_weighted(default, leak=0.5))
