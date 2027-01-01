"""Convolutional and graph feature manifolds ``decode = free * phi(z)`` (phase M3).

The networks are untrained: the tests check the machinery (exactness of the
layers against independent loops, the sampled decode against the full one, the
tangent, the sampled hyper-reduction, structural properties), not accuracy.

1. ``TransposedConvolution`` against the scatter loop; ``ConvDecoder.at`` (the
   receptive field of the sampled DOFs) against the full decode, in 1D and 2D.
2. The convolutional manifold: never stores ``B``, tangent against finite
   differences, ``decode_at`` through the scheme's sample, the sampled closure
   is exact for every entity, the model solves (Galerkin, LSPG with
   ``residual_metric=``), vmap = loop, no recompilation, online cost against N.
3. The graph manifold on nested nodal graphs (Cartesian and unstructured):
   the transfers as pooling, equivariance of the message-passing blocks to the
   node ordering, tangent, the stated O(N) cost.
4. The compile count does not depend on the mesh size.

Measured numbers are printed (``pytest -s``).
"""

import copy
import itertools
import time

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.pointwise import sample_plan
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.neural_operator.layers.grid_based.convolution import (
    TransposedConvolution,
)
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature, ResidualDEIM
from scimba_jax.rom.manifold import (
    ClosureDecoder,
    ManifoldTangent,
)
from scimba_jax.rom.manifold.conv_autoencoder import (
    ConvDecoder,
    ConvEncoder,
    conv_autoencoder,
    grid_layout,
)
from scimba_jax.rom.manifold.elliptic import manifold_galerkin_residual
from scimba_jax.rom.manifold.graph_autoencoder import (
    GraphDecoder,
    graph_autoencoder,
    nodal_hierarchy,
)
from scimba_jax.rom.manifold.networks import masked_rows
from scimba_jax.rom.nonlinear import NonlinearROM, _system
from scimba_jax.rom.reduced_solve import scheme_residual
from scimba_jax.rom.residual_metric import resolve_residual_metric  # noqa: F401
from tests.test_jax.helpers import rom_grid_cases as g
from tests.test_jax.helpers import rom_manifold_cases as cases1d
from tests.test_jax.helpers import rom_structure_cases as sc

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

R = 4


def macro_grid(nx, ny, skew=0.15):
    """A skewed quad mesh: not a tensor grid, so tensor shortcuts cannot hide."""
    points, index = [], {}
    for i, j in itertools.product(range(nx + 1), range(ny + 1)):
        x = i / nx + skew * (i / nx) * (1 - i / nx) * (j / ny)
        y = j / ny - skew * (j / ny) * (1 - j / ny) * (i / nx)
        index[(i, j)] = len(points)
        points.append([x, y])
    cells = [
        [index[(i, j)], index[(i, j + 1)], index[(i + 1, j)], index[(i + 1, j + 1)]]
        for i, j in itertools.product(range(nx), range(ny))
    ]
    return MacroMesh.from_lagrange(np.array(points), np.array(cells), order=1)


def unstructured_lagrange(macro, order):
    """A Lagrange space on the unstructured mesh of ``macro`` (logical basis)."""
    mesh = UnstructuredMesh.from_macro_mesh(
        macro, ref_quad=UnitSquareTensorized(dim=2, order=order + 2)
    )
    return lagrange_space(mesh, order, dof_map=UnstructuredNodalDofMap)


def _z(seed, scale=0.3):
    return scimba.xp.asarray(np.random.default_rng(seed).normal(size=R)) * scale


def _key(i):
    return scimba.random.key(i)


class Case2D:
    """The 2D bump on ``n x n`` cells, a few training and test parameters."""

    def __init__(self, n):
        self.n = n
        self.problem = g.bump(n)
        self.train, self.test = g.uniform(1, 8), g.uniform(2, 3)
        self.snapshots = self.problem.snapshots(self.train)
        self.free = self.problem.free(self.train[0])

    def build(self, manifold, hyper, projection="galerkin", **kw):
        return NonlinearROM.build(
            self.problem,
            None,
            self.train,
            manifold=manifold,
            snapshots=self.snapshots,
            hyper_reduction=hyper,
            projection=projection,
            return_report=True,
            **kw,
        )


@pytest.fixture(scope="module")
def case2d():
    return Case2D(16)


@pytest.fixture(scope="module")
def case2d_small():
    """The bump on 8 x 8 cells: enough for a build-and-solve smoke check."""
    return Case2D(8)


@pytest.fixture(scope="module")
def case1d():
    problem = cases1d.pulse(60)
    train = cases1d.grid(8)
    return problem, train, problem.snapshots(train), problem.free(train[0])


def _conv1d(problem, free, **kw):
    return conv_autoencoder(problem.shared, R, _key(0), free=free, **kw)


def _tangent_gap(manifold, z):
    jac = np.asarray(manifold.tangent(z).matrix())
    h = 1e-6
    fd = np.stack(
        [
            (
                np.asarray(manifold.decode(z + h * e))
                - np.asarray(manifold.decode(z - h * e))
            )
            / (2 * h)
            for e in np.eye(R)
        ],
        axis=1,
    )
    return np.abs(jac - fd).max() / np.abs(fd).max()


# ----------------------------------------------------------------------
# 1. the layers
# ----------------------------------------------------------------------


def _scatter(layer, x):
    """``out[i s + j] += x[i] W[j]``, loops over every index (the definition)."""
    shape = layer.output_shape(x.shape[:-1])
    out = np.zeros((*shape, layer.weight.shape[-1])) + np.asarray(layer.bias)
    w = np.asarray(layer.weight)
    for i in np.ndindex(*x.shape[:-1]):
        for j in np.ndindex(*layer.kernel_size):
            p = tuple(a * s + b for a, s, b in zip(i, layer.stride, j))
            out[p] += x[i] @ w[j]
    return out


@pytest.mark.parametrize(
    "dim,stride,kernel", [(1, 2, 4), (2, 2, 3), (2, (2, 3), (4, 3))]
)
def test_transposed_convolution_is_the_scatter(dim, stride, kernel):
    layer = TransposedConvolution(dim, 3, 2, kernel, _key(1), stride=stride)
    x = np.random.default_rng(0).normal(size=(*(5, 4)[:dim], 3))
    gap = np.abs(np.asarray(layer(scimba.xp.asarray(x))) - _scatter(layer, x)).max()
    print(f"TransposedConvolution {dim}D stride {stride} kernel {kernel}: {gap:.1e}")
    assert gap < 1e-13


@pytest.mark.parametrize("shape,channels", [((61,), 1), ((17, 13), 2), ((9, 8, 7), 1)])
def test_conv_decoder_at_is_the_full_decode(shape, channels):
    dec = ConvDecoder(shape, channels, R, _key(2), levels=2, base_channels=4)
    z = _z(3, 1.0)
    full = np.asarray(dec(z))
    assert full.shape == (int(np.prod(shape)) * channels,)
    rng = np.random.default_rng(4)
    index = np.concatenate(
        [[0, full.size - 1], rng.integers(0, full.size, 12), [5, 5]]  # corners, repeats
    )
    at = np.asarray(dec.at(z, index))
    jitted = np.asarray(scimba.jit(lambda d, zz: d.at(zz, index))(dec, z))
    gap = max(np.abs(at - full[index]).max(), np.abs(jitted - full[index]).max())
    print(f"ConvDecoder {shape}x{channels}: at vs full decode {gap:.1e}")
    # CPU ~1e-16; the V100 convolutions sum in another order: 1.0e-10 to 2.3e-10
    assert gap < 1e-9 * max(1.0, float(np.abs(full).max()))


def test_conv_decoder_coarse_grid_and_crop():
    dec = ConvDecoder((201,), 1, R, _key(5), levels=3, base_channels=4)
    shape = dec.coarse_shape
    assert shape == (24,) or shape[0] * 8 <= 201 + 30  # 8 c + 28 >= 201
    assert dec(_z(6)).shape == (201,)
    with pytest.raises(ValueError, match="at least 1"):
        ConvDecoder((9,), 1, R, _key(5), levels=0)
    with pytest.raises(ValueError, match="holes"):
        ConvDecoder((9,), 1, R, _key(5), kernel_size=1)


def test_conv_encoder_reads_the_grid():
    enc = ConvEncoder((17, 13), 2, R, _key(7), levels=2, base_channels=4)
    u = np.random.default_rng(1).normal(size=17 * 13 * 2)
    assert enc(scimba.xp.asarray(u)).shape == (R,)
    # the adapter: a flat DOF vector is the grid with the variables as channels
    grid = enc.grid.to_grid(scimba.xp.asarray(u))
    assert grid.shape == (17, 13, 2) and np.array_equal(
        np.asarray(enc.grid.to_flat(grid)), u
    )


# ----------------------------------------------------------------------
# 2. the convolutional manifold
# ----------------------------------------------------------------------


def test_grid_layout_checks_the_dofs(case1d):
    problem, *_ = case1d
    assert grid_layout(problem.shared) == ((61,), 1)
    assert grid_layout(g.space(8)) == ((9, 9), 1)


def test_conv_manifold_never_stores_B(case1d):
    problem, _, _, free = case1d
    m = _conv1d(problem, free)
    assert not m.has_stored_modes and m.n == 61 and m.n_reduced == R
    z = _z(8)
    assert np.abs(np.asarray(m.decode(z)))[np.asarray(free) == 0].max() == 0.0
    assert m.encode(m.decode(z)).shape == (R,)
    for leaf in scimba.tree_util.tree_leaves(m):
        assert np.prod(leaf.shape) < m.n * m.n
    assert masked_rows(m.phi.network)


def test_conv_manifold_tangent_against_finite_differences(case1d, case2d):
    problem, _, _, free = case1d
    m1 = _conv1d(problem, free, base_channels=4)
    m2 = conv_autoencoder(
        case2d.problem.shared, R, _key(1), free=case2d.free, base_channels=4
    )
    for m in (m1, m2):
        z = _z(9)
        rel = _tangent_gap(m, z)
        ref = ManifoldTangent(m.decode, z).matrix()
        auto = np.abs(np.asarray(m.tangent(z).matrix() - ref)).max()
        print(f"conv N={m.n}: tangent vs differences {rel:.2e}; autodiff {auto:.1e}")
        assert rel < 1e-6 and auto < 1e-12


def test_conv_decode_at_is_the_full_decode_on_the_sampled_closure(case1d, case2d):
    problem, _, _, free = case1d
    m1 = _conv1d(problem, free, base_channels=4)
    scheme = problem.scheme(cases1d.uniform(3, 1)[0])
    plan = sample_plan(scheme, np.array([2, 3, 20, 41]))
    rows = m1.sample_rows(scheme, plan)
    z = _z(10)
    at = m1.decode_at(z, rows)
    full = np.asarray(m1.decode(z)).reshape(tuple(scheme._dof_shapes[0]))
    gap1 = np.abs(np.asarray(at[0]) - full[np.asarray(plan.nodes[0])]).max()
    m2 = conv_autoencoder(
        case2d.problem.shared, R, _key(1), free=case2d.free, base_channels=4
    )
    scheme2 = case2d.problem.scheme(case2d.test[0])
    plan2 = sample_plan(scheme2, np.array([0, 17, 100, 255]))
    at2 = m2.decode_at(z, m2.sample_rows(scheme2, plan2))
    full2 = np.asarray(m2.decode(z)).reshape(tuple(scheme2._dof_shapes[0]))
    gap2 = np.abs(np.asarray(at2[0]) - full2[np.asarray(plan2.nodes[0])]).max()
    print(f"conv decode_at vs full: 1D {gap1:.1e}, 2D {gap2:.1e}")
    assert gap1 < 1e-14 and gap2 < 1e-14
    assert np.asarray(at[0]).shape[0] == plan.n_cells < m1.n


def _closure_gap(case, m, n_systems=3):
    rom, _ = case.build(m, EmpiricalQuadrature(full=True), proxy_rank=8)
    assert isinstance(rom.features, ClosureDecoder)
    worst = 0.0
    for seed, mu in zip(range(n_systems), case.test):
        z = _z(seed + 30, 0.2)
        residual = scheme_residual(case.problem.scheme(mu))
        galerkin = manifold_galerkin_residual(residual, m, case.problem.lifting(mu))
        f, j = _system(rom._online(unscaled=True), mu, z)
        worst = max(
            worst,
            float(np.abs(np.asarray(f - galerkin(z))).max()),
            float(np.abs(np.asarray(j - scimba.jacfwd(galerkin)(z))).max()),
        )
    return worst


def test_conv_lspg_in_a_metric(case2d_small):
    """LSPG with ``residual_metric=`` (the L2 product) on the convolutional
    manifold with ``ResidualDEIM``: finite solves and the metric reported.
    (16 x 16 cells, the full residual too: the benchmark of the same name.)"""
    from scimba_jax.rom.hyperreduction.operator_eim import l2_product

    case = case2d_small
    m = conv_autoencoder(
        case.problem.shared, R, _key(2), free=case.free, base_channels=4
    )
    metric = l2_product((case.problem.shared,))
    rom, report = case.build(
        m, ResidualDEIM(m=8, n_points=12), "lspg", proxy_rank=8, residual_metric=metric
    )
    z = np.asarray(rom.solve_batch(case.test))
    assert np.isfinite(z).all()
    assert "residual_metric" in report


def _intermediate_dims(rom, mu):
    model = rom._online()
    z = scimba.xp.zeros(rom.n_reduced)
    return sc.intermediate_dims(lambda m, p, x: _system(m, p, x), model, mu, z)


def _time_solves(rom, mus):
    scimba.block_until_ready(rom.solve_batch(mus))
    rounds = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(5):
            scimba.block_until_ready(rom.solve_batch(mus))
        rounds.append((time.perf_counter() - start) / 5)
    return min(rounds)


def test_compile_count_does_not_depend_on_the_mesh_size():
    counts = {}
    for n in (8, 16):
        case = Case2D(n)
        m = conv_autoencoder(
            case.problem.shared, R, _key(2), free=case.free, base_channels=4
        )
        rom, _ = case.build(m, EmpiricalQuadrature(n_entities=30), proxy_rank=8)
        counts[n] = scimba.count_compilations(
            lambda: rom.solve_batch(case.test), match="_solve"
        )
    print("conv: compilations of the online solve", counts)
    assert counts[8] == counts[16]


# ----------------------------------------------------------------------
# 3. the graph manifold
# ----------------------------------------------------------------------


def _spaces_cartesian(sizes=(4, 8, 16)):
    return [g.space(n) for n in sizes]


def _spaces_unstructured():
    hierarchy = mesh_hierarchy(macro_grid(2, 2), n_levels=3)
    spaces = [unstructured_lagrange(hierarchy[k], 1) for k in range(3)]
    return spaces, [hierarchy.children_of(0), hierarchy.children_of(1)]


@pytest.fixture(scope="module")
def graph_cartesian():
    return graph_autoencoder(_spaces_cartesian(), R, _key(3))


@pytest.fixture(scope="module")
def graph_cartesian_small():
    """Two nested nodal graphs (2 x 2 and 4 x 4 cells): the least a graph
    manifold needs (one pooling)."""
    return graph_autoencoder(_spaces_cartesian((2, 4)), R, _key(3))


@pytest.fixture(scope="module")
def graph_unstructured():
    spaces, children = _spaces_unstructured()
    return graph_autoencoder(spaces, R, _key(3), children_of=children)


@pytest.mark.parametrize("which", ["graph_cartesian_small", "graph_unstructured"])
def test_graph_manifold_decode_encode_tangent(which, request):
    m = request.getfixturevalue(which)
    assert not m.has_stored_modes and m.n_reduced == R
    z = _z(11)
    u = m.decode(z)
    assert u.shape == (m.n,) and m.encode(u).shape == (R,)
    rel = _tangent_gap(m, z)
    auto = np.abs(
        np.asarray(m.tangent(z).matrix() - ManifoldTangent(m.decode, z).matrix())
    ).max()
    print(f"graph {which}: N={m.n}, tangent vs central differences {rel:.2e}")
    assert rel < 1e-6 and auto < 1e-12
    assert not masked_rows(m.phi.network)  # no receptive-field evaluation: O(N)


def test_graph_hierarchy_checks_nodes_against_dofs():
    p1 = _spaces_cartesian((4, 8))
    nodal_hierarchy(p1)
    with pytest.raises(ValueError, match="at least two"):
        nodal_hierarchy(p1[:1])
    # a degree-2 space has more DOFs than graph nodes
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
    from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    def q2(n):
        mesh = cartesian_mesh(n_cells=(n, n), quad_order=4)
        return VariablesFE(
            basis=lagrange_basis(mesh, 2, by_logical=False), nb_variables=1
        )

    with pytest.raises(ValueError, match="degree-1"):
        nodal_hierarchy([q2(4), q2(8)])


def _permuted(graph, perm):
    """The same graph with its nodes relabelled ``i -> perm[i]``."""
    out = copy.copy(graph)
    inverse = np.argsort(perm)
    out.senders = scimba.xp.asarray(perm[np.asarray(graph.senders)])
    out.receivers = scimba.xp.asarray(perm[np.asarray(graph.receivers)])
    for name in ("point_cloud", "density", "degrees", "measures", "valid_node"):
        setattr(out, name, getattr(graph, name)[inverse])
    return out


def test_graph_blocks_are_equivariant_to_the_node_ordering():
    from scimba_jax.rom.manifold.graph_autoencoder import _apply

    hierarchy = nodal_hierarchy(_spaces_cartesian((4, 8)))
    dec = GraphDecoder(hierarchy, 1, R, _key(4), hidden_channels=6, blocks_per_level=2)
    graph = hierarchy.graphs[-1]
    rng = np.random.default_rng(5)
    h = scimba.xp.asarray(rng.normal(size=(graph.n_nodes, 6)))
    perm = rng.permutation(graph.n_nodes)
    h_perm = scimba.at(scimba.xp.zeros_like(h))[perm].set(h)
    ref = _apply(dec.blocks[-1], h, graph)
    out = _apply(dec.blocks[-1], h_perm, _permuted(graph, perm))
    gap = np.abs(np.asarray(out)[perm] - np.asarray(ref)).max()
    print(f"message-passing blocks, relabelled nodes: {gap:.1e}")
    assert gap < 1e-12


def test_graph_pooling_is_the_multigrid_transfer():
    hierarchy = nodal_hierarchy(_spaces_cartesian((4, 8)))
    transfer = hierarchy.transfers[0]
    coarse = hierarchy.graphs[0].point_cloud
    fine = hierarchy.graphs[1].point_cloud
    # prolongation reproduces the (bilinear) node coordinates, injection returns them
    assert np.abs(np.asarray(transfer.prolong(coarse) - fine)).max() < 1e-12
    assert np.abs(np.asarray(transfer.restrict_primal(fine) - coarse)).max() < 1e-12


def test_graph_decode_at_is_the_gather_of_the_full_decode(case2d, graph_cartesian):
    m = graph_cartesian
    scheme = case2d.problem.scheme(case2d.test[0])
    plan = sample_plan(scheme, np.array([0, 17, 100, 255]))
    z = _z(12)
    at = m.decode_at(z, m.sample_rows(scheme, plan))
    full = np.asarray(m.decode(z)).reshape(tuple(scheme._dof_shapes[0]))
    gap = np.abs(np.asarray(at[0]) - full[np.asarray(plan.nodes[0])]).max()
    assert gap < 1e-14
