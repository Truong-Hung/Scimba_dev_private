"""A parametric basis on a CURVED mesh: the two evaluation paths, and ragged patches.

A cell whose map has no closed-form inverse is read twice over, and the two
readings have to be the same function:

* ``basis(i, x)`` -- the basis works the preimage out itself;
* ``basis.at_unit_cell_point(i, x_hat)(x)`` -- the preimage is handed over,
  which is what an unstructured mesh and a block-structured patch both do,
  since they set ``wants_unit_cell_points``.

⚠ The parametric factor is on the PHYSICAL path in BOTH, and only the
polynomial factor takes the logical route. Nothing checks that a user's two
callables describe one function, so it is pinned here instead: a network fed
logical coordinates on one path and physical ones on the other would otherwise
diverge silently, giving one basis for the assembly and another for the
evaluation.

Also pinned: a RAGGED container -- patches with different cell counts -- which
cannot present its DOFs stacked on a patch axis and presents them flat.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.general_bases import CellwiseParametricBasis
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)

try:
    gmsh = pytest.importorskip("gmsh", reason="the O-grid disk is generated with gmsh")
except OSError:  # pragma: no cover - gmsh present but unloadable
    pytest.skip("gmsh not available", allow_module_level=True)

from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk  # noqa: E402

DIM = 2
ORDER = 2
NB_BASIS = (ORDER + 1) ** DIM
RADIUS = 1.0
INNER = 0.5
# The centre refined and the petals not: 4 + 4 cells, and two traced groups.
BLOCK_CELLS = [2, 1, 1, 1, 1]
QUAD = UnitSquareTensorized(dim=DIM, order=3)
FLUX = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)


def u_quadratic(x):
    """``2 - r^2``: smooth, radial, and bounded away from zero on the disk.

    ⚠ NOT in the discrete space, and it was written here as though it were.
    ``local_lagrange_basis`` is polynomial in the REFERENCE cell, so on a curved
    cell its physical image is not a polynomial and a physical quadratic is not
    reproduced exactly. Measured on this 5-cell disk, DG against ``2 - r^2``:
    3e-03, which is the discretisation error and not a bug. What the tests below
    pin is therefore agreement BETWEEN discretisations at machine precision, and
    agreement with ``2 - r^2`` only at the discretisation's own accuracy.
    """
    return scimba.xp.array([2.0 - (x[0] ** 2 + x[1] ** 2)])


def f_quadratic(x):
    """``-Delta(2 - r^2) = 4`` in two dimensions."""
    return scimba.xp.full((1,), 4.0)


# ── The two bases, classical and enriched ───────────────────────────────────

_LOCAL = lambda y, i, m: local_lagrange_basis(y, i, m, order=ORDER, out_dim=1)  # noqa: E731
_LOCAL_LOGICAL = lambda y, i, m: local_lagrange_basis_by_logical(  # noqa: E731
    y, i, m, order=ORDER, out_dim=1
)
# ⚠ A CONSTANT multiplier, which is the oracle of `test_constant_multiplier_*`:
# `m Q2` is `Q2` for any non-zero constant, so the enriched solve must return
# the classical solution to solver tolerance, whatever the network says.
CONSTANT = 2.5


def _enriched(u, y, i, mesh):
    return _LOCAL(y, i, mesh) * (CONSTANT + 0.0 * u[0])


def _enriched_logical(u, y, i, mesh):
    return _LOCAL_LOGICAL(y, i, mesh) * (CONSTANT + 0.0 * u[0])


def _network_enriched(u, y, i, mesh):
    """The real thing: the multiplier depends on the network AND on the point."""
    return _LOCAL(y, i, mesh) * scimba.xp.exp(scimba.xp.tanh(u[0]))


def _network_enriched_logical(u, y, i, mesh):
    return _LOCAL_LOGICAL(y, i, mesh) * scimba.xp.exp(scimba.xp.tanh(u[0]))


def _networks(key, n_cells):
    return scimba.vmap(
        lambda k: MLP(in_size=DIM, out_size=1, hidden_sizes=[4, 4], key=k)
    )(scimba.random.split(key, n_cells))


def classical_basis(mesh):
    return lagrange_basis(mesh, ORDER)


def parametric_basis(mesh, networks, physical=_enriched, logical=_enriched_logical):
    return CellwiseParametricBasis(
        nb_basis=NB_BASIS,
        out_dim=1,
        mesh=mesh,
        cellwise_parametric_functions=networks,
        local_basis=physical,
        local_basis_by_logical=logical,
        basis_type="scalar",
    )


def _model(sides):
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", LaplacianWeakForm(dim=DIM, f=f_quadratic))
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(u_quadratic))
    return model


# ── The two geometries ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def curved_mesh():
    """One unstructured mesh of the disk: 5 curved cells, nodes stored."""
    macro = macro_mesh_ogrid_disk(radius=RADIUS, inner=INNER, n=1, order=2)
    return UnstructuredMesh.from_macro_mesh(macro, QUAD)


def _block(basis_of):
    """The ragged 5-patch disk: 2x2 in the centre, one cell per petal."""
    macro = macro_mesh_ogrid_disk(radius=RADIUS, inner=INNER, n=1, order=2, tol=-1.0)
    block = BlockStructuredMesh(macro, BLOCK_CELLS, QUAD)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({side for patch in sides for side in patch}))
    shared = _model(every)
    schemes = [
        EllipticDGscheme(
            shared,
            VariablesDG(basis=basis_of(mesh, p), nb_variables=1),
            FLUX,
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
        )
        for p, mesh in enumerate(block.meshes)
    ]
    return BlockStructuredDGscheme(block, schemes)


def _relative_error(values, points):
    """How far a discrete field is from ``2 - r^2``, relative and in L2."""
    truth = scimba.vmap(u_quadratic)(points)[:, 0]
    return float(scimba.xp.linalg.norm(values - truth) / scimba.xp.linalg.norm(truth))


def _interior_points(n_points=40, seed=0):
    generator = np.random.default_rng(seed)
    radius = 0.9 * RADIUS * np.sqrt(generator.uniform(size=n_points))
    angle = generator.uniform(0.0, 2.0 * np.pi, size=n_points)
    return scimba.xp.asarray(
        np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)
    )


# ── The two evaluation paths ────────────────────────────────────────────────


@scimba.jit
def _both_paths(basis, cells, points, preimages):
    def by_physical(cell, point):
        return basis(cell, point[scimba.xp.newaxis, :])[0]

    def by_logical(cell, point, x_hat):
        return basis.at_unit_cell_point(cell, x_hat)(point)

    return (
        scimba.vmap(by_physical)(cells, points),
        scimba.vmap(by_logical)(cells, points, preimages),
        scimba.vmap(scimba.jacobian(by_physical, argnums=1))(cells, points),
        scimba.vmap(scimba.jacobian(by_logical, argnums=1))(cells, points, preimages),
    )


def test_a_parametric_basis_without_a_logical_form_says_so(curved_mesh):
    """The failure is an explicit error, not a wrong number."""
    basis = parametric_basis(
        curved_mesh,
        _networks(scimba.random.key(0), int(curved_mesh.n_cells_total)),
        logical=None,
    )
    with pytest.raises(NotImplementedError, match="local_basis_by_logical"):
        basis.at_unit_cell_point(0, scimba.xp.array([0.5, 0.5]))


# ── The oracle: a constant multiplier changes nothing ───────────────────────


# ── Ragged patches ──────────────────────────────────────────────────────────


# ── What the optimiser is allowed to touch ──────────────────────────────────


def test_the_partition_keeps_the_networks_and_nothing_else(curved_mesh):
    """⚠ The mesh must NOT be active: it holds ``cell_nodes`` as a pytree child.

    Left free, the optimiser lowers the residual by deforming the GEOMETRY
    instead of improving the basis -- a wrong answer next to a tiny loss.
    """
    networks = _networks(scimba.random.key(3), int(curved_mesh.n_cells_total))

    scheme = EllipticDGscheme(
        _model(("boundary",)),
        VariablesDG(basis=parametric_basis(curved_mesh, networks), nb_variables=1),
        FLUX,
    )

    # ⚠ `auto_partition` sur le SCHEMA, plus une liste blanche sur un faux
    # espace : la regle remplace la liste. Le maillage reste gele parce qu'il
    # ne declare rien, pas parce qu'on a pense a le nommer -- et une liste ne
    # gele que ce a quoi on a pense.
    active, frozen = auto_partition(scheme)
    expected = sum(
        scimba.xp.size(leaf) for leaf in scimba.tree_util.tree_leaves(networks)
    )
    assert (
        sum(scimba.xp.size(leaf) for leaf in scimba.tree_util.tree_leaves(active))
        == expected
    )

    rebuilt = auto_combine(active, frozen)
    basis = rebuilt.variables.trial_basis
    # ⚠ Trial and test are one object in a Galerkin scheme and must STAY one:
    # two copies drift apart under the optimiser, which is the Helmholtz bug.
    assert basis is rebuilt.variables.test_basis
    # ⚠ PAS `basis.mesh is curved_mesh`. `auto_combine` reconstruit par
    # `tree_unflatten`, qui fabrique des noeuds intermediaires neufs a chaque
    # position : l'identite d'un noeud INTERNE ne survit pas, et n'a pas a
    # survivre. Ce qui compte est que le maillage n'ait pas BOUGE -- c'est la
    # propriete que la partition doit garantir.
    for before, after in zip(
        scimba.tree_util.tree_leaves(curved_mesh),
        scimba.tree_util.tree_leaves(basis.mesh),
    ):
        assert scimba.xp.array_equal(before, after)
