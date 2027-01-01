"""``VariablesFE``'s classical projector: the matrix-free consistent mass solve.

The projector solves ``M u = b`` by a Jacobi-preconditioned CG applied through
the element mass blocks (GMRES for a Petrov-Galerkin mass). Checked here:

- it returns the projection of an assembled dense mass solved by
  ``scimba.xp.linalg.solve`` (the route it replaced, rebuilt here as the oracle) on
  1D and 2D, Q1 and Q2, uniform, stretched and unstructured meshes;
- it reproduces a function of the space exactly;
- its gradient, including through a mass that depends on learned parameters,
  agrees with finite differences and with the gradient of the dense oracle.
"""

import itertools

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import PatchwiseParametricBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.networks.mlp import MLP

jax.config.update("jax_enable_x64", True)


def _identity(x):
    return x


def _stretch(x):
    return x + 0.4 * x**2


def _stretch_inv(y):
    return (-1.0 + scimba.xp.sqrt(1.0 + 1.6 * y)) / 0.8


_MAPPINGS = {
    "uniform": Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    "stretched": Mapping(mappings=[InvertibleFunction(_stretch, _stretch_inv)]),
}


def _mapped(dim, order, kind, out_dim):
    n = 6 if dim == 1 else 4
    mesh = Mesh(
        dim=dim,
        n_cells=(n,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=order + 2),
        mapping=_MAPPINGS[kind],
    )
    basis_type = "scalar" if out_dim == 1 else "vec"
    return lagrange_space(mesh, order, out_dim, basis_type, by_logical=False)


def _unstructured(order, out_dim):
    """3x3 quadrilaterals, interior nodes displaced: non-affine cells."""
    n = 3
    side = n * order + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    interior = np.all((nodes > 1e-9) & (nodes < 1 - 1e-9), axis=1)
    shift = np.random.default_rng(0).uniform(-1, 1, (int(interior.sum()), 2))
    nodes[interior] += 0.15 / (n * order) * shift
    cells = np.array(
        [
            [
                (r * order + a) * side + (c * order + b)
                for a, b in itertools.product(range(order + 1), repeat=2)
            ]
            for r in range(n)
            for c in range(n)
        ]
    )
    quad = UnitSquareTensorized(dim=2, order=order + 2)
    mesh = UnstructuredMesh(nodes=nodes, cells=cells, ref_quad=quad, order=order)
    basis_type = "scalar" if out_dim == 1 else "vec"
    return lagrange_space(
        mesh, order, out_dim, basis_type, dof_map=UnstructuredLagrangeDofMap
    )


def _target(x):
    s = scimba.xp.sin(3.0 * x[:, 0])
    if x.shape[1] > 1:
        s = s * scimba.xp.cos(2.0 * x[:, 1])
    return scimba.xp.stack([s, 1.0 + x[:, 0] * s], axis=1)


def _dense_projection(variables, f):
    """The removed route: assembled global mass, ``scimba.xp.linalg.solve``."""
    n_nodes = variables.n_nodes_total
    connectivity = variables.connectivity
    mass_locals, rhs_locals = VariablesFE._local_mass_and_rhs(variables, f)
    out_dim = rhs_locals.shape[-1]
    rhs = scimba.at(scimba.xp.zeros((n_nodes, out_dim)))[connectivity.ravel()].add(
        rhs_locals.reshape(-1, out_dim)
    )
    rows = scimba.xp.broadcast_to(connectivity[:, :, None], mass_locals.shape).ravel()
    cols = scimba.xp.broadcast_to(connectivity[:, None, :], mass_locals.shape).ravel()
    mass = scimba.at(scimba.xp.zeros((n_nodes, n_nodes)))[rows, cols].add(
        mass_locals.ravel()
    )
    return scimba.xp.linalg.solve(mass, rhs)


# Representative cases (scalar over dim x order x mapping; vector on two of
# them; unstructured at Q2): the full cross product checked the same paths.
_CASES = (
    [
        (1, 2, "stretched", 1),
        (2, 2, "uniform", 1),
    ]
    + [(1, 1, "uniform", 2), (2, 2, "stretched", 2)]
    + [(2, 2, "unstructured", 1)]
)


@pytest.mark.parametrize(
    "dim, order, kind, out_dim",
    _CASES,
    ids=[f"{d}d-q{o}-{k}-out{v}" for d, o, k, v in _CASES],
)
def test_the_consistent_solve_is_the_dense_solve(dim, order, kind, out_dim):
    """Same projection as the assembled dense mass, to a relative 1e-10.

    Measured: 3e-13 at worst (2D Q2), the CG stopping at a relative residual
    of 1e-13.
    """
    if kind == "unstructured":
        variables = _unstructured(order, out_dim)
    else:
        variables = _mapped(dim, order, kind, out_dim)

    def f(x):
        return _target(x)[:, :out_dim]

    projected = variables.projector(f)
    reference = _dense_projection(variables, f)
    gap = float(
        scimba.xp.abs(projected - reference).max() / scimba.xp.abs(reference).max()
    )
    assert gap < 1e-10


@pytest.mark.parametrize("dim, order", [(1, 2), (2, 1)])
def test_a_function_of_the_space_is_reproduced(dim, order):
    """A Q_k polynomial is its own projection, at points off the nodes."""
    variables = _mapped(dim, order, "uniform", 1)

    def polynomial(x):
        value = 0.3 + x[:, 0] ** order
        if dim == 2:
            value = value - 0.7 * x[:, 0] * x[:, 1] ** order
            value = value + (x[:, 0] * x[:, 1]) ** order
        return value[:, None]

    variables.project(polynomial)
    points = scimba.xp.asarray(
        np.random.default_rng(1).uniform(0.02, 0.98, (40, dim)), dtype=scimba.xp.float64
    )
    gap = scimba.xp.abs(variables.evaluate(points) - polynomial(points)).max()
    assert float(gap) < 1e-12  # measured 3.3e-15 at worst (2D Q2)


_MESH_1D = Mesh(
    dim=1,
    n_cells=(5,),
    ref_quad=UnitSquareTensorized(dim=1, order=6),
    mapping=_MAPPINGS["uniform"],
)


def _q1_times_network(u, coords, i, mesh):
    return local_lagrange_basis(coords, i, mesh, order=1, out_dim=1) * (1.0 + 0.3 * u)


def _patchwise(seed):
    """A learned basis: the mass depends on the network's weights."""
    return PatchwiseParametricBasis(
        nb_basis=2,
        out_dim=1,
        mesh=_MESH_1D,
        patchwise_parametric_function=MLP(
            in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(seed)
        ),
        local_basis=_q1_times_network,
        basis_type="scalar",
    )


def _sin(x):
    return scimba.xp.sin(3.0 * x)


def _weighted_norm(dofs):
    return scimba.xp.sum(dofs**2 * scimba.xp.arange(1, dofs.shape[0] + 1)[:, None])


@pytest.mark.parametrize("test_seed", [None, 1], ids=["galerkin", "petrov-galerkin"])
def test_the_gradient_through_a_learned_mass(test_seed):
    """Implicit adjoint against finite differences and against the dense oracle.

    The basis carries a network, so the mass itself moves with the weights:
    the gradient goes through the matrix-free product, not only through the
    right-hand side. Petrov-Galerkin (a second network in the test basis)
    takes the nonsymmetric route.
    """
    variables = VariablesFE(
        trial_basis=_patchwise(0),
        nb_variables=1,
        test_basis=None if test_seed is None else _patchwise(test_seed),
    )

    def loss(vp):
        return _weighted_norm(VariablesFE._classical_projector_pure(vp, _sin))

    def dense_loss(vp):
        return _weighted_norm(_dense_projection(vp, _sin))

    gradient = scimba.grad(loss)(variables)
    dense_gradient = scimba.grad(dense_loss)(variables)
    flat, _ = scimba.ravel(gradient)
    dense_flat, _ = scimba.ravel(dense_gradient)
    assert (
        float(scimba.xp.abs(flat - dense_flat).max() / scimba.xp.abs(dense_flat).max())
        < 1e-10
    )

    leaves, treedef = scimba.tree_util.tree_flatten(gradient)
    keys = scimba.random.split(scimba.random.key(2), len(leaves))
    direction = scimba.tree_util.tree_unflatten(
        treedef,
        [scimba.random.normal(k, leaf.shape) for k, leaf in zip(keys, leaves)],
    )

    def shifted(step):
        return scimba.tree_util.tree_map(
            lambda x, d: x + step * d, variables, direction
        )

    step = 1e-6
    finite = (loss(shifted(step)) - loss(shifted(-step))) / (2 * step)
    directional = sum(
        scimba.xp.vdot(g, d)
        for g, d in zip(leaves, scimba.tree_util.tree_leaves(direction))
    )
    # Measured: 5.7e-10 (Galerkin) and 2.8e-08 (Petrov-Galerkin) relative,
    # the finite-difference truncation; the dense oracle above is the tight check.
    assert abs(float(directional - finite)) <= 1e-6 * abs(float(finite))
