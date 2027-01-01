"""Patchwise and cellwise parametric bases: ``phi_k = u * psi_k``.

A parametric basis multiplies a reference basis ``psi_k`` by a network ``u``,
shared by all cells (patchwise) or one per cell (cellwise). What must hold:
the product rule in value AND in derivative, the cell reading its OWN
network, and a basis differentiable in the network's weights. Former examples:
``examples_jax/basis/enriched_{patchwise,cellwise}_{Lagrange,Taylor}_basis.py``.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import (
    CellwiseParametricBasis,
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.networks.mlp import MLP

N_CELLS = 2


def identity(x):
    return x


MESH = Mesh(
    dim=1,
    n_cells=(N_CELLS,),
    ref_quad=UnitSquareTensorized(dim=1, order=3),
    mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
)


def lagrange(coords, i, mesh):
    return local_lagrange_basis(coords, i, mesh, order=1, out_dim=1)


def taylor(coords, i, mesh):
    return local_taylor_basis(coords, i, mesh, order=1, out_dim=1)


REFERENCE = {"lagrange": lagrange, "taylor": taylor}


def _enriched(psi):
    def local_basis(u, coords, i, mesh):
        return u * psi(coords, i, mesh)

    return local_basis


def one_plus_x(x):
    return x + 1.0


def _evaluate(basis):
    x = MESH.evaluate_mesh_points()
    y = scimba.vmap(basis)(MESH.cells_idx, x)
    dy = scimba.vmap(basis.derivative)(MESH.cells_idx, x)
    return x, y, dy


@pytest.mark.parametrize("family", ["lagrange", "taylor"])
def test_patchwise_product_rule(family):
    """``u = 1 + x``: ``phi = u psi`` and ``phi' = psi + u psi'`` at every point."""
    psi = REFERENCE[family]
    basis = PatchwiseParametricBasis(
        nb_basis=2,
        out_dim=1,
        mesh=MESH,
        patchwise_parametric_function=one_plus_x,
        local_basis=_enriched(psi),
        basis_type="scalar",
    )
    x, y, dy = _evaluate(basis)
    # The reference basis takes ONE point: vectorised over cells, then points.
    ref = scimba.vmap(lambda c, p: scimba.vmap(lambda q: psi(q, c, MESH))(p))(
        MESH.cells_idx, x
    )
    dref = scimba.vmap(
        lambda c, p: scimba.vmap(scimba.jacfwd(lambda q: psi(q, c, MESH)))(p)
    )(MESH.cells_idx, x)
    u = (x + 1.0)[:, :, :, None]
    assert scimba.xp.allclose(y, u * ref, atol=1e-12)
    assert scimba.xp.allclose(dy, ref[..., None] + u[..., None] * dref, atol=1e-12)


def _stacked_networks(seed):
    keys = scimba.random.split(scimba.random.key(seed), N_CELLS)
    return scimba.vmap(lambda k: MLP(in_size=1, out_size=1, hidden_sizes=[4], key=k))(
        keys
    )


def test_cellwise_reads_its_own_network():
    """Cell ``c`` multiplies by network ``c``, not by another cell's."""
    networks = _stacked_networks(0)
    basis = CellwiseParametricBasis(
        nb_basis=2,
        out_dim=1,
        mesh=MESH,
        cellwise_parametric_functions=networks,
        local_basis=_enriched(lagrange),
        basis_type="scalar",
    )
    x, y, _ = _evaluate(basis)
    for cell in range(N_CELLS):
        network = scimba.tree_util.tree_map(lambda leaf, c=cell: leaf[c], networks)
        u = scimba.vmap(network)(x[cell])[:, None, :]
        ref = scimba.vmap(lambda q, c=cell: lagrange(q, c, MESH))(x[cell])
        assert scimba.xp.allclose(y[cell], u * ref, atol=1e-12)


@pytest.mark.parametrize("kind", ["patchwise", "cellwise"])
def test_the_basis_is_differentiable_in_the_weights(kind):
    """``d/dw sum(phi)`` exists and is not zero, for the values and the derivatives."""
    if kind == "patchwise":
        network = MLP(in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(1))

        def build(net):
            return PatchwiseParametricBasis(
                nb_basis=2,
                out_dim=1,
                mesh=MESH,
                patchwise_parametric_function=net,
                local_basis=_enriched(lagrange),
                basis_type="scalar",
            )
    else:
        network = _stacked_networks(1)

        def build(net):
            return CellwiseParametricBasis(
                nb_basis=2,
                out_dim=1,
                mesh=MESH,
                cellwise_parametric_functions=net,
                local_basis=_enriched(lagrange),
                basis_type="scalar",
            )

    def total(net):
        _, y, dy = _evaluate(build(net))
        return scimba.xp.sum(y) + scimba.xp.sum(dy)

    grads = scimba.tree_util.tree_leaves(scimba.grad(total)(network))
    flat = scimba.xp.concatenate([scimba.xp.ravel(g) for g in grads])
    assert (
        bool(scimba.xp.all(scimba.xp.isfinite(flat)))
        and float(scimba.xp.abs(flat).max()) > 0
    )
