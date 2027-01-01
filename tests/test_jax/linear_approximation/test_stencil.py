"""The stencil storage of a tensor space's operator (``galerkin/fem/stencil.py``).

The product from the stencil equals the product from the element matrices
(gathered, multiplied cell by cell, scattered), on a polar sector (a mapped
patch: variable coefficients), for cubic B-splines, parametric Hermite-Bezier
and Lagrange Q2.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
    cell_products,
)
from scimba_jax.linear_approximation.galerkin.fem.stencil import (
    StencilBlock,
    dense_blocks,
    stencil_plan,
)
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    tensor_layout,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors

xp = scimba.xp


def _patch(kind, n=6):
    """One polar sector, its space of ``kind`` and the Poisson scheme on it."""
    block = g1._block(macro_mesh_annulus_sectors(1.0, 2.0, g1.RING[:2]), n)
    mesh = block.meshes[0]
    if kind == "q2":
        space = lagrange_space(mesh, 2, value_equal=True)
    elif kind == "bs":
        space = spline_derham_space(mesh, "h1", 3)
    else:
        space = g1._space(mesh, kind)
    model = g1._model((), "poisson")
    return EllipticFEscheme(model, space)


@pytest.mark.parametrize("kind", ["bs", "hb1", "q2"])
def test_the_stencil_product_is_the_block_product(kind):
    scheme = _patch(kind)
    variables = scheme.variables
    layout = tensor_layout(variables, stable=True)
    assert layout is not None
    assert scheme.block_format == "stencil"  # the basis's default
    blocks = dense_blocks(type(scheme).element_matrices(scheme, scheme._initial_dofs()))
    dense = blocks[0][0] if isinstance(blocks, tuple) else blocks
    conn = np.asarray(variables.connectivity)
    x = xp.asarray(np.random.default_rng(0).normal(size=(variables.n_nodes_total, 1)))
    local = cell_products(dense, x[conn])
    reference = scimba.at(xp.zeros_like(x))[conn.reshape(-1)].add(local.reshape(-1, 1))
    stencil = StencilBlock(dense, layout)
    out = stencil.apply(x)
    scale = float(xp.max(xp.abs(reference)))
    assert float(xp.max(xp.abs(out - reference))) < 1e-12 * scale
    # the offsets: (2 band + 1)^2, the band of the 1D functions of a cell
    widths = [2 * b + 1 for b in layout.band]
    assert stencil_plan(layout).n_off == widths[0] * widths[1]
    unwrapped = dense_blocks((stencil, [stencil]))
    assert unwrapped[0] is dense and unwrapped[1][0] is dense
