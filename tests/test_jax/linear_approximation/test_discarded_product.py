"""The discarded part of a product projection (``basis/discarded_product.py``).

* it vanishes where the projection is exact (the product by 1);
* the averaged values it removes are the projection's: its average is zero;
* on a smooth field it shrinks with the cells, on an alternating one it does not;
* the broken mass is the mass of the member on conforming fields.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.derham_sequence import derham_space
from scimba_jax.linear_approximation.basis.discarded_product import (
    broken_mass,
    cell_masses,
    discarded_product,
    product_defect,
)
from scimba_jax.linear_approximation.basis.moment_projection import interpolate
from scimba_jax.linear_approximation.basis.periodic_factor import FourierFactor
from scimba_jax.linear_approximation.basis.product_derham import ProductDeRham
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk

xp = scimba.xp


def _section(n=1):
    macro = macro_mesh_ogrid_disk(n=n, order=2)
    return UnstructuredMesh(
        np.asarray(macro.nodes) + np.array([3.0, 0.0]),
        np.asarray(macro.cells),
        UnitSquareTensorized(dim=2, order=5),
        order=2,
    )


def _same(x, u):
    return u


def _out_of_plane(x, u):
    """``(u x b)_z``: holds the tangential jumps of an H(div) field."""
    b = xp.stack([x[1], 1.0 + 0.2 * x[0]])
    return xp.reshape(u[0] * b[1] - u[1] * b[0], (1,))


def _smooth(x):
    return xp.stack([xp.sin(x[1]) * x[0], xp.cos(x[0] + 0.3 * x[1])])


def test_nothing_is_discarded_where_the_projection_is_exact():
    space = derham_space(_section(), "hdiv", 1)
    defect = product_defect(space, space, _same, tol=1e-11)
    assert len(defect.rows) == 0


def test_the_discarded_part_averages_to_zero():
    mesh = _section()
    source, target = (derham_space(mesh, k, 0) for k in ("hdiv", "h1"))
    u = np.random.default_rng(0).standard_normal(source.dofsl.shape[0])
    d = np.asarray(product_defect(source, target, _out_of_plane) @ xp.asarray(u))
    assert np.abs(d).max() > 1e-2
    total = np.zeros(target.dofsl.shape[0])
    np.add.at(total, np.asarray(target.connectivity).reshape(-1), d)
    np.testing.assert_allclose(total, 0.0, atol=1e-12)


def test_it_shrinks_on_a_smooth_field():
    sizes = []
    for n in (2, 4):
        mesh = _section(n)
        source, target = (derham_space(mesh, k, 0) for k in ("hdiv", "h1"))
        u = interpolate(source, _smooth)[:, 0]
        d = np.asarray(product_defect(source, target, _out_of_plane) @ u)
        mass = cell_masses(target, None, np.ones(mesh.n_cells_total))
        sizes.append(np.sqrt(d @ np.asarray(mass @ xp.asarray(d))))
    assert sizes[1] < 0.55 * sizes[0]  # first order


def test_the_operators_of_a_product_sequence():
    seq = ProductDeRham(_section(), 0, FourierFactor((0, 2)))
    mass, full = broken_mass(seq, "hcurl", power=0.0), seq.mass("hcurl")
    gather = [
        np.asarray(seq.spaces[a].connectivity).reshape(-1) for a in ("hcurl", "h1")
    ]
    x = np.random.default_rng(1).standard_normal(seq.n_dofs("hcurl"))
    broken = np.concatenate(
        [np.asarray(v)[g].reshape(-1) for v, g in zip(seq.split("hcurl", x), gather)]
    )
    for mode in range(seq.factor.n_modes):
        np.testing.assert_allclose(
            broken @ np.asarray(mass.apply(mode, xp.asarray(broken))),
            x @ np.asarray(full.apply(mode, xp.asarray(x))),
            rtol=1e-10,
        )
    r = discarded_product(seq, "hcurl", "hdiv", [(1, 0, _out_of_plane, (), "identity")])
    assert r.shape == (len(broken), seq.n_dofs("hdiv"))
    u = np.random.default_rng(2).standard_normal(r.shape[1])
    np.testing.assert_allclose(
        np.asarray(r.apply(1, xp.asarray(u))), r.matrix(1) @ u, atol=1e-12
    )
