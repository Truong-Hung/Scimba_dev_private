"""The product sequence section x periodic factor (``basis/product_derham.py``).

* exactness ``C G = 0`` and ``Dv C = 0`` mode by mode, both factors, curved
  section;
* the interpolations commute with the physical gradient, curl and divergence
  of the torus (metric, orientation and factor together);
* the interpolation of a smooth field is close to it at points, and the masses
  give its L2 norm over the torus;
* the transposes are exact and ``matrix`` is ``apply``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.moment_projection import (
    product_projection,
)
from scimba_jax.linear_approximation.basis.periodic_factor import (
    FourierFactor,
    LagrangeDGFactor,
)
from scimba_jax.linear_approximation.basis.product_derham import ProductDeRham
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk

xp = scimba.xp
R0 = 3.0


def _turned(x, u):
    return xp.stack([-u[1], u[0]]) * (1.0 + 0.3 * x[0])


def section(n=1, quad=6):
    macro = macro_mesh_ogrid_disk(n=n, order=2)
    return UnstructuredMesh(
        np.asarray(macro.nodes) + np.array([R0, 0.0]),
        np.asarray(macro.cells),
        UnitSquareTensorized(dim=2, order=quad),
        order=2,
    )


@pytest.fixture(scope="module", params=["fourier", "fe"])
def sequence(request):
    if request.param == "fourier":
        factor = FourierFactor((0, 2))
    else:
        factor = LagrangeDGFactor(5, 1)
    return ProductDeRham(section(), 0 if request.param == "fourier" else 1, factor)


def test_the_complex_is_exact(sequence):
    g, c, d = sequence.gradient(), sequence.curl(), sequence.divergence()
    for mode in range(sequence.factor.n_modes):
        gm, cm, dm = g.matrix(mode), c.matrix(mode), d.matrix(mode)
        assert abs(cm @ gm).max() < 1e-10 * abs(cm).max() * abs(gm).max()
        assert abs(dm @ cm).max() < 1e-10 * abs(dm).max() * abs(cm).max()


def test_the_derivatives_are_the_named_ones_on_rectangles():
    """On rectangles at ``k = 0`` the curl of ``RT_0`` is zero: it fitted the ``L2``
    target with a zero matrix and was taken for the divergence."""
    nodes = np.array([[3.0 + i, j] for i in range(3) for j in range(3)], dtype=float)
    cells = [[a, a + 1, a + 3, a + 4] for a in (0, 1, 3, 4)]
    mesh = UnstructuredMesh(
        nodes, np.array(cells), UnitSquareTensorized(dim=2, order=3), order=1
    )
    seq = ProductDeRham(mesh, 0, FourierFactor((1,)), radius_axis=None)
    div = seq._derivative_2d("hdiv", "l2")
    curl = seq._derivative_2d("hcurl", "l2")
    for matrix in (div, curl):
        assert len(matrix.rows) == 16
        np.testing.assert_allclose(np.abs(np.asarray(matrix.values)), 1.0, atol=1e-10)
    with pytest.raises(ValueError, match="no derivative 'grad'"):
        from scimba_jax.linear_approximation.basis.derham import (
            local_discrete_derivative,
        )

        local_discrete_derivative(seq.spaces["hdiv"], seq.spaces["l2"], operator="grad")


def test_products_transposes_and_matrices_agree(sequence):
    c, rng = sequence.curl(), np.random.default_rng(0)
    x, y = rng.standard_normal(c.shape[1]), rng.standard_normal(c.shape[0])
    mode = sequence.factor.n_modes - 1
    product = np.asarray(c.apply(mode, xp.asarray(x)))
    np.testing.assert_allclose(product, c.matrix(mode) @ x, atol=1e-10)
    adjoint = np.asarray(c.transpose(mode, xp.asarray(y)))
    np.testing.assert_allclose(adjoint @ x, y @ product, rtol=1e-10)


# -- physical fields on the torus: n = 2 in phi ---------------------------------------


def _f(x, phi):
    return (xp.sin(x[0]) * x[1] * xp.cos(2 * phi) + x[0] * x[1] ** 2)[None]


def _grad_f(x, phi):
    dr = xp.cos(x[0]) * x[1] * xp.cos(2 * phi) + x[1] ** 2
    dz = xp.sin(x[0]) * xp.cos(2 * phi) + 2 * x[0] * x[1]
    dphi = -2 * xp.sin(x[0]) * x[1] * xp.sin(2 * phi) / x[0]
    return xp.stack([dr, dz, dphi])


def _field(x, phi):
    c, s, o = xp.cos(2 * phi), xp.sin(2 * phi), xp.ones_like(phi)
    return xp.stack([x[1] * c * x[0], x[0] ** 2 * s + x[1] * o, x[0] * x[1] * c])


def _curl_field(x, phi):
    """Right-handed ``(R, Z, phi)``: ``(curl E)_R = d_Z E_phi - d_phi E_Z / R``..."""
    c, s = xp.cos(2 * phi), xp.sin(2 * phi)
    curl_r = x[0] * c - 2 * x[0] * c
    curl_z = -2 * x[1] * s - 2 * x[1] * c
    curl_phi = 2 * x[0] * s - x[0] * c
    return xp.stack([curl_r, curl_z, curl_phi])


def _div_field(x, phi):
    c, s = xp.cos(2 * phi), xp.sin(2 * phi)
    return (2 * x[1] * c + xp.ones_like(phi) - 2 * x[1] * s)[None]


def test_the_interpolations_commute_with_the_torus_derivatives():
    """Fourier factor: exact in phi; measured 3e-7 (the section's quadrature)."""
    seq = ProductDeRham(section(), 0, FourierFactor((0, 2)))
    cases = [
        (seq.gradient(), "h1", _f, "hcurl", _grad_f),
        (seq.curl(), "hcurl", _field, "hdiv", _curl_field),
        (seq.divergence(), "hdiv", _field, "l2", _div_field),
    ]
    for op, source, f, target, df in cases:
        left = scimba.vmap(op.apply)(xp.arange(2), seq.interpolate(source, f))
        right = seq.interpolate(target, df)
        assert xp.abs(left - right).max() < 1e-5 * xp.abs(right).max(), source


def test_the_fe_factor_commutes_with_its_derivative():
    factor = LagrangeDGFactor(6, 1)
    f = np.sin(factor.points) + 0.3 * np.cos(3 * factor.points)
    df = np.cos(factor.points) - 0.9 * np.sin(3 * factor.points)
    c = factor.analyse(f, "s")
    d = np.einsum("nab,nb->na", factor.real_symbol("derivative"), c)
    # the moments of df by Gauss quadrature (5 points on cells of length 1.05)
    np.testing.assert_allclose(d, factor.analyse(df, "d"), atol=1e-8)
    phi = np.linspace(0.0, 6.0, 7)
    values = np.einsum("nw,nwf->f", c, factor.synthesis(phi, "s"))
    exact = np.sin(phi) + 0.3 * np.cos(3 * phi)
    assert np.abs(values - exact).max() < 0.1


def test_point_values_and_masses_of_an_interpolated_field():
    seq = ProductDeRham(section(), 1, FourierFactor((0, 2)))
    points = np.array([[R0 + 0.3, 0.2], [R0 - 0.5, -0.4], [R0, 0.1]])
    phi = np.array([0.3, 1.9])
    w, q = (np.asarray(a) for a in seq.mesh.evaluate_mesh_weights_points())
    w, q = w.reshape(-1), xp.asarray(q.reshape(-1, 2))
    angles = xp.arange(16) * 2 * np.pi / 16
    square = scimba.vmap(lambda a: (_field(a, angles) ** 2).sum(0).mean())(q)
    norm_exact = 2 * np.pi * np.sum(w * np.asarray(q[:, 0] * square))
    for kind in ("hcurl", "hdiv"):
        x = seq.interpolate(kind, _field)
        values = seq.evaluate(kind, x, points, phi)
        at = [np.asarray(_field(xp.asarray(p), xp.asarray(phi))) for p in points]
        exact = np.stack(at, 1)
        assert np.abs(values - exact).max() < 0.1 * np.abs(exact).max()
        mass = seq.mass(kind)
        norm = sum(
            seq.factor.norms[i] * float(x[i] @ mass.apply(i, x[i])) for i in range(2)
        )
        assert abs(norm - norm_exact) < 0.03 * norm_exact


def test_the_carrier_transfers_are_exact_on_curved_cells():
    """One transfer per space from one children table (an array), the density-mapped
    DQ fitted cell by cell: a coarse field and its prolongation agree at points."""
    from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between
    from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy_ogrid_disk

    hierarchy = mesh_hierarchy_ogrid_disk(2, n=1)
    seqs = []
    for level in range(2):
        mesh = UnstructuredMesh.from_macro_mesh(
            hierarchy[level], UnitSquareTensorized(dim=2, order=4)
        )
        seqs.append(ProductDeRham(mesh, 0, FourierFactor((1,)), radius_axis=None))
    coarse, fine = (s.carrier("hdiv") for s in seqs)
    transfer = transfer_between(coarse, fine, np.asarray(hierarchy.children_of(0)))
    rng = np.random.default_rng(0)
    x = xp.asarray(rng.standard_normal(seqs[0].n_dofs("hdiv")))
    y = transfer.prolong(x.reshape(transfer.coarse_example().shape))
    points = np.array([[0.31, 0.2], [-0.5, -0.43], [0.62, 0.1]])
    a = seqs[0].evaluate("hdiv", x[None], points, np.array([0.4]))
    b = seqs[1].evaluate("hdiv", y.reshape(1, -1), points, np.array([0.4]))
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_the_operators_between_two_degrees():
    """``P`` from ``RT_0 x DQ_0`` into the ``V1`` of the next degree: rectangular, its
    transpose exact; its curl is divergence free; another section is refused."""
    mesh, factor = section(quad=8), FourierFactor((0, 1))
    low, high = (ProductDeRham(mesh, k, factor) for k in (0, 1))
    turn_2d = product_projection(low.spaces["hdiv"], high.spaces["hcurl"], _turned)
    cross = high.operator("hcurl", "hdiv", [(0, 0, turn_2d, "average")], source=low)
    assert cross.shape == (high.n_dofs("hcurl"), low.n_dofs("hdiv"))
    curl_cross = high.curl() @ cross
    rng = np.random.default_rng(0)
    for mode in (0, 1):
        u = rng.standard_normal(cross.shape[1])
        e = rng.standard_normal(cross.shape[0])
        left = e @ np.asarray(cross.apply(mode, xp.asarray(u)))
        right = u @ np.asarray(cross.transpose(mode, xp.asarray(e)))
        np.testing.assert_allclose(left, right, rtol=1e-12)
        b = curl_cross.matrix(mode) @ u
        assert abs(high.divergence().matrix(mode) @ b).max() < 1e-9 * abs(b).max()
    with pytest.raises(ValueError, match="share their section"):
        high.operator("hcurl", "hdiv", [], source=ProductDeRham(section(), 0, factor))
