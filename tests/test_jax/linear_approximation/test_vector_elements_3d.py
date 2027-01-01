"""Raviart-Thomas and Nédélec on structured hexahedral meshes (3D).

What each test pins, and why it is the smallest case that fails if broken:

* the reference element is dual to the DOFs it claims (moments computed by
  quadrature on the evaluated shape functions, independently of the matrix the
  coefficients were inverted from);
* the DOF counts, on a ``2 x 3 x 2`` mesh so that an axis mix-up changes them;
* conformity on a NON-AFFINE mapped mesh: the normal (RT) or tangential
  (Nédélec) trace is single-valued across a face of each orientation, and the
  other components do jump (an identity mapping cannot tell the two Piola maps
  apart: both are a constant scaling there);
* the boundary DOFs carry the trace they claim: zeroing them kills ``u.n``
  (RT) or ``n x u`` (Nédélec) on that side only;
* the de Rham sequence: ``grad Q_{k+1} in N_k``, ``curl N_k in RT_k``,
  ``div RT_k in DQ_k``, through the global (glued) spaces, so a wrong sign or
  a wrong DOF makes the projection error O(1) instead of round-off;
* RT_k and N_k are the B-spline de Rham spaces of degree ``k+1`` and
  regularity 0 (same space, another basis): the two L2 projections coincide;
* rates: L2 projection, ``u - grad div u = f`` (RT) and
  ``curl curl u + u = f`` (Nédélec) converge at order ``k+1`` on 2 and 4 cells
  per direction.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    _reference_vector_shape_functions,
    lagrange_space,
    local_nedelec_basis,
    local_rt_basis,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    DiscontinuousDofMap,
    EdgeDofMap,
    FaceDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm

DIM = 3
xp = scimba.xp


def _identity():
    return Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def _curved():
    """``(x + 0.2 y^2, y + 0.1 z^2, z)``: non-affine cells, closed-form inverse."""

    def forward(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        return xp.stack([x + 0.2 * y * y, y + 0.1 * z * z, z], axis=-1)

    def inverse(q):
        z = q[..., 2]
        y = q[..., 1] - 0.1 * z * z
        return xp.stack([q[..., 0] - 0.2 * y * y, y, z], axis=-1)

    return Mapping(mappings=[InvertibleFunction(forward, inverse)])


def _mesh(n_cells, quad, mapping=None):
    return Mesh(
        dim=DIM,
        n_cells=tuple(n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=quad),
        mapping=mapping if mapping is not None else _identity(),
    )


def _space(kind, order, mesh):
    function, layout_of = {
        "rt": (local_rt_basis, rt_dof_layout),
        "nedelec": (local_nedelec_basis, nedelec_dof_layout),
    }[kind]
    layout = layout_of(order, DIM)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        local_basis=LocalBasis(function, order=order, out_dim=DIM),
        basis_type="field",
        dof_layout=layout,
    )
    return VariablesVectorElement(basis=basis, nb_variables=DIM)


def _random_dofs(variables, seed=0):
    key = scimba.random.key(seed)
    return scimba.random.normal(key, variables.dofsl.shape)


def _cell_of(mesh, x):
    return mesh.locate(x[None, :])[0][0]


def _field(variables, dofsl):
    """``x -> u_h(x)`` for one point, located; differentiable in ``x``."""

    def u(x):
        cell = _cell_of(variables.mesh, x)
        out = type(variables).local_expansion_pure(variables, dofsl, cell, x)
        return out.reshape(-1)

    return u


def _sample_points(n_cells, per_cell=3, seed=1):
    """``per_cell`` random points in every cell (none on a face)."""
    rng = np.random.default_rng(seed)
    n = np.asarray(n_cells)
    corners = np.stack(
        np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), axis=-1
    ).reshape(-1, DIM)
    offsets = rng.uniform(0.1, 0.9, (corners.shape[0], per_cell, DIM))
    return xp.asarray(((corners[:, None, :] + offsets) / n).reshape(-1, DIM))


# -- The reference element --------------------------------------------------


def _legendre(j):
    return np.polynomial.Legendre.basis(j, domain=[0.0, 1.0])


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def test_reference_element_is_dual_to_its_dofs(kind, order):
    """``sigma_m(phi_i) = delta_mi``, the moments taken by Gauss quadrature.

    The local numbering this pins is the one the DOF maps (and the unstructured
    maps to come) rely on; see the basis NOTES.md.
    """
    k = order
    g, w = np.polynomial.legendre.leggauss(k + 3)
    g, w = 0.5 * (g + 1.0), 0.5 * w

    def phi(points):  # (n, 3) -> (n, nb, 3)
        return np.asarray(
            scimba.vmap(lambda p: _reference_vector_shape_functions(p, k, kind))(
                xp.asarray(points)
            )
        )

    def surface(axis, coord):  # points and weights on a face
        t1, t2 = (d for d in range(DIM) if d != axis)
        a, b = np.meshgrid(g, g, indexing="ij")
        pts = np.zeros((a.size, DIM))
        pts[:, axis], pts[:, t1], pts[:, t2] = coord, a.ravel(), b.ravel()
        return pts, np.outer(w, w).ravel(), (t1, t2)

    rows = []
    if kind == "rt":
        for axis in range(DIM):
            for coord, normal in ((0.0, -1.0), (1.0, 1.0)):
                pts, ww, (t1, t2) = surface(axis, coord)
                values = phi(pts)[:, :, axis] * normal
                for i in range(k + 1):
                    for j in range(k + 1):
                        q = _legendre(i)(pts[:, t1]) * _legendre(j)(pts[:, t2])
                        rows.append((ww * q) @ values)
    else:
        for a in range(DIM):
            b, c = (d for d in range(DIM) if d != a)
            for s_b in (0.0, 1.0):
                for s_c in (0.0, 1.0):
                    pts = np.zeros((g.size, DIM))
                    pts[:, a], pts[:, b], pts[:, c] = g, s_b, s_c
                    values = phi(pts)[:, :, a]
                    for j in range(k + 1):
                        rows.append((w * _legendre(j)(g)) @ values)
        for axis in range(DIM):
            for coord in (0.0, 1.0):
                pts, ww, (t1, t2) = surface(axis, coord)
                for comp, (n1, n2) in ((t1, (k + 1, k)), (t2, (k, k + 1))):
                    values = phi(pts)[:, :, comp]
                    for i in range(n1):
                        for j in range(n2):
                            q = _legendre(i)(pts[:, t1]) * _legendre(j)(pts[:, t2])
                            rows.append((ww * q) @ values)
    a, b, c = np.meshgrid(g, g, g, indexing="ij")
    pts = np.stack([a.ravel(), b.ravel(), c.ravel()], axis=1)
    ww = np.einsum("i,j,k->ijk", w, w, w).ravel()
    values = phi(pts)
    for comp in range(DIM):
        own, other = (k - 1, k) if kind == "rt" else (k, k - 1)
        counts = [own + 1 if d == comp else other + 1 for d in range(DIM)]
        for idx in np.ndindex(*counts):
            q = np.prod([_legendre(idx[d])(pts[:, d]) for d in range(DIM)], axis=0)
            rows.append((ww * q) @ values[:, :, comp])

    layout = (rt_dof_layout if kind == "rt" else nedelec_dof_layout)(k, DIM)
    duality = np.stack(rows)
    assert duality.shape == (layout.nb_local_dofs(DIM),) * 2
    # Measured 0 (k = 0), 6e-15 (RT_1) and 2e-14 (N_1, cond(V) ~4e3).
    np.testing.assert_allclose(duality, np.eye(duality.shape[0]), atol=1e-11)


# -- DOF counts and maps -----------------------------------------------------


@pytest.mark.parametrize("order", [0, 1])
def test_dof_counts_on_an_anisotropic_grid(order):
    """Faces, edges and cells counted per axis on ``2 x 3 x 2``: a transposed
    axis anywhere changes the totals."""
    k, (nx, ny, nz) = order, (2, 3, 2)
    mesh = _mesh((nx, ny, nz), 2)
    n_cells = nx * ny * nz
    n_faces = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1)
    n_edges = nx * (ny + 1) * (nz + 1) + (nx + 1) * ny * (nz + 1)
    n_edges += (nx + 1) * (ny + 1) * nz

    rt = _space("rt", k, mesh)
    assert rt.n_nodes_total == n_faces * (k + 1) ** 2 + n_cells * 3 * k * (k + 1) ** 2
    assert rt._dof_map_class is FaceDofMap

    ned = _space("nedelec", k, mesh)
    expected = n_edges * (k + 1) + n_faces * 2 * k * (k + 1)
    assert ned.n_nodes_total == expected + n_cells * 3 * k * k * (k + 1)
    assert ned._dof_map_class is EdgeDofMap
    # Every global DOF is read by some cell.
    for space in (rt, ned):
        used = np.unique(np.asarray(space.connectivity))
        assert used.size == space.n_nodes_total


def _jumps(variables, dofsl, axis, mapping):
    """Normal and tangential jumps across the logical face ``x_axis = 1/2``."""
    rng = np.random.default_rng(3)
    logical = rng.uniform(0.1, 0.9, (6, DIM))
    logical[:, axis] = 0.5
    eps = np.zeros(DIM)
    eps[axis] = 1e-9
    forward = mapping.local_mapping
    left = forward(xp.asarray(logical - eps))
    right = forward(xp.asarray(logical + eps))
    u = scimba.vmap(_field(variables, dofsl))
    jump = np.asarray(u(right) - u(left))
    scale = float(np.abs(np.asarray(u(left))).max())

    # Physical normal: row `axis` of dF^-1; tangents: the other columns of dF.
    jac = np.asarray(
        scimba.vmap(scimba.jacfwd(lambda p: forward(p[None])[0]))(xp.asarray(logical))
    )
    normal = np.linalg.inv(jac)[:, axis, :]
    tangents = [jac[:, :, d] for d in range(DIM) if d != axis]
    normal_jump = np.abs(np.einsum("pi,pi->p", jump, normal)).max() / scale
    tangential_jump = (
        max(np.abs(np.einsum("pi,pi->p", jump, t)).max() for t in tangents) / scale
    )
    return normal_jump, tangential_jump


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def test_conformity_across_faces_of_a_curved_mesh(kind, order):
    """The constrained trace is single-valued, the other one jumps.

    On a non-affine mapping, so that a swapped Piola map (or a wrong Jacobian)
    breaks it; across a face of every orientation, so that a per-axis slip in
    the DOF map does too. Measured: continuous trace 1e-9 to 4e-8 relative (the
    1e-9 offset times a derivative), the free one 0.07 to 3. Swapping the Piola
    map of Nédélec_0 for the contravariant one gives a tangential jump of 0.07
    to 0.3; all RT signs set to +1 a normal jump of 0.5 to 1.4.
    """
    mapping = _curved()
    variables = _space(kind, order, _mesh((2, 2, 2), order + 2, mapping))
    dofsl = _random_dofs(variables)
    for axis in range(DIM):
        normal_jump, tangential_jump = _jumps(variables, dofsl, axis, mapping)
        continuous, free = (
            (normal_jump, tangential_jump)
            if kind == "rt"
            else (tangential_jump, normal_jump)
        )
        assert continuous < 1e-6, (axis, continuous)
        assert free > 1e-2, (axis, free)


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("side", ["boundary", "west"])
def test_boundary_dofs_carry_the_constrained_trace(kind, side):
    """Zeroing ``boundary_dofs(side)`` zeroes ``u.n`` (RT) or ``n x u`` (Nédélec)
    on that side and on no other.

    Order 1, so that face moments (Nédélec) and several moments per face (RT)
    are both involved.
    """
    variables = _space(kind, 1, _mesh((2, 2, 2), 3))
    bnd = variables.boundary_dofs(side)
    assert np.unique(bnd).size == bnd.size
    dofsl = scimba.at(_random_dofs(variables))[xp.asarray(bnd)].set(0.0)
    u = scimba.vmap(_field(variables, dofsl))
    rng = np.random.default_rng(4)

    names = {(0, 0.0): "west", (0, 1.0): "east", (1, 0.0): "south"}
    names.update({(1, 1.0): "north", (2, 0.0): "bottom", (2, 1.0): "top"})
    for (axis, coord), name in names.items():
        points = rng.uniform(0.05, 0.95, (8, DIM))
        points[:, axis] = coord
        values = np.asarray(u(xp.asarray(points)))
        constrained = (
            values[:, axis]
            if kind == "rt"
            else values[:, [d for d in range(DIM) if d != axis]]
        )
        trace = np.abs(constrained).max()
        if side in ("boundary", name):
            assert trace < 1e-12, name
        else:
            assert trace > 1e-3, name


# -- The de Rham sequence ----------------------------------------------------


def _projection_gap(variables, f, n_cells):
    """Max relative pointwise gap between ``f`` and its L2 projection.

    ``f`` maps one point; ``VariablesFE.project`` takes it batched.
    """
    variables.project(scimba.vmap(f) if isinstance(variables, VariablesFE) else f)
    points = _sample_points(n_cells)
    got = np.asarray(variables.evaluate(points)).reshape(points.shape[0], -1)
    want = np.asarray(scimba.vmap(f)(points)).reshape(points.shape[0], -1)
    return np.abs(got - want).max() / np.abs(want).max()


N_DERHAM = (2, 2, 2)


@pytest.mark.parametrize("order", [1])
def test_curl_of_nedelec_lies_in_raviart_thomas(order):
    """``curl N_k in RT_k``: the curl of a tangentially continuous field has a
    continuous normal trace. Measured 3e-16 (k = 0) and 2e-15 (k = 1); with two
    local edges swapped in the edge map, 0.47."""
    mesh = _mesh(N_DERHAM, order + 3)
    nedelec = _space("nedelec", order, mesh)
    u = _field(nedelec, _random_dofs(nedelec))

    def curl(x):
        jac = scimba.jacfwd(u)(x)
        return xp.stack(
            [jac[2, 1] - jac[1, 2], jac[0, 2] - jac[2, 0], jac[1, 0] - jac[0, 1]]
        )

    gap = _projection_gap(_space("rt", order, mesh), curl, N_DERHAM)
    assert gap < 1e-9


@pytest.mark.parametrize("order", [1])
def test_divergence_of_raviart_thomas_lies_in_discontinuous_q(order):
    """``div RT_k = DQ_k``: what makes RT_k / DQ_k the mixed pair. Measured
    4e-16 (k = 0) and 4e-15 (k = 1)."""
    mesh = _mesh(N_DERHAM, order + 3)
    rt = _space("rt", order, mesh)
    u = _field(rt, _random_dofs(rt))

    def divergence(x):
        return xp.trace(scimba.jacfwd(u)(x))[None]

    dq = lagrange_space(
        mesh, order, by_logical=False, dof_map=DiscontinuousDofMap, value_equal=True
    )
    assert _projection_gap(dq, divergence, N_DERHAM) < 1e-9


# -- Against the B-spline de Rham spaces ------------------------------------


def _smooth_field(x):
    return xp.stack(
        [
            xp.sin(2.0 * x[1]) * xp.cos(x[2]) + x[0] ** 2,
            xp.exp(0.5 * x[0]) * x[2],
            xp.cos(x[0] + x[1]) + x[2] ** 3,
        ]
    )


# -- Rates -------------------------------------------------------------------


def _relative_l2(variables, exact, n, per_cell=3):
    grid = (np.arange(per_cell * n) + 0.5) / (per_cell * n)
    points = xp.asarray(
        np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, DIM)
    )
    got = np.asarray(variables.evaluate(points)).reshape(points.shape[0], -1)
    want = np.asarray(scimba.vmap(exact)(points)).reshape(points.shape[0], -1)
    return np.linalg.norm(got - want) / np.linalg.norm(want)


def _rate(errors):
    return float(np.log2(errors[0] / errors[1]))


def _bump(x):
    return xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1]) * xp.sin(np.pi * x[2])


def _hdiv_problem():
    """``u = (bump, 0, 0)``: ``u.n = 0`` on the whole boundary."""

    def u_exact(x):
        return scimba.at(xp.zeros(DIM))[0].set(_bump(x))

    def source(x):
        divergence = lambda y: xp.trace(scimba.jacfwd(u_exact)(y))  # noqa: E731
        return u_exact(x) - scimba.grad(divergence)(x)

    return u_exact, HdivWeakForm(dim=DIM, f=source)


def _hcurl_problem():
    """``u = (0, 0, sin(pi x) sin(pi y) cos(pi z))``: ``n x u = 0`` on the boundary.

    z-dependent, as the ``fem_convergence`` benchmark explains: a z-independent
    one is reproduced exactly by the reduced factor.
    """

    def u_exact(x):
        value = xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1]) * xp.cos(np.pi * x[2])
        return scimba.at(xp.zeros(DIM))[2].set(value)

    field = ParamFieldFunction({"x": DIM, "mu": 0}, lambda _p, x: u_exact(x), "x")
    curl_curl = field.curl("x").curl("x")
    return u_exact, HcurlWeakForm(dim=DIM, f=lambda x: u_exact(x) + curl_curl(None, x))
