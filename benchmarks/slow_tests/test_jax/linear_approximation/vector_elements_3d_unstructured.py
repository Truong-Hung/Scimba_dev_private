import numpy as np
import pytest
from test_jax.linear_approximation.test_vector_elements_3d_unstructured import (
    DIM,
    _field,
    _hcurl_problem,
    _hdiv_problem,
    _mesh,
    _points_in_cells,
    _projection_gap,
    _random_dofs,
    _rate,
    _relative_l2,
    _smooth_field,
    _solve,
    _space,
    _values_in_cells,
    xp,
)

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.hex_macro_mesh import CUBE_ROTATIONS, macro_mesh_box
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_permuted_box_reproduces_the_box(kind, order):
    """The L2 projections onto the plain and the permuted box are the same
    function. Measured relative gaps 5e-16 / 1.7e-15 (RT_0 / RT_1), 9e-15 /
    1.3e-13 (N_0 / N_1, cond(V) ~4e3). Before ``|det J|`` in the RT Piola map,
    RT gave 0.5 / 0.2 on another turned box (the reflected cells' fluxes
    pointed inward).
    """
    plain = _space(kind, order, _mesh(2, order + 3))
    permuted = _space(kind, order, _mesh(2, order + 3, permute=True))
    plain.project(_smooth_field)
    permuted.project(_smooth_field)
    points = _points_in_cells(plain.mesh)
    a = _values_in_cells(plain, plain.dofsl, points)
    b = _values_in_cells(permuted, permuted.dofsl, points)
    assert np.abs(a - b).max() / np.abs(a).max() < 1e-10


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("side", ["boundary", "top"])
def bench_boundary_dofs_carry_the_constrained_trace(kind, side):
    """Zeroing ``boundary_dofs(side)`` zeroes ``u.n`` (RT) or ``n x u``
    (Nédélec) on that side and on no other. Order 1 (face moments, several per
    face), permuted box; ``top`` named with ``label_boundary``.
    """
    mesh = _mesh(2, 3, permute=True)
    mesh.label_boundary("top", lambda x: x[:, 2] > 1.0 - 1e-9)
    variables = _space(kind, 1, mesh)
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
        others = [d for d in range(DIM) if d != axis]
        constrained = values[:, axis] if kind == "rt" else values[:, others]
        trace = np.abs(constrained).max()
        if side in ("boundary", name):
            assert trace < 1e-12, name
        else:
            assert trace > 1e-3, name


@pytest.mark.parametrize("order", [0, 1])
def bench_gradient_of_lagrange_lies_in_nedelec(order):
    """``grad Q_{k+1} in N_k`` on the permuted curved box: a wrongly oriented
    edge or face moment puts the gradient outside the glued N_k and the
    projection misses it by O(1). Measured 7e-14 (k = 0) and 1.1e-13 (k = 1).
    """
    mesh = _mesh(2, order + 3, permute=True, warp=0.15, geometry=2)
    lagrange = lagrange_space(
        mesh,
        order + 1,
        by_logical=False,
        value_equal=True,
        dof_map=UnstructuredNodalDofMap,
    )
    potential = _field(lagrange, _random_dofs(lagrange))
    gradient = scimba.jacfwd(lambda x: potential(x)[0])
    assert _projection_gap(_space("nedelec", order, mesh), gradient, mesh) < 1e-9


@pytest.mark.parametrize("order", [0, 1])
def bench_curl_of_nedelec_lies_in_raviart_thomas(order):
    """``curl N_k in RT_k`` on the permuted curved box (the contravariant map
    with ``|det J|`` and the neighbour's negated normal together). Measured
    5e-14 (k = 0) and 1.6e-13 (k = 1).
    """
    mesh = _mesh(2, order + 3, permute=True, warp=0.15, geometry=2)
    nedelec = _space("nedelec", order, mesh)
    u = _field(nedelec, _random_dofs(nedelec))

    def curl(x):
        jac = scimba.jacfwd(u)(x)
        return xp.stack(
            [jac[2, 1] - jac[1, 2], jac[0, 2] - jac[2, 0], jac[1, 0] - jac[0, 1]]
        )

    assert _projection_gap(_space("rt", order, mesh), curl, mesh) < 1e-9


@pytest.mark.parametrize("blocks", [(2, 1, 1), (2, 2, 2)])
@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_rotated_patches_reproduce_the_single_box(blocks, kind, order):
    """2 and 8 patches, each in a randomly rotated frame (``CUBE_ROTATIONS``),
    read as an ``UnstructuredMesh`` and refined once (2 cells per patch and
    direction): the L2 projection equals the one on the structured single box
    with the same cells (``FaceDofMap`` / ``EdgeDofMap``). Measured 5e-16 to
    1e-14 relative.

    This is the conforming multi-patch space through the unstructured route
    (``MacroMesh -> UnstructuredMesh``); the ``ConformingBlockFEscheme``
    container glues nodal DOFs only (basis NOTES.md, "Unstructured 3D").
    """
    rng = np.random.default_rng(0)
    rotations = rng.integers(0, len(CUBE_ROTATIONS), int(np.prod(blocks)))
    macro = macro_mesh_box(blocks, rotations=rotations)
    quad = UnitSquareTensorized(dim=DIM, order=order + 3)
    coarse = UnstructuredMesh.from_macro_mesh(macro, quad)
    patches = _space(kind, order, unstructured_mesh_hierarchy(coarse, 2).levels[-1])
    single = _space(
        kind,
        order,
        Mesh(
            dim=DIM,
            n_cells=tuple(2 * b for b in blocks),
            ref_quad=quad,
            mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
        ),
    )
    assert patches.n_nodes_total == single.n_nodes_total
    patches.project(_smooth_field)
    single.project(_smooth_field)
    points = _points_in_cells(patches.mesh)
    got = _values_in_cells(patches, patches.dofsl, points).reshape(-1, DIM)
    want = np.asarray(single.evaluate(points.reshape(-1, DIM)))
    assert np.abs(got - want).max() / np.abs(want).max() < 1e-10


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_solve_converges_and_matches_the_box(kind, order):
    """``u - grad div u = f`` (RT), ``curl curl u + u = f`` (Nédélec), with a
    homogeneous strong trace, through ``EllipticFEscheme``.

    The permuted 2^3 box gives the plain box's solution (measured 7e-16 / 5e-14
    for RT_0 / RT_1, 8e-15 / 9e-13 for N_0 / N_1); 2 -> 4 cells per side on
    the permuted box converge at RT 0.94 / 1.97, Nédélec 1.02 / 2.00 (k = 0 /
    1). Threshold ``k + 1 - 0.25`` (smallest margin 0.19).
    """
    u_exact, weak_form = _hdiv_problem() if kind == "rt" else _hcurl_problem()
    plain = _solve(kind, order, _mesh(2, order + 2), weak_form)
    errors = []
    for n in (2, 4):
        permuted = _solve(kind, order, _mesh(n, order + 2, permute=True), weak_form)
        errors.append(_relative_l2(permuted, u_exact))
        if n == 2:
            points = _points_in_cells(plain.mesh)
            a = _values_in_cells(plain, plain.dofsl, points)
            b = _values_in_cells(permuted, permuted.dofsl, points)
            assert np.abs(a - b).max() / np.abs(a).max() < 1e-10
    assert _rate(errors) > order + 1 - 0.25, errors


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_projection_converges_at_order_k_plus_1(kind, order):
    """On the permuted box, 2 -> 4 cells per side. Measured RT 1.00 / 2.01,
    Nédélec 0.95 / 1.98 (k = 0 / 1). Threshold ``k + 1 - 0.25`` (smallest
    margin 0.2)."""
    errors = []
    for n in (2, 4):
        variables = _space(kind, order, _mesh(n, order + 3, permute=True))
        variables.project(_smooth_field)
        errors.append(_relative_l2(variables, _smooth_field))
    assert _rate(errors) > order + 1 - 0.25, errors
