"""The spline H(div) / H(curl) spaces: are they the spaces they claim to be?

Convergence lives in the ``fem_convergence`` benchmark; what is pinned here is
what a rate would not catch -- the degree pattern, the DOF count, and above all
the conformity, which has to hold on ONE component and fail on the other.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    bspline_derham_nb_basis,
    bspline_derham_spaces,
    bspline_n_functions,
    local_bspline_derham_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDerhamDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

DIM = 2


def _mesh(n_cells, quad_order, dim=DIM):
    return Mesh(
        dim=dim,
        n_cells=(n_cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _spline_space(mesh, order, regularity, kind):
    dim = mesh.dim
    basis = AnalyticBasis(
        nb_basis=bspline_derham_nb_basis(order, regularity, dim, kind),
        out_dim=dim,
        mesh=mesh,
        local_basis=lambda y, i, m: local_bspline_derham_basis(
            y, i, m, order=order, regularity=regularity, out_dim=dim, kind=kind
        ),
        basis_type="field",
        spline_order=order,
        spline_regularity=regularity,
        spline_kind=kind,
    )
    return VariablesVectorElement(
        basis=basis, nb_variables=dim, dof_map=BSplineDerhamDofMap
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("order", [1, 3])
def test_the_degree_is_full_in_the_direction_the_space_is_named_for(order, dim):
    """The one rule the whole construction rests on, in both spaces.

    H(div) keeps degree ``p`` in the direction its component is normal to --
    that is the continuous one, hence the single-valued normal trace. H(curl)
    is the exact opposite. Getting this backwards produces a perfectly smooth,
    entirely plausible, non-conforming basis, which is why it is pinned rather
    than left to the convergence table.

    The rule never mentions the dimension, which is why 3D needed no second
    implementation; pinned in both so that a future 3D-specific branch cannot
    creep in unnoticed.
    """
    for component, (orders, regularities) in enumerate(
        bspline_derham_spaces(order, order - 1, dim, "hdiv")
    ):
        for d in range(dim):
            expected = order if d == component else order - 1
            assert orders[d] == expected
            assert regularities[d] == expected - 1

    for component, (orders, _) in enumerate(
        bspline_derham_spaces(order, order - 1, dim, "hcurl")
    ):
        for d in range(dim):
            assert orders[d] == (order - 1 if d == component else order)


@pytest.mark.parametrize("kind", ["hdiv", "hcurl"])
@pytest.mark.parametrize("dim", [2, 3])
def test_the_dof_count_is_the_sum_of_one_window_per_component(kind, dim):
    """Global count from the map matches the tensor sizes, per component."""
    n_cells = 4 if dim == 2 else 2
    order, regularity = 3, 2
    variables = _spline_space(_mesh(n_cells, 6, dim), order, regularity, kind)
    expected = sum(
        int(
            np.prod(
                [
                    bspline_n_functions(n_cells, orders[d], regularities[d], True)
                    for d in range(dim)
                ]
            )
        )
        for orders, regularities in bspline_derham_spaces(order, regularity, dim, kind)
    )
    assert variables.n_nodes_total == expected


@pytest.mark.parametrize("dim", [2, 3])
def test_the_lowest_order_count_is_the_number_of_faces_and_of_edges(dim):
    """``p = 1, r = 0`` recovers RT_0 and Nédélec_0, and the counts prove it.

    Their DOFs are one per face and one per edge respectively, so the totals
    are pure mesh topology and owe nothing to the spline construction --
    which is what makes them worth checking against it:

    * 2D, n x n:      faces 2n(n+1),      edges 2n(n+1)   (edges ARE faces)
    * 3D, n x n x n:  faces 3n^2(n+1),    edges 3n(n+1)^2

    In 2D the two agree, so only 3D separates them -- and it separates them by
    a factor that grows with n, which no off-by-one could imitate.
    """
    n = 4 if dim == 2 else 3
    faces = 2 * n * (n + 1) if dim == 2 else 3 * n * n * (n + 1)
    edges = 2 * n * (n + 1) if dim == 2 else 3 * n * (n + 1) * (n + 1)

    assert _spline_space(_mesh(n, 4, dim), 1, 0, "hdiv").n_nodes_total == faces
    assert _spline_space(_mesh(n, 4, dim), 1, 0, "hcurl").n_nodes_total == edges


def _jump_across_the_face_at_one_third(variables, seed=0):
    """Components of ``[u_h]`` across the interior face normal to x, relative."""
    dim = variables.mesh.dim
    key = scimba.random.key(seed)
    variables.dofsl = scimba.random.normal(key, variables.dofsl.shape)

    # Straddle the face by far less than a cell: what remains at eps -> 0 is a
    # genuine jump, whereas a continuous field contributes only 2 eps u'.
    eps = 1e-10
    others = scimba.xp.linspace(0.2, 0.8, 5)
    columns = [scimba.xp.full_like(others, 1.0 / 3.0)] + [others] * (dim - 1)
    left = scimba.at(scimba.xp.stack(columns, axis=1))[:, 0].add(-eps)
    right = scimba.at(scimba.xp.stack(columns, axis=1))[:, 0].add(eps)

    values = variables.evaluate(left)
    jump = variables.evaluate(right) - values
    return np.abs(np.asarray(jump)).max(axis=0) / float(scimba.xp.abs(values).max())


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["hdiv", "hcurl"])
def test_at_zero_regularity_the_right_components_are_continuous(kind, dim):
    """Conformity, and the half of it a one-sided check would miss.

    Across a face normal to x, an H(div) field must have a single-valued ``u_x``
    and is FREE to jump in the others; H(curl) is the complementary statement --
    the TANGENTIAL components are single-valued and the normal one jumps.
    Asserting only the continuity would pass for a space continuous in all of
    them, which is a strictly smaller space whose extra constraint costs a
    constant rather than a rate, so no convergence table would report it. Hence
    the jump is asserted too.

    ⚠ Written first as "H(div) has one continuous component, H(curl) has one
    too", which is right in 2D and wrong in 3D: H(curl) has ``dim - 1`` of
    them. The 2D case cannot tell "the tangential one" from "all but the normal
    one" -- there is only one of each -- so the 3D run is what fixed the
    statement, not a review of it.

    At ``r = 0``, where the reduced factor is ``S^{p-1,-1}``: this is the
    regularity at which the two spaces genuinely differ from H1.
    """
    variables = _spline_space(_mesh(3, 5, dim), 2, 0, kind)
    jump = _jump_across_the_face_at_one_third(variables)

    # The face is normal to x, so component 0 is the normal one.
    if kind == "hdiv":
        continuous, jumping = [0], list(range(1, dim))
    else:
        continuous, jumping = list(range(1, dim)), [0]

    # Six orders apart: the continuous side sits at the round-off of a
    # 1e-10 offset, the jumping one near the field's own size.
    assert max(jump[c] for c in continuous) < 1e-7
    assert min(jump[c] for c in jumping) > 1e-2


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["hdiv", "hcurl"])
def test_at_maximal_continuity_every_component_is_continuous(kind, dim):
    """Measured, and not what "H(div) lets the tangential component jump" suggests.

    At ``r = p - 1`` the reduced factor is ``S^{p-1,p-2}``, still continuous for
    ``p >= 2``, so EVERY component is single-valued and the space sits inside
    H1. Nothing is wrong: H(div) conformity is a lower bound on smoothness, and
    an isogeometric space routinely exceeds it. Pinned because the natural
    reading of the previous test -- "the tangential component jumps" -- is true
    only at ``r = 0``, and a future reader checking it at maximal continuity
    would think the construction broken.
    """
    variables = _spline_space(_mesh(3, 5, dim), 2, 1, kind)
    jump = _jump_across_the_face_at_one_third(variables)
    assert jump.max() < 1e-7


def test_degree_zero_is_refused_because_a_component_would_vanish():
    """``p = 0`` has no de Rham space: reducing takes a factor below degree 0."""
    with pytest.raises(ValueError, match="p >= 1"):
        bspline_derham_spaces(0, -1, DIM, "hdiv")


def test_the_map_says_what_it_needs_rather_than_guessing():
    """A vector count is a SUM of tensor products, so it cannot be inverted."""
    mesh = _mesh(4, 4)
    basis = AnalyticBasis(
        nb_basis=4,
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: scimba.xp.zeros((4, DIM)),
        basis_type="field",
    )
    with pytest.raises(ValueError, match="spline_order"):
        BSplineDerhamDofMap(basis)
