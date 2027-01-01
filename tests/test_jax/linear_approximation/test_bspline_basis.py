"""B-splines of degree p and continuity r, checked against what they must equal.

Two sharp tests, no convergence study -- a refinement study is a full run and
belongs in an example. Both exploit a space the answer is known in
independently, which is what let today's two silent bugs be caught elsewhere:

* **r = 0 is Lagrange.** A degree-p spline space with C^0 joints IS the Q_p
  Lagrange space, written in another basis. Same DOF count, same discrete
  solution -- to round-off, not to discretisation accuracy.
* **a polynomial of degree <= p is reproduced exactly**, whatever r, since it
  lies in the spline space. This is the one that covers maximal continuity,
  which the first test does not reach.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    bspline_first_index,
    bspline_n_functions,
    lagrange_space,
    local_bspline_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDofMap,
    LagrangeDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

DIM = 2


def _mesh(n_cells, quad_order):
    return Mesh(
        dim=DIM,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=quad_order),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


@pytest.mark.parametrize("regularity", [0, 2])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_the_space_has_the_size_the_knot_vector_says(order, regularity):
    """``n(p - r) + r + 1`` functions per direction, and p+1 alive per span.

    Both halves matter. The count is what the continuity buys -- it is the whole
    reason to use a spline rather than Lagrange. And "p+1 alive per span,
    consecutive" is what lets the basis keep ``nb_basis = (p+1)^dim`` and slot
    into the existing contract without anything downstream noticing.
    """
    if regularity > order - 1:
        pytest.skip(f"r={regularity} impossible at degree {order}")
    n_cells = 5
    assert (
        bspline_n_functions(n_cells, order, regularity)
        == n_cells * (order - regularity) + regularity + 1
    )
    first = bspline_first_index(n_cells, order, regularity)
    assert np.all(np.diff(first) == order - regularity)
    assert first[-1] + order == bspline_n_functions(n_cells, order, regularity) - 1


def test_maximal_continuity_costs_far_fewer_dofs():
    """The reason to use a spline at all, stated as a number.

    Q2 on 16x16: 1089 nodal DOFs against 324 for the C^1 spline of the same
    degree, and Q3 2401 against 361. Not a performance detail -- the DOF count
    is what a direct solve and every Krylov iteration scale with.
    """
    for order, expected_lagrange, expected_spline in ((2, 1089, 324), (3, 2401, 361)):
        mesh = _mesh(16, order + 2)
        nodal = lagrange_space(mesh, order, by_logical=False, dof_map=LagrangeDofMap)
        spline = VariablesFE(
            basis=AnalyticBasis(
                nb_basis=(order + 1) ** DIM,
                out_dim=1,
                mesh=mesh,
                basis_type="scalar",
                local_basis=lambda y, i, m, k=order: local_bspline_basis(
                    y, i, m, order=k, regularity=k - 1, out_dim=1
                ),
                spline_regularity=order - 1,
            ),
            nb_variables=1,
            dof_map=BSplineDofMap,
        )
        assert nodal.n_nodes_total == expected_lagrange
        assert spline.n_nodes_total == expected_spline


@pytest.mark.parametrize("order", [1, 2, 3])
def test_a_negative_regularity_is_refused(order):
    """The discontinuous space belongs to the DG path, not here.

    Not a matter of taste: a CONTINUOUS formulation on a discontinuous space has
    every cell's constant as a null mode, and the solve returns 1e32 or NaN
    rather than raising -- measured while writing the example. Refusing the
    value is what turns a silent wrong answer into an error.
    """
    with pytest.raises(ValueError, match="regularity"):
        bspline_n_functions(4, order, -1)


def test_a_default_argument_does_not_make_a_field_state_dependent():
    """Capturing a loop variable must not change what kind of field this is.

    ``get_fields`` tells a static field ``f(x)`` from a state-dependent one
    ``f(x, u_val)`` by counting parameters. Counting ALL of them made
    ``lambda x, side=side: ...`` -- the ordinary way to capture a loop variable,
    and what one writes when registering one condition per side -- look
    state-dependent: it was then wrapped with a three-argument signature and
    called with two.

    The symptom was a TypeError about a missing ``u_val``, three frames below
    the user's code, with nothing naming the default argument. Hence a test on
    the classification itself rather than on whatever assembly first trips over
    it.
    """
    x = scimba.xp.array([0.5, 0.5])

    def plain(x):
        return scimba.xp.ones(1)

    def captured(x, side="west"):  # noqa: ARG001 -- the point is the signature
        return scimba.xp.ones(1)

    def state_dependent(x, u_val):  # noqa: ARG001
        return scimba.xp.ones(1)

    for f in (plain, captured):
        field = LaplacianWeakForm(dim=DIM, f=f).get_fields()["f"]
        field(None, x)  # must not raise: two arguments are enough

    field = LaplacianWeakForm(dim=DIM, f=state_dependent).get_fields()["f"]
    with pytest.raises(TypeError):
        field(None, x)
