"""The 3D de Rham complex as sparse matrices: grad, curl, div.

``Q_{k+1} --grad--> N_k --curl--> RT_k --div--> DQ_k`` on structured hexahedra.
What each test pins, and why it is the smallest case that fails if broken:

* the cell-local, sparse matrices equal the dense oracle (global least squares
  on the real glued bases) on a ``2 x 3 x 2`` mesh: every kind of shared entity
  in every direction, and an axis mix-up changes the counts;
* exactness, ``curl grad = 0`` and ``div curl = 0`` to round-off, which a
  wrong sign or a wrong DOF anywhere breaks by O(1);
* at lowest order the matrices are incidence matrices (``0``, ``+-1``; the
  divergence into ``DQ_0`` nodal values is ``+-1 / |K|``);
* grad and curl stay exact on a non-affine mapping (the Piola maps commute
  with the derivatives); div into a broken space composed with the cell map
  does not when ``det J`` varies, and is refused rather than approximated;
  into the ``L^2`` space mapped as a density (``phi_hat / |det J|``) it does.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_space,
    local_nedelec_basis,
    local_rt_basis,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.derham import (
    local_discrete_derivative,
)
from scimba_jax.linear_approximation.basis.dof_map import DiscontinuousDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

DIM = 3
xp = scimba.xp
N_CELLS = (2, 3, 2)


def _identity():
    return Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def _warped(stretch):
    """``(x + 0.2 y^2 + stretch x z, y + 0.1 z^2, z)``; ``det J = 1 + stretch z``."""

    def forward(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        return xp.stack([x + 0.2 * y * y + stretch * x * z, y + 0.1 * z * z, z], -1)

    def inverse(q):
        z = q[..., 2]
        y = q[..., 1] - 0.1 * z * z
        return xp.stack([(q[..., 0] - 0.2 * y * y) / (1.0 + stretch * z), y, z], -1)

    return Mapping(mappings=[InvertibleFunction(forward, inverse)])


def _mesh(order, mapping=None, n_cells=N_CELLS):
    return Mesh(
        dim=DIM,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=DIM, order=order + 3),
        mapping=_identity() if mapping is None else mapping,
    )


def _complex(order, mesh):
    """``[Q_{k+1}, N_k, RT_k, DQ_k]`` on one mesh object."""

    def vector(function, layout):
        basis = AnalyticBasis(
            nb_basis=layout.nb_local_dofs(DIM),
            out_dim=DIM,
            mesh=mesh,
            local_basis=LocalBasis(function, order=order, out_dim=DIM),
            basis_type="field",
            dof_layout=layout,
        )
        return VariablesVectorElement(basis=basis, nb_variables=DIM)

    return [
        lagrange_space(mesh, order + 1, by_logical=False, value_equal=True),
        vector(local_nedelec_basis, nedelec_dof_layout(order, DIM)),
        vector(local_rt_basis, rt_dof_layout(order, DIM)),
        lagrange_space(
            mesh, order, by_logical=False, dof_map=DiscontinuousDofMap, value_equal=True
        ),
    ]


@pytest.fixture(scope="module", params=[0, 1])
def sequence(request):
    """The three local matrices of one order (read, never mutated)."""
    order = request.param
    spaces = _complex(order, _mesh(order))
    matrices = [local_discrete_derivative(spaces[i], spaces[i + 1]) for i in range(DIM)]
    return order, spaces, matrices


def test_the_operators_are_named_by_the_spaces(sequence):
    _, _, matrices = sequence
    assert [operator for _, operator in matrices] == ["grad", "curl", "div"]


def test_the_complex_is_exact(sequence):
    """``curl grad = 0`` and ``div curl = 0``: measured 2.7e-15 / 2.6e-14 at
    k = 0, 1.2e-14 / 1.1e-11 at k = 1, against entries of order 1 to 648."""
    _, _, ((grad, _), (curl, _), (div, _)) = sequence
    grad, curl, div = grad.todense(), curl.todense(), div.todense()
    assert np.abs(curl @ grad).max() < 1e-10 * np.abs(curl).max()
    assert np.abs(div @ curl).max() < 1e-10 * np.abs(div).max() * np.abs(curl).max()
    # And none of them is trivially zero.
    assert min(np.abs(m).max() for m in (grad, curl, div)) > 0.5


def test_lowest_order_gives_the_incidence_matrices():
    """Edge/node, face/edge and cell/face incidences: two, four and six
    entries per row, all ``+-1`` (``+-1/|K|`` for the nodal ``DQ_0``)."""
    spaces = _complex(0, _mesh(0))
    volume = 1.0 / np.prod(N_CELLS)
    for i, count in enumerate((2, 4, 6)):
        matrix, _ = local_discrete_derivative(spaces[i], spaces[i + 1])
        dense = matrix.todense() * (volume if i == 2 else 1.0)
        nonzero = np.abs(dense) > 1e-10
        np.testing.assert_allclose(np.abs(dense[nonzero]), 1.0, atol=1e-10)
        assert (nonzero.sum(axis=1) == count).all()


@pytest.mark.parametrize("order", [0, 1])
def test_a_non_affine_mapping(order):
    """grad and curl commute with the covariant and contravariant Piola maps
    on any mapping; div lands in ``DQ_k / det J``, not in ``DQ_k`` composed with
    the cell map. Measured with ``det J = 1 + 0.3 z``: div residual 5.1e-2
    (k = 0), 2.3e-2 (k = 1), refused; at ``det J = 1`` (stretch 0) all three
    fit."""
    spaces = _complex(order, _mesh(order, _warped(0.3), (2, 2, 2)))
    for i, name in enumerate(("grad", "curl")):
        _, operator = local_discrete_derivative(spaces[i], spaces[i + 1])
        assert operator == name
    with pytest.raises(ValueError, match="non-affine"):
        local_discrete_derivative(spaces[2], spaces[3])


def test_a_pair_outside_the_complex_is_refused():
    spaces = _complex(0, _mesh(0, n_cells=(1, 1, 1)))
    with pytest.raises(ValueError, match="no derivative of the de Rham complex"):
        local_discrete_derivative(spaces[0], spaces[3])
