"""Slow runs moved from tests/test_jax/linear_approximation/test_derham_3d.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_derham_3d import (
    DIM,
    _complex,
    _mesh,
    _warped,
    sequence,
)

from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    local_l2_piola_basis,
    local_l2_piola_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.derham import (
    discrete_derivative,
    discrete_gradient,
    local_discrete_derivative,
    local_discrete_gradient,
)
from scimba_jax.linear_approximation.basis.dof_map import DiscontinuousDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE


def bench_the_local_matrices_are_the_dense_oracle(sequence):
    """Measured gaps: 1.4e-14, 6.6e-15, 5.3e-15 (k = 0), 7.0e-14, 4.1e-14,
    1.0e-11 (k = 1; the last scaled by entries up to 648)."""
    _, spaces, matrices = sequence
    for i, (sparse, operator) in enumerate(matrices):
        dense, dense_operator = discrete_derivative(spaces[i], spaces[i + 1])
        assert dense_operator == operator
        scale = max(np.abs(dense).max(), 1.0)
        assert np.abs(sparse.todense() - dense).max() < 1e-10 * scale, operator


@pytest.mark.parametrize("order", [0, 1])
def bench_the_l2_piola_space_closes_the_complex_on_curved_cells(order):
    """``DQ_k / |det J|`` (``local_l2_piola_basis``) holds ``div RT_k`` on the
    mapping where the composed ``DQ_k`` is refused (``det J = 1 + 0.3 z``), and
    ``div curl = 0``. Measured: local against dense 1e-15 / 7e-15, ``div curl``
    4e-15 / 6e-15 (k = 0 / 1)."""
    mesh = _mesh(order, _warped(0.3), (2, 2, 2))
    spaces = _complex(order, mesh)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=LocalBasis(local_l2_piola_basis, order=order, out_dim=1),
        local_basis_by_logical=LocalBasis(
            local_l2_piola_basis_by_logical, order=order, out_dim=1
        ),
    )
    l2 = VariablesFE(basis=basis, nb_variables=1, dof_map=DiscontinuousDofMap)
    div, operator = local_discrete_derivative(spaces[2], l2)
    assert operator == "div"
    dense, _ = discrete_derivative(spaces[2], l2)
    div = div.todense()
    assert np.abs(div - dense).max() < 1e-10 * np.abs(dense).max()
    curl = local_discrete_derivative(spaces[1], spaces[2])[0].todense()
    assert np.abs(div @ curl).max() < 1e-10 * np.abs(div).max() * np.abs(curl).max()


def bench_the_gradient_wrappers_follow_the_complex():
    """``(local_)discrete_gradient`` say ``rotate=True`` for an H(div) target:
    ``rot`` in 2-D, ``curl`` in 3-D."""
    spaces = _complex(0, _mesh(0, n_cells=(1, 2, 1)))
    for function in (discrete_gradient, local_discrete_gradient):
        assert function(spaces[0], spaces[1])[1] is False
        assert function(spaces[1], spaces[2])[1] is True
    with pytest.raises(ValueError, match="needs a vector element"):
        local_discrete_gradient(spaces[2], spaces[3])
