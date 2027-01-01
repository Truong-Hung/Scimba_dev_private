"""Orders in time of the tableaux on an index-2 system (velocity, pressure); run by hand.

The manufactured Navier-Stokes solution of
tests/test_jax/linear_approximation/test_time_discrete_multi_space.py, in the Q2/Q1
space, moving Dirichlet data. Measured 2026-11-24, dt = 1/16 to 1/128 (velocity /
pressure): implicit Euler 1.0 / 1.0, Pareschi-Russo 2.0 / 0.9, TR-BDF2 2.0 / 2.0,
Alexander 2.95 / 0.9, Crank-Nicolson 2.0 / 2.0.
"""

import numpy as np
import pytest
from test_jax.linear_approximation.test_time_discrete_multi_space import (
    WEIGHTS,
    _data,
    _exact,
    _flat,
    _form,
    _spaces,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEschemeMultiSpace,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers import NewtonSolver
from scimba_jax.time_discrete import butcher_tableau as tableaux

xp = scimba.xp


@pytest.mark.parametrize(
    "build, velocity_order, pressure_order",
    [
        (tableaux.build_implicit_euler_tableau, 0.95, 0.95),
        (tableaux.build_pareschi_russo_tableau, 1.95, 0.8),
        (tableaux.build_tr_bdf2_tableau, 1.95, 1.95),
        (tableaux.build_alexander_tableau, 2.8, 0.8),
        (tableaux.build_crank_nicolson_tableau, 1.95, 1.95),
    ],
)
def bench_orders_in_time(build, velocity_order, pressure_order):
    mesh = cartesian_mesh((2, 2), quad_order=4)
    end = 0.5
    u_end, p_end = _exact(mesh, end)
    n_u = int(xp.size(u_end))
    errors = []
    for n_chunks in (1, 2, 4, 8):
        scheme = TimeDiscreteFEschemeMultiSpace(
            _form,
            _spaces(mesh),
            build(),
            end / (8 * n_chunks),
            dirichlet_factory=_data,
            mass_weights=WEIGHTS,
            solver=NewtonSolver(tol=1e-11),
        )
        dofs = _flat(_exact(mesh, 0.0))
        for k in range(n_chunks):
            dofs, _ = scheme.solve(dofs, k * end / n_chunks, 8, no_tqdm=True)
        errors.append(
            (
                float(xp.abs(dofs[:n_u] - u_end.reshape(-1)).max()),
                float(xp.abs(dofs[n_u:] - p_end.reshape(-1)).max()),
            )
        )
    orders = np.log2(np.array(errors)[:-1] / np.array(errors)[1:])
    print(build.__name__, errors, orders)
    assert orders[-1, 0] > velocity_order
    assert orders[-1, 1] > pressure_order


def bench_the_velocity_and_the_pressure_of_tr_bdf2_are_second_order_on_the_unit_case():
    """Moved from the unit test: dt and dt / 2 on the 2 x 2 mesh, second order."""
    from test_jax.linear_approximation.test_time_discrete_multi_space import (
        _tr_bdf2_case,
    )

    _, _, _, run, errors = _tr_bdf2_case()
    coarse, _ = run(1)
    fine, _ = run(2)
    for e_coarse, e_fine in zip(errors(coarse), errors(fine)):
        assert e_fine < 1e-2
        assert np.log2(e_coarse / e_fine) > 1.8
