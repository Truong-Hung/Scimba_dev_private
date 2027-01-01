"""Slow runs moved from tests/test_jax/linear_approximation/test_parametric_basis_curved.py (each over 5 s); run by hand, not by pytest."""

from test_jax.linear_approximation.test_parametric_basis_curved import (
    _block,
    _both_paths,
    _interior_points,
    _network_enriched,
    _network_enriched_logical,
    _networks,
    classical_basis,
    curved_mesh,
    parametric_basis,
)

import scimba


def bench_physical_and_logical_paths_are_the_same_function(curved_mesh):
    """``basis(i, x)`` and ``at_unit_cell_point(i, x_hat)(x)``, value and gradient.

    ⚠ The gradient too, and not as a bonus: the value could agree while the
    parametric factor is fed different coordinates on the two paths, because
    the two callables are the user's and nothing pairs them. The derivative is
    what tells the two apart.
    """
    basis = parametric_basis(
        curved_mesh,
        _networks(scimba.random.key(0), int(curved_mesh.n_cells_total)),
        physical=_network_enriched,
        logical=_network_enriched_logical,
    )
    points = _interior_points(40)
    cells, preimages, _ = curved_mesh.locate(points)
    # One jit, the basis as an ARGUMENT: eager, the four vmaps compiled every
    # operation on their own.
    physical, logical, gradient_physical, gradient_logical = _both_paths(
        basis, cells, points, preimages
    )
    assert scimba.xp.allclose(physical, logical, atol=1e-9)
    assert scimba.xp.allclose(gradient_physical, gradient_logical, atol=1e-7)


def bench_ragged_container_presents_its_dofs_flat():
    """Patches of different cell counts: flat DOFs, and the field still reads.

    ⚠ This used to raise. Everything above a container reaches its unknowns
    through ``variables``, so a centre refined faster than its petals stopped
    the approximation spaces and the ``Projector`` even though the SOLVE
    handled it. No solve here: the layout and the read are what is tested,
    on the initial (zero) unknowns.
    """
    container = _block(lambda mesh, _p: classical_basis(mesh))
    assert len(container.group_members) == 2  # the centre, then the four petals

    dofs = container.variables.dofsl
    assert dofs.ndim == 1 and scimba.xp.size(dofs) == container.n_dofs

    points = _interior_points()
    variables = container.variables
    # Jitted (closed over: the container's variables are not a pytree), one
    # small call: eager, the vmap compiled every operation on its own (416
    # compilations, 6.9 s -> 1.0 s).
    read = scimba.jit(
        lambda d, pts: scimba.vmap(
            lambda point: variables.local_evaluate_pure(variables, d, point)
        )(pts)
    )(dofs, points)
    assert read.shape == (points.shape[0], 1)
    assert (
        float(scimba.xp.max(scimba.xp.abs(read))) == 0.0
    )  # zero unknowns read as zero
