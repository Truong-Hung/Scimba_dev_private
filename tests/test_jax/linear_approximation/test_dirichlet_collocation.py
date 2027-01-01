"""Dirichlet data collocated in the glued space of a spline container.

Two patches ``[0, w] x [0, 1]`` and ``[w, w + 1] x [0, 1]`` (``w = 0.2``: the
parameter speeds along the boundary differ by 5 across the interface, as
across the thin wall cell of scimba-plasma-dev's MAST-U mesh), cubic C^2
B-splines glued C^1 (or C^0), Dirichlet on the whole boundary. The C^1
interface ends on the boundary, so two Dirichlet DOFs there are weighted rows
of the extraction (slaves of the gluing).

Before (fem NOTES, "Dirichlet data collocated in the glued space") a held
coefficient took the datum at its Greville abscissa (the Schoenberg
quasi-interpolant, second order) and a slave whatever the gluing made of its
masters. Measured, ``sin(2x) cos(1.5y)``, 2 / 4 / 8 cells per patch: L2
error 3.1e-2 / 1.4e-2 / 3.9e-3 (order 1.2 to 1.8), a harmonic cubic not
reproduced (5.5e-2 / 2.3e-2 / 6.5e-3). Now the held DOFs collocate the datum
at every held row's Greville point in the glued space: 3.9e-4 / 4.7e-5 /
3.0e-6 (order 3 to 4), the cubic to 2e-15.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
    dirichlet_priority,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

WIDTH = 0.2


def _smooth(x):
    return xp.sin(2.0 * x[..., 0:1]) * xp.cos(1.5 * x[..., 1:2])


def _smooth_source(x):
    return 6.25 * _smooth(x)


def _cubic(x):
    """Harmonic cubic: the glued space holds it, its trace is a cubic per side."""
    u, v = x[..., 0:1], x[..., 1:2]
    return u * u * u - 3.0 * u * v * v


def _zero(x):
    return 0.0 * x[..., 0:1]


def _error(n_cells, order, exact, source):
    """L2 error of the container's Poisson solve, interface glued C^``order``."""
    w = WIDTH
    nodes = np.array(
        [[0, 0], [w, 0], [w + 1, 0], [0, 1], [w, 1], [w + 1, 1]], dtype=float
    )
    macro = MacroMesh.from_lagrange(nodes, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    block = g1._block(macro, n_cells, 4)
    spaces = [g1._space(mesh, "bs") for mesh in block.meshes]
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=source))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(exact))
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    patches = [VariablesPatchSpace(v) for v in spaces]
    extraction, _ = continuity_extraction(
        patches,
        block_interfaces(block, order),
        priority=dirichlet_priority(schemes),
    )
    container = ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)
    if order == 1:
        assert container._dirichlet_projection_matrices  # the collocation is on
    container.solve(solver=LinearSolve())
    return np.sqrt(sum(float(l2_error(s, exact)) ** 2 for s in container.schemes))


def test_a_harmonic_cubic_is_reproduced():
    """Measured 1.1e-15 (2 cells); before the collocation 5.5e-2."""
    assert _error(2, 1, _cubic, _zero) < 1e-11


@pytest.mark.parametrize("order", [1, 0])
def test_order_four_with_c1_and_c0_gluing(order):
    """4 / 8 cells: measured 4.71e-5 / 2.98e-6 for both gluings (rate 3.98,
    C^1 / C^0 = 1.000); before 1.38e-2 / 3.95e-3 (rate 1.8). Thresholds keep a
    factor 3 on the errors and 0.5 on the rate."""
    coarse = _error(4, order, _smooth, _smooth_source)
    fine = _error(8, order, _smooth, _smooth_source)
    assert fine < 1e-5, fine
    assert np.log2(coarse / fine) > 3.5, (coarse, fine)
