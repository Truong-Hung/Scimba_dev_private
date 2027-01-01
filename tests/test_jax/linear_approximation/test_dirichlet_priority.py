"""Dirichlet DOFs as masters of a glued C^1 space (plan 2.8, decision Q6).

An L-shaped domain of three unit squares, cubic C^2 B-splines glued C^1,
Dirichlet on the whole boundary: next to the re-entrant corner the
Dirichlet DOFs of one patch are tied by the C^1 rows to interior DOFs of
the others. Without a priority they become slaves of interior masters and
the container refuses (no master carries the datum). With
``dirichlet_priority`` they are masters, also when the builder's nested
dissection cuts the cluster (a separator is decided before its parts: a
part's preferred DOF next to it joins it). The solve then reproduces a
harmonic bilinear function exactly; ``interface_jumps`` measures the glued field's
continuity.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
    interface_jumps,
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


def _harmonic(x):
    """Harmonic and bilinear: the spline lifting (control points at the
    Greville abscissae) and the solve are exact."""
    u, v = x[..., 0:1], x[..., 1:2]
    return u * v + 0.2 * u - 0.1 * v


def _zero(x):
    return 0.0 * x[..., 0:1]


@pytest.fixture(scope="module")
def l_shape():
    """``[0, 1]^2``, ``[1, 2] x [0, 1]`` and ``[0, 1] x [1, 2]``, 2 cells each."""
    nodes = np.array(
        [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2]], dtype=float
    )
    cells = np.array([[0, 3, 1, 4], [1, 4, 2, 5], [3, 6, 4, 7]])
    macro = MacroMesh.from_lagrange(nodes, cells, order=1)
    block = g1._block(macro, 2, 4)
    spaces = [g1._space(mesh, "bs") for mesh in block.meshes]
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_zero))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(_harmonic))
    return block, spaces, sides, every, model


def _schemes(l_shape):
    _, spaces, sides, every, model = l_shape
    return [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]


def test_without_a_priority_the_container_refuses(l_shape):
    block, spaces = l_shape[0], l_shape[1]
    patches = [VariablesPatchSpace(v) for v in spaces]
    extraction, _ = continuity_extraction(patches, block_interfaces(block, 1))
    with pytest.raises(NotImplementedError, match="no Dirichlet site constrains"):
        ConformingBlockStructuredFEscheme(
            block, _schemes(l_shape), extraction=extraction
        )


@pytest.mark.parametrize("max_cluster", [48, 8])
def test_with_the_dirichlet_priority_the_solve_is_exact(l_shape, max_cluster):
    """One dense cluster (48) or a dissection into 6 leaves (8): measured L2
    error 1e-15 for both, value and gradient jumps over the interfaces 1.5e-14."""
    block, spaces = l_shape[0], l_shape[1]
    patches = [VariablesPatchSpace(v) for v in spaces]
    schemes = _schemes(l_shape)
    priority = dirichlet_priority(schemes)
    assert priority.shape == (sum(p.n_dofs for p in patches),)
    assert 0 < int(np.sum(priority == 0)) < priority.size
    interfaces = block_interfaces(block, 1)
    extraction, report = continuity_extraction(
        patches, interfaces, priority=priority, max_cluster=max_cluster
    )
    if max_cluster < 48:
        assert len(report.leaves) > 1  # the dissection was exercised
    container = ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)
    container.solve(solver=LinearSolve())
    error = np.sqrt(sum(float(l2_error(s, _harmonic)) ** 2 for s in container.schemes))
    assert error < 1e-11, error
    flat = container.gather_global()
    local = extraction.apply(xp.reshape(flat, (-1, 1)))
    jumps = interface_jumps(patches, interfaces, local)
    assert jumps.shape == (len(interfaces), 2)
    assert jumps.max() < 1e-12, jumps
