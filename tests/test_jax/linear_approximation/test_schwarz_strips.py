"""Strips of thin cells as Schwarz blocks (``schwarz.strips``).

An annulus of four sectors whose angular spans shrink geometrically towards
the seam at angle 0 (a band of cells up to 140 times longer than wide, seen
from both sectors): the multigrid with the multiplicative sweep on
``CellStrips`` keeps its iteration count when the pieces of a strip overlap
by length past their cuts; with the cut pieces only (``overlap_length=0``,
one cell of overlap through the halo) it grows with refinement.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cell_maps import (
    PatchCells,
    cells_hierarchy,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    Schwarz,
    strips,
)
from scimba_jax.linear_approximation.solvers.schwarz.strips import cell_sides
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp


class _Sector:
    """A quarter of the annulus ``0.25 < r < 1``: ``y_0`` radial, ``y_1`` angular."""

    def __init__(self, k):
        self.k = k

    def forward(self, y):
        r = 0.25 + 0.75 * y[0]
        theta = 0.5 * np.pi * (self.k + y[1])
        return xp.stack([r * xp.cos(theta), r * xp.sin(theta)])


def _graded(n_band=8, ratio=1.6, n_regular=4):
    """Angular breaks of a sector: ``n_band`` spans growing by ``ratio`` from
    its start up to the regular span, then ``n_regular`` equal spans."""
    regular = 1.0 / (n_regular + 2)
    band = regular / ratio ** np.arange(n_band, 0, -1)
    rest = np.full(n_regular, (1.0 - band.sum()) / n_regular)
    return np.concatenate([[0.0], np.cumsum(np.concatenate([band, rest]))])


def _cells():
    band = _graded()
    radial = np.linspace(0.0, 1.0, 3)
    breaks = [(radial, np.linspace(0.0, 1.0, 7)) for _ in range(4)]
    breaks[0] = (radial, band)  # thin towards angle 0, from above
    breaks[3] = (radial, 1.0 - band[::-1])  # and from below
    return PatchCells([_Sector(k) for k in range(4)], [(2, 6)] * 4, breaks)


def _scheme(mesh):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1)))
    model.add_boundary_condition("boundary", Dirichlet(lambda x: xp.zeros(1)))
    return EllipticFEscheme(
        model,
        lagrange_space(mesh, int(mesh.order), dof_map=UnstructuredLagrangeDofMap),
    )


def _hierarchy(refine):
    quad = UnitSquareTensorized(dim=2, order=4)
    refines = tuple(2**k for k in range(refine.bit_length()))
    return cells_hierarchy([_cells()], 2, quad, refines=refines, coarse_order=1)


def _iterations(refine, rule):
    levels = build_hierarchy_nested(
        _scheme, _hierarchy(refine), coarse_blocks="galerkin"
    )
    smoother = Schwarz(patches=rule, combine="multiplicative", local_solver="auto")
    mg = MG(levels, smoother, nu_pre=2, nu_post=2)
    scheme = levels.finest.scheme
    solver = LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=mg)
    _, report = type(scheme).solve_pure(scheme, solver=solver)
    return int(report.n_linear)


def test_the_band_cells_are_thin_and_their_strips_run_around():
    mesh = _hierarchy(1).levels[-1]
    sides = cell_sides(mesh)
    aspect = sides.max(axis=1) / sides.min(axis=1)
    assert aspect.max() > 50 and np.median(aspect) < 4
    # without overlap by length: the strips' pieces partition the cells
    pieces = strips(mesh, 4, overlap=0)
    assert sorted(np.concatenate(pieces).tolist()) == list(range(mesh.n_cells_total))
    # with it: the pieces through the band go on past their cuts
    longer = strips(mesh, 4, overlap=0, overlap_length=0.05, overlap_cells=4)
    assert len(longer) == len(pieces)
    assert sum(map(len, longer)) > sum(map(len, pieces))


@pytest.mark.parametrize("refine", [1, 4])
def test_without_overlap_length_the_blocks_are_the_cut_pieces(refine):
    """``overlap_length=0`` is the rule before the overlap by length."""
    mesh = _hierarchy(refine).levels[-1]
    plain = strips(mesh, 8, overlap=0)
    zero = strips(mesh, 8, overlap=0, overlap_length=0.0, overlap_cells=4)
    assert len(plain) == len(zero)
    assert all(np.array_equal(a, b) for a, b in zip(plain, zero))
