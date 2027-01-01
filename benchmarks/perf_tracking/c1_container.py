"""The C^1 multi-patch container of the perf tracking: many patch shapes, CG + MG.

K x L cubic B-spline patches (FieldPatchMapping) of a cubic-warped square,
each with its own cell counts (one compiled program per patch shape in the
set-up), B-splines of degree 3 and regularity 1 glued C^1, MG on 2 levels
(Galerkin coarse level), Chebyshev over Schwarz columns, CG to 1e-10.
Measured 2026-11-02 (6 x 6 patches, 4 884 DOFs, CPU, 2 threads), cold:
hierarchy 45 s, first solve 11 s, error 16 s; 13 iterations, L2 2.729195e-04.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    local_bspline_basis,
    local_bspline_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem import (
    conforming_block_fe_scheme as conforming,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.bsplines import basis_matrix, greville, open_knots
from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
K, L = 6, 6
Q, R = 3, 1
XS = np.linspace(0.0, 1.0, K + 1) ** 1.1
YS = np.linspace(0.0, 1.0, L + 1)
NX = [1 + (3 * i) % 5 for i in range(K)]  # coarse counts per column
NY = [1 + (2 * j + 1) % 4 for j in range(L)]  # coarse counts per row
GEO = [2 + (i % 3) for i in range(max(K, L))]  # map cells per patch direction


def warp(x, y):
    """The smooth map of the unit square (cubic)."""
    return np.stack(
        [x + 0.08 * x * y * (1 - x), y + 0.1 * x * (1 - y) * y + 0.05 * x**3], -1
    )


def patch_map(i, j):
    """Patch (i, j): the warp interpolated by a cubic B-spline surface."""
    ku = open_knots(np.linspace(0, 1, GEO[i] + 1), 3)
    kv = open_knots(np.linspace(0, 1, GEO[j] + 1), 3)
    gu, gv = greville(ku, 3), greville(kv, 3)
    bu, bv = basis_matrix(ku, 3, gu)[0], basis_matrix(kv, 3, gv)[0]
    x = XS[i] + (XS[i + 1] - XS[i]) * gu
    y = YS[j] + (YS[j + 1] - YS[j]) * gv
    f = warp(x[:, None], y[None, :])
    cp = np.einsum("ai,bj,ijk->abk", np.linalg.inv(bu), np.linalg.inv(bv), f)
    return FieldPatchMapping(
        FieldSpace("bspline", (3, 3), [ku, kv], [False, False]), cp
    )


def macro():
    """The K x L macro-mesh of spline patches."""
    nodes = warp(XS[:, None], YS[None, :]).reshape(-1, 2)
    cells, maps = [], []
    for i in range(K):
        for j in range(L):
            n = lambda a, b: a * (L + 1) + b  # noqa: E731
            cells.append([n(i, j), n(i, j + 1), n(i + 1, j), n(i + 1, j + 1)])
            maps.append(patch_map(i, j))
    return MacroMesh(nodes, np.array(cells), 1, maps, ["spline"] * len(maps))


MACRO = macro()
PARAMS = dict(order=Q, regularity=R, out_dim=1)
PHYS = LocalBasis(local_bspline_basis, **PARAMS)
LOG = LocalBasis(local_bspline_basis_by_logical, **PARAMS)


def exact(x):
    """The manufactured solution."""
    return xp.sin(2.0 * x[..., 0:1]) * xp.exp(x[..., 1:2])


def source(x):
    """Its source, ``-Laplacian(u)``."""
    return 3.0 * xp.sin(2.0 * x[..., 0:1]) * xp.exp(x[..., 1:2])


SIDES = [physical_boundary_sides(MACRO, p) for p in range(MACRO.n_cells)]
EVERY = tuple(sorted({s for patch in SIDES for s in patch}))
MODEL = AbstractPhysicalWeakModel(dim=2)
MODEL.add_weak_form("main", LaplacianWeakForm(dim=2, f=source))
for s in EVERY:
    MODEL.add_boundary_condition(s, Dirichlet(exact))


def container(scale):
    """The C^1 container with ``scale`` times the coarse cell counts."""
    counts = [(NX[i] * scale, NY[j] * scale) for i in range(K) for j in range(L)]
    block = BlockStructuredMesh(
        MACRO, counts, UnitSquareTensorized(dim=2, order=Q + 1), storage=False
    )
    spaces = [
        VariablesFE(
            basis=AnalyticBasis(
                nb_basis=(Q + 1) ** 2,
                out_dim=1,
                mesh=m,
                basis_type="scalar",
                local_basis=PHYS,
                local_basis_by_logical=LOG,
                spline_regularity=R,
            ),
            nb_variables=1,
            dof_map=BSplineDofMap,
        )
        for m in block.meshes
    ]
    schemes = [
        EllipticFEscheme(
            MODEL, v, boundary_scale=[1.0 if s in SIDES[p] else 0.0 for s in EVERY]
        )
        for p, v in enumerate(spaces)
    ]
    priority = conforming.dirichlet_priority(schemes)
    if np.all(priority == 1.0):
        priority = None
    patches = [VariablesPatchSpace(v) for v in spaces]
    extraction, _ = continuity_extraction(
        patches, block_interfaces(block, 1), priority=priority
    )
    if not extraction.has_left_inverse:
        extraction = extraction.with_left_inverse()
    return conforming.ConformingBlockStructuredFEscheme(
        block, schemes, extraction=extraction
    )


def smoother():
    """Chebyshev over additive Schwarz on the columns of patches."""
    columns = tuple(tuple(i * L + j for j in range(L)) for i in range(K))
    rule = Subdomains(overlap=1, merge=columns)
    inner = smoothers.FastDiagonalisationSmoother(
        fallback=Schwarz(patches=rule, combine="additive", local_solver="auto"),
        patchwise=None,
    )
    return smoothers.ChebyshevSmoother(lower_fraction=None, inner=inner)
