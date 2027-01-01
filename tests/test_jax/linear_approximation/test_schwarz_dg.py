"""Local Neumann / Robin problems on a DG space (``schwarz/neumann.py``).

A DG cell block holds the ``LL`` / ``RR`` part of each of its faces; a
subdomain's Neumann problem takes away those of the faces its boundary cuts
and adds the ``LR`` / ``RL`` of the faces inside it. Checked exactly on a
non-overlapping partition, then used by GenEO and ORAS.
"""

import jax
import numpy as np
from test_jax.linear_approximation import test_multigrid_dg as dg

from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import (
    _face_neighbours,
    _space_cell_dofs,
)
from scimba_jax.linear_approximation.solvers.schwarz import (
    GenEOCoarse,
    PatchSet,
    Schwarz,
    Subdomains,
)
from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
    dg_face_blocks,
    local_problems,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    assemble_level_operator,
    level_from_scheme,
)

jax.config.update("jax_enable_x64", True)


def test_dg_neumann_problems_and_interface_faces_sum_to_the_operator():
    """``sum_i R_i^T A_i^N R_i`` plus the whole ``[[LL, LR], [RL, RR]]`` of
    every face between two subdomains is ``A`` (SIPG, Q1 on 8 x 8, 2 x 2
    subdomains without overlap; measured 0 to the last bit)."""
    scheme = dg._scheme(8)
    operator = np.asarray(assemble_level_operator(level_from_scheme(scheme)))
    rule = Subdomains(parts=(2, 2), overlap=0)
    patchset = PatchSet(rule(scheme), operator.shape[0], cover=False)
    neumann = np.asarray(
        local_problems(scheme, rule.cells(scheme), patchset, robin=0.0)
    )
    total = np.zeros_like(operator)
    for i in range(patchset.n_patches):
        real = patchset.mask[i] > 0
        dofs = patchset.idx[i][real]
        total[np.ix_(dofs, dofs)] += neumann[i][np.ix_(real, real)]
    mesh = scheme.variables.mesh
    left, right = _face_neighbours(mesh)
    owner = np.full(mesh.n_cells_total, -1)
    for i, cells in enumerate(rule.cells(scheme)):
        owner[np.asarray(cells)] = i
    table = _space_cell_dofs(scheme.variables, 0)
    ll, lr, rl, rr = (np.asarray(b) for b in dg_face_blocks(scheme))
    interface = np.flatnonzero(owner[left] != owner[right])
    assert len(interface) > 0
    for f in interface:
        a, b = table[left[f]], table[right[f]]
        total[np.ix_(a, a)] += ll[f]
        total[np.ix_(a, b)] += lr[f]
        total[np.ix_(b, a)] += rl[f]
        total[np.ix_(b, b)] += rr[f]
    np.testing.assert_allclose(total, operator, atol=1e-12 * np.abs(operator).max())


def _iterations(preconditioner, cg_solver, n_cells=16):
    solver = LinearKrylov(
        tol=1e-8,
        cg_solver=cg_solver,
        preconditioner=preconditioner,
        max_iter_linear=500,
    )
    _, report = EllipticDGscheme.solve(
        dg._scheme(n_cells), solver=solver, return_report=True
    )
    assert bool(report.converged)
    return int(report.n_linear)


def test_geneo_on_a_dg_space():
    """GenEO's Neumann problems on a DG space: two levels below one.
    Measured (CG, SIPG Q1 16 x 16, 4 x 4 subdomains, overlap 1): 19 one
    level, 16 with GenEO (nev = 4); 23 and 17 on 32 x 32."""
    boxes = Subdomains(parts=(4, 4), overlap=1)
    scheme = dg._scheme(16)
    one = _iterations(Schwarz(boxes, combine="additive").freeze(scheme), "lax")
    two = _iterations(
        Schwarz(boxes, combine="additive", coarse=GenEOCoarse(boxes, nev=4)).freeze(
            scheme
        ),
        "lax",
    )
    assert two < one


def test_oras_on_a_dg_space():
    """Robin local problems on DG. The Dirichlet extraction of a DG patch
    already holds the SIPG penalty of its cut faces (a Robin condition with
    ``p = sigma / h``): ORAS with a comparable ``p`` behaves as RAS, a small
    one is worse. Measured (BiCGStab, 16 x 16): RAS 11, ORAS p = 30: 13,
    p = 10: 25."""
    boxes = Subdomains(parts=(4, 4), overlap=1)
    scheme = dg._scheme(16)
    ras = _iterations(Schwarz(boxes, combine="restricted").freeze(scheme), "bicgstab")
    oras = _iterations(
        Schwarz(boxes, combine="restricted", transmission=30.0).freeze(scheme),
        "bicgstab",
    )
    assert oras <= ras + 4
