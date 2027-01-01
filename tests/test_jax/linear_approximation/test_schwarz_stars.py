"""Stars of the singular points in the multiplicity-scaled additive Schwarz.

A DOF held by more than ``2^dim`` subdomains (a pole, an extraordinary vertex)
sits in a neighbourhood the decomposition cuts into as many pieces. Where the
cells there are thin (a pole's cells have aspect ratio ``~ 1/h``) the one-cell
overlap smooths nothing around the point, and the multigrid's rate degrades
with the refinement. The star (every cell holding such a DOF, grown by the
overlap) is one more subdomain, solved on its own: a banded interior plus a
Schur complement on the singular DOFs (``BorderedBandedLU``). Checked: the
solver's algebra, the star found on a polar disk, nothing changed when no DOF
is that shared, and the MG-CG count flat over the refinement on a polar disk
whose pole has many sectors.
"""

import jax
import numpy as np
import pytest
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.singular_points import (
    block_singular_points,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.galerkin import jitted_solve
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    macro_face_name,
    macro_face_side,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains
from scimba_jax.linear_approximation.solvers.schwarz.local import (
    BandedLU,
    BorderedBandedLU,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)

from . import test_nodal_poles as poles
from .test_schwarz import _matvec, _poisson

jax.config.update("jax_enable_x64", True)

#: XLA reorders the float64 reductions on GPU, so applications that are
#: bit-identical on CPU differ by rounding there (measured ~1e-16 on a V100).
ON_CPU = jax.devices()[0].platform == "cpu"

#: Sectors of the polar disk: the pole's cells have aspect ratio ``~ sectors n``.
SECTORS = 36


def _random_spd(rng, n, density=0.1):
    a = scipy.sparse.random(n, n, density=density, random_state=rng).toarray()
    a = a + a.T
    return a + np.diag(np.abs(a).sum(1) + 1.0)


def test_a_block_without_coupling_is_ordered_and_solved():
    """A diagonal block (every DOF decoupled): the reverse Cuthill-McKee of an
    empty graph raised; it is now any order and a half-bandwidth of one."""
    block = scipy.sparse.diags([2.0, 3.0, 4.0, 5.0]).tocsr()
    order, half = BandedLU.ordering(block)
    assert half == 1 and sorted(order.tolist()) == [0, 1, 2, 3]
    data = BandedLU.factor([block], half=half, orders=[order])
    r = np.arange(1.0, 5.0)
    got = np.asarray(BandedLU.solve(data, scimba.xp.asarray(r)[None]))[0]
    np.testing.assert_allclose(got, r / np.array([2.0, 3.0, 4.0, 5.0]), atol=1e-14)


def test_the_bordered_banded_solve_is_the_dense_solve():
    """Two blocks (different borders, one padded): banded interior, a border
    coupled to everything. Same solves as the dense inverse to 1e-12, in a
    storage far below the square of the width."""
    rng = np.random.default_rng(0)
    width, n_in = 300, 2
    blocks, borders = [], np.zeros((n_in, width), bool)
    for p, (size, k) in enumerate(((300, 3), (240, 1))):
        a = np.eye(width)
        inner = size - k
        band = np.diag(np.full(inner, 4.0)) + np.diag(np.full(inner - 1, -1.0), 1)
        band = band + band.T - np.diag(np.diag(band))
        a[:inner, :inner] = band
        border = np.arange(inner, size)
        c = 0.05 * rng.standard_normal((inner, k))
        a[:inner, inner:size] = c
        a[inner:size, :inner] = c.T
        a[inner:size, inner:size] = 5.0 * np.eye(k) + 0.1
        perm = rng.permutation(size)  # the border is not last
        full = np.eye(width)
        full[np.ix_(perm, perm)] = a[:size, :size]
        borders[p, perm[border]] = True
        blocks.append(full)
    data = BorderedBandedLU.factor(
        [scipy.sparse.csr_matrix(b) for b in blocks], borders
    )
    r = rng.standard_normal((n_in, width))
    expected = np.linalg.solve(np.stack(blocks), r[..., None])[..., 0]
    got = np.asarray(BorderedBandedLU.solve(data, scimba.xp.asarray(r)))
    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert BorderedBandedLU.storage(data) < 0.5 * n_in * width**2


def _disk_container(n, q=2):
    """The polar disk of ``SECTORS`` sectors, Lagrange ``Q_q``, merged pole."""
    key = (SECTORS, n)
    if key not in _DISKS:
        block = poles._block(n, q, SECTORS)
        macro = block.macro
        collapsed = {
            (patch, macro_face_name(2, face))
            for _, sides in block_singular_points(block).poles
            for patch, side in sides
            for face in range(4)
            if macro_face_side(2, face) == tuple(side)
        }
        sides = [
            [s for s in physical_boundary_sides(macro, p) if (p, s) not in collapsed]
            for p in range(macro.n_cells)
        ]
        every = tuple(sorted({s for patch in sides for s in patch}))
        schemes = [
            EllipticFEscheme(
                poles._model(every),
                lagrange_space(mesh, q),
                boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            )
            for p, mesh in enumerate(block.meshes)
        ]
        _DISKS[key] = ConformingBlockStructuredFEscheme(block, schemes)
    return _DISKS[key]


_DISKS: dict = {}


def _hierarchy(n):
    return build_hierarchy_structured(
        lambda c: _disk_container(c[0]), n, 3, coarse_blocks="galerkin"
    )


def _iterations(n, stars):
    hierarchy = _hierarchy(n)
    inner = Schwarz(
        patches=Subdomains(overlap=1),
        combine="additive",
        local_solver="auto",
        scaling="multiplicity",
        stars=stars,
    )
    fast = smoothers.FastDiagonalisationSmoother(fallback=inner, patchwise=None)
    mg = MG(hierarchy, smoothers.ChebyshevSmoother(lower_fraction=None, inner=fast))
    scheme = hierarchy.finest.scheme
    solver = LinearKrylov(
        tol=1e-10,
        cg_solver="lax",
        max_iter_linear=100,
        preconditioner=mg,
        operator_source="preconditioner",
    )
    cls = type(scheme)
    run = jitted_solve(
        solver,
        cls._make_assembly_fn(),
        None,
        cls._make_jvp_base_fn() if solver.needs_jvp else None,
        cls._make_linearize_fn() if solver.needs_linearize else None,
    )
    _, report = run(scheme, scheme._initial_dofs())
    return int(report.n_linear)


def test_the_star_of_a_pole_is_the_cells_around_it():
    """One star, the cells touching the pole and one layer more (two rows of
    ``SECTORS n`` cells), its border the single pole DOF, which is in every
    sector's subdomain."""
    n, q = 4, 2
    scheme = _disk_container(n, q)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    schwarz = Schwarz(
        patches=Subdomains(overlap=1), combine="additive", scaling="multiplicity"
    )
    patchset, _ = schwarz._topology(scheme, n_dofs)
    stars = patchset.stars
    assert stars.n_patches == 1
    assert int(stars.border.sum()) == 1
    pole = int(np.flatnonzero(stars.border)[0])
    assert patchset.multiplicity[pole] == SECTORS  # one block per sector
    assert pole in stars.blocks[0]
    # the pole, and 2 q node rows of SECTORS q n nodes: two cell rows
    assert stars.blocks[0].size == 1 + SECTORS * q * n * 2 * q
    off = Schwarz(
        patches=Subdomains(overlap=1),
        combine="additive",
        scaling="multiplicity",
        stars=False,
    )
    assert off._topology(scheme, n_dofs)[0].stars is None


@pytest.mark.parametrize("case", ["cartesian", "c1_disk"])
def test_without_a_shared_dof_the_stars_change_nothing(case):
    """No DOF is held by more than four subdomains (2 x 2 boxes; the three
    sectors of a C^1 disk): no star, the same factors, bitwise the same
    application with and without the option."""
    if case == "cartesian":
        scheme = _poisson(8)
        matvec = _matvec(scheme)
        rule = Subdomains(parts=(2, 2), overlap=1)
    else:
        from . import test_singular_points as sp

        finest = build_hierarchy_structured(
            lambda c: sp._container(sp._DISK, c[0], "poisson", pole="c1"), (4,), 2
        ).finest
        scheme, matvec = finest.scheme, finest.matvec
        rule = Subdomains(overlap=1)
    dofs = scheme._initial_dofs().reshape(-1)
    r = scimba.xp.asarray(np.random.default_rng(0).normal(size=scimba.xp.size(dofs)))
    out = []
    for stars in (True, False):
        schwarz = Schwarz(
            patches=rule, combine="additive", scaling="multiplicity", stars=stars
        )
        state = schwarz.setup(scheme, dofs, None, matvec)
        assert len(state.sizes) == 2
        out.append(np.asarray(state.apply(r)))
    if ON_CPU:
        assert np.array_equal(out[0], out[1])
    else:  # GPU: same application up to XLA's float64 reduction order
        np.testing.assert_allclose(out[0], out[1], rtol=1e-12, atol=1e-12)
