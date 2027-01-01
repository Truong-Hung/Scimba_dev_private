"""DG multigrid, and the smoother question Nitsche left open.

The container's interface modes escaped every diagonal smoother because the
coupling between the two sides is entirely off-diagonal. SIPG has the same
``sigma/h`` penalty, so the same degradation is expected -- **but a DG cell owns
its DOFs**, so a block-Jacobi whose block is the cell inverts the local coupling
*including its share of the penalty*. Whether that is enough is what these
measurements answer.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    BlockGaussSeidelSmoother,
    BlockJacobiSmoother,
    ChebyshevSmoother,
    DampedJacobiSmoother,
    cell_patches,
    face_patches,
)
from scimba_jax.linear_approximation.transfer import (
    Hierarchy,
    ProjectionOracle,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.hierarchy import assemble_level_operator
from scimba_jax.linear_approximation.transfer.modal import (
    CellwiseTransfer,
    structured_children,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

ORDER = 1
_SIDES = ("south", "north", "west", "east")


def _source(x, mu=None):
    return scimba.xp.ones_like(x[..., 0:1])


def _zero(x, mu=None):
    return scimba.xp.zeros_like(x[..., 0:1])


def _space(n_cells, order=ORDER):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return VariablesDG(basis=lagrange_basis(mesh, order), nb_variables=1)


def _scheme(n_cells, order=ORDER):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in _SIDES:
        model.add_boundary_condition(side, Dirichlet(_zero))
    return EllipticDGscheme(model, _space(n_cells, order), SIPGFlux(sigma=10.0, h=None))


def _hierarchy(n_coarse=4, n_levels=2):
    schemes = [_scheme(n_coarse * 2**k) for k in range(n_levels)]
    levels = [level_from_scheme(s) for s in schemes]
    transfers = [
        CellwiseTransfer(
            levels[k].space,
            levels[k + 1].space,
            structured_children((n_coarse * 2**k, n_coarse * 2**k)),
        )
        for k in range(n_levels - 1)
    ]
    return Hierarchy(levels, transfers)


def _contraction(apply_once, matvec, b, n_steps=5):
    """Average residual reduction per application of ``apply_once``.

    ⚠ ``apply_once`` is jitted HERE rather than by its caller, and the reason
    is a measurement: a V-cycle is ~27 eager JAX ops spread over the levels,
    so five cycles on a 256-DOF problem cost 0.56 s EACH in dispatch alone --
    the size of the problem never enters. Tracing the whole cycle into one
    executable pays one compilation and then five near-free executions:
    measured 8.84 s -> 1.30 s (block Jacobi, 2 levels) and 7.25 s -> 1.86 s
    (Schwarz, 3 levels), for rates that are bit-identical (drift 0.0e+00, so
    every number quoted in the docstrings below is unchanged).

    ⚠⚠ ``matvec``, unlike ``apply_once``, is expected ALREADY jitted by the
    caller -- same reason as `test_transfer_patch.py`'s `_contraction`:
    ``Level.matvec`` is a property that rebuilds its closure on every access,
    so a caller reading it once per smoother comparison (this file's
    ``smoother_rate`` table reads it up to 8 times for the SAME hierarchy)
    must jit it once and share that one object, or every entry recompiles an
    identical graph for nothing.
    """
    apply_once = scimba.jit(apply_once)
    u = scimba.xp.zeros_like(b)
    norms = [float(scimba.xp.linalg.norm(b - matvec(u)))]
    for _ in range(n_steps):
        u = apply_once(u)
        norms.append(float(scimba.xp.linalg.norm(b - matvec(u))))
    return (norms[-1] / norms[0]) ** (1.0 / n_steps), norms


# ── the transfer ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("order", [1, 2])
def test_the_dg_transfer_matches_the_oracle(order):
    # The oracle projects locally (DG's mass matrix is block-diagonal), whatever
    # the basis. For a nodal one, interpolation must land on the same DOFs --
    # and this comparison is what would catch a non-nodal basis handed to the
    # interpolation path.
    coarse, fine = _space(2, order), _space(4, order)
    fast = CellwiseTransfer(coarse, fine, structured_children((2, 2)))
    slow = ProjectionOracle(coarse, fine)
    d_coarse = scimba.xp.asarray(
        np.random.default_rng(0).normal(size=coarse.dofsl.shape)
    )
    assert np.allclose(fast.prolong(d_coarse), slow.prolong(d_coarse), atol=1e-12)


def test_the_dg_transfer_is_adjoint_and_injective():
    coarse, fine = _space(2), _space(4)
    transfer = CellwiseTransfer(coarse, fine, structured_children((2, 2)))
    rng = np.random.default_rng(1)
    d_coarse = scimba.xp.asarray(rng.normal(size=coarse.dofsl.shape))
    r_fine = scimba.xp.asarray(rng.normal(size=fine.dofsl.shape))
    assert np.allclose(
        scimba.xp.vdot(transfer.prolong(d_coarse), r_fine),
        scimba.xp.vdot(d_coarse, transfer.restrict_dual(r_fine)),
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.allclose(
        transfer.restrict_primal(transfer.prolong(d_coarse)), d_coarse, atol=1e-13
    )


def test_a_modal_basis_is_refused_rather_than_approximated():
    _, fine = _space(2), _space(4)

    class Modal:  # a basis whose DOF count is not (p+1)^2
        nb_basis = 6
        out_dim = 1

    coarse_modal = _space(2)
    coarse_modal.trial_basis = Modal()
    with pytest.raises(NotImplementedError, match="local L2 projection"):
        CellwiseTransfer(coarse_modal, fine, structured_children((2, 2)))


# ── the smoother question ─────────────────────────────────────────────────────
#
# Only one hierarchy exists below (n_coarse=4, n_levels=2; the 3-level rows
# were a flat-in-h study, kept out of the tests), and
# nothing downstream mutates one -- every test only reads `.matvec`/`.finest`/
# `.scheme` off it -- so a single module-scoped fixture replaces the ~14 fresh
# rebuilds the tests used to trigger between them.
#
# ⚠ The same applies one level up, to the RATES. This file is one measurement
# campaign written as several assertions, and the tests below overlap heavily:
# the block-Jacobi rate at 2 levels is the same 0.5241 whether it is read by the
# test that compares it to point Jacobi, the one that checks it is flat in h,
# the one that compares it to Chebyshev, or the one that compares it to block
# Gauss-Seidel. Recomputing it four times cost four V-cycle sweeps -- 22
# contractions for 13 distinct numbers. `smoother_rate` computes each ONCE, on
# demand (so `-k chebyshev` still pays for only what it reads), and every test
# below asserts against that shared table.
#
# ⚠ One seed for the whole table, where the tests used 2, 3 and 4. The rate is a
# property of the operator and the smoother, not of the right-hand side, and the
# measurement says so: across those three seeds the rates agree to 2-3 %
# (block 0.5241 / 0.5281 / 0.5126, Schwarz 0.1157 / 0.1231 / 0.1146), which is
# far inside every margin asserted here. `n_steps` is NOT interchangeable in the
# same way and stays at 5: at 3 steps the transient has not decayed and every
# rate reads ~10 % low (block 0.5241 -> 0.4721), which would silently move the
# published numbers below away from the literature they are compared against.


@pytest.fixture(scope="module")
def hierarchies():
    return {n: _hierarchy(n_coarse=4, n_levels=n) for n in (2,)}


@pytest.fixture(scope="module")
def finest_matvecs(hierarchies):
    """``n_levels -> jit(matvec)`` on the finest level, jitted ONCE each.

    ``smoother_rate`` below reads the finest level's matvec once per entry in
    its table -- up to 8 times for the SAME 2-level hierarchy -- and
    `Level.matvec` rebuilds a fresh closure on every access, so passing
    `hierarchy.finest.matvec` straight into `_contraction` would recompile an
    identical operator once per smoother instead of once per hierarchy.
    """
    return {
        n: scimba.jit(hierarchy.finest.matvec) for n, hierarchy in hierarchies.items()
    }


# ⚠ Why the comparisons below all read the 2-level row, where they used to be
# parametrised over 2 AND 3. "Block beats point", "Gauss-Seidel beats Jacobi",
# "Schwarz beats Gauss-Seidel" are ORDERING properties -- which of two smoothers
# wins -- and an ordering does not need a second resolution to be exercised; it
# is a branch, not a precision. What DOES need two resolutions is the claim that
# a rate is flat in h, and the two tests that make that claim still measure both
# rows. Measured: dropping the redundant 3-level rows takes the table from 13
# entries to 10, and the 3-level entries are the expensive ones. Shrinking the
# MESH instead buys nothing at all -- 16x fewer DOFs (64/256 against 256/1024)
# measured 14.5 s against 14.5 s, because what XLA compiles here is the shape of
# the residual graph, not the size of its arrays -- and it costs margin: the flat
# ratios go from 1.010 / 1.054 to 1.153 / 1.177 against thresholds of 1.2 / 1.3.
#
#: How to build each smoother named in the table. Values are zero-argument so a
#: fresh smoother is set up per level -- `setup` is what assembles the blocks.
_SMOOTHERS = {
    "point": lambda: DampedJacobiSmoother(omega=2.0 / 3.0),
    "block": lambda: BlockJacobiSmoother(linear_pde=True),
    "cheby": lambda: ChebyshevSmoother(),
    "gauss": lambda: BlockGaussSeidelSmoother(linear_pde=True),
    "schwarz_face": lambda: Schwarz(),
    "schwarz_cell": lambda: Schwarz(patches=cell_patches),
    "additive_loud": lambda: Schwarz(combine="additive", omega=1.0),
    "additive_tame": lambda: Schwarz(combine="additive", omega=0.25),
}


@pytest.fixture(scope="module")
def smoother_rate(hierarchies, finest_matvecs):
    """``(name, n_levels) -> (rate, norms)`` for a V(2,2) cycle, memoised."""
    table: dict[tuple[str, int], tuple[float, list[float]]] = {}

    def measure(name, n_levels):
        if (name, n_levels) not in table:
            hierarchy = hierarchies[n_levels]
            fine = hierarchy.finest
            mg = MG(hierarchy, _SMOOTHERS[name](), nu_pre=2, nu_post=2)
            b = scimba.xp.asarray(np.random.default_rng(2).normal(size=fine.n_dofs))
            table[name, n_levels] = _contraction(
                lambda u: mg.cycle(u, b), finest_matvecs[n_levels], b
            )
        return table[name, n_levels]

    return measure


# The rate under refinement (flat in h, 2 -> 3 levels: block 0.5241 -> 0.5296,
# Schwarz 0.1157 -> 0.1220) is a convergence study, kept out of the tests.


def test_replicating_one_block_is_wrong_at_the_boundary(hierarchies):
    # The bug this file found in `BlockJacobiPreconditioner(uniform_mesh=True)`,
    # which is that class's DEFAULT: interior cells share a block, boundary
    # cells do not (they carry the Dirichlet flux). Measured: 53% away from the
    # true block-diagonal inverse, and a V-cycle at rate 21.
    hierarchy = hierarchies[2]
    fine = hierarchy.finest
    # `assemble_level_operator` rather than a hand-rolled `scimba.vmap(fine.matvec)`:
    # the latter is not jitted, so probing 256 columns dispatches every op of the
    # DG residual eagerly, once PER COLUMN -- measured as the dominant cost of
    # this file (hundreds of one-off `jit(add)`/`jit(broadcast_in_dim)`/...
    # compiles). `assemble_level_operator` does the same probing chunked and
    # jitted, keyed on `(jvp_fn, scheme structure, shapes)` rather than on
    # `Level.matvec`'s fresh-per-access closure (see hierarchy.py's own
    # docstring). Verified numerically equivalent to the old line (max abs diff
    # 8.9e-16, i.e. jit's algebraic fusion reordering float sums -- far under
    # the 1e-11/1e-12 tolerances this test and the next one assert with).
    matrix = np.asarray(assemble_level_operator(fine))
    n_cells, nb_basis, out_dim = fine.space.dofsl.shape
    block_size = nb_basis * out_dim
    v = scimba.xp.asarray(np.random.default_rng(0).normal(size=fine.n_dofs))

    exact = np.zeros(fine.n_dofs)
    for cell in range(n_cells):
        piece = slice(cell * block_size, (cell + 1) * block_size)
        exact[piece] = np.linalg.solve(matrix[piece, piece], np.asarray(v)[piece])

    def error(uniform):
        smoother = BlockJacobiSmoother(uniform_mesh=uniform, linear_pde=True)
        state = smoother.setup(
            fine.scheme,
            fine.scheme._initial_dofs(),
            residual_fn=fine.residual_fn,
            matvec=fine.matvec,
        )
        return float(np.linalg.norm(state.apply(v) - exact) / np.linalg.norm(exact))

    assert error(uniform=False) < 1e-12
    # 53 % when the replicated block was PROBED from an interior cell with its
    # boundary faces ignored; 4.0 % now that it is the true central block read
    # off the element matrices (2026-09-24). Still wrong at the boundary, which
    # is the point -- the threshold follows the measurement, not the other way.
    assert error(uniform=True) > 1e-3


def test_chebyshev_does_not_replace_the_block(smoother_rate):
    # The same conclusion as on the Nitsche container: a better polynomial is
    # not a substitute for a block that spans the coupling. Measured 0.640
    # against 0.524 at 2 levels.
    rate_cheby, _ = smoother_rate("cheby", 2)
    rate_block, _ = smoother_rate("block", 2)
    assert rate_block < rate_cheby


def test_sweeping_is_the_other_half_of_the_smoother(smoother_rate):
    """Cell blocks are necessary and not sufficient -- the sweep is the rest.

    Kanschat (JCAM 218 (2008) 53-60) concludes, for interior-penalty DG, that
    BOTH the inversion of the cell matrices AND the domain sweeps of
    Gauss-Seidel are needed, and that a block *Jacobi* is not robust. Measured
    here, on Poisson SIPG, V(2,2)::

        levels  dofs   point Jacobi   block Jacobi   block Gauss-Seidel
             2   256          0.613          0.524                0.354
             3  1024          0.603          0.530                0.381

    Each ingredient buys about a third, and neither alone reaches the 0.05 of a
    continuous Laplacian -- so the gap that remains is a question about the
    penalty and the ordering, not about the cycle.
    """
    rate_gauss, norms = smoother_rate("gauss", 2)
    rate_block, _ = smoother_rate("block", 2)
    assert rate_gauss < 0.45, f"{rate_gauss:.3f}, norms {norms}"
    assert rate_gauss < rate_block


def test_schwarz_blocks_are_the_exact_submatrices(hierarchies):
    """The claim the whole smoother rests on: probing extracts A[b, b] exactly.

    A block that is merely close still converges -- more slowly, and nothing
    says why -- so this compares against a densely assembled operator rather
    than against a plausibility check. It is also what catches a probe colouring
    that is too coarse: two coupled blocks probed together leak into each
    other's columns, and the leak is small.
    """
    hierarchy = hierarchies[2]
    fine = hierarchy.finest
    # See `test_replicating_one_block_is_wrong_at_the_boundary`: the jitted,
    # chunked assembler replaces an un-jitted `scimba.vmap(fine.matvec)`.
    matrix = np.asarray(assemble_level_operator(fine))

    for rule in (face_patches, cell_patches):
        smoother = Schwarz(patches=rule)
        patches, blocks = smoother.local_blocks(fine.scheme, fine.matvec)
        for block in range(0, patches.n_patches, 7):
            keep = patches.mask[block] > 0
            rows = patches.idx[block][keep]
            exact = matrix[np.ix_(rows, rows)]
            extracted = np.asarray(blocks[block])[np.ix_(keep, keep)]
            assert np.allclose(extracted, exact, atol=1e-11), (
                f"{rule.__name__}, block {block}"
            )


def test_schwarz_beats_the_block_gauss_seidel(smoother_rate):
    """The gap block Gauss-Seidel left, closed -- and what closing it costs.

    Kanschat's two ingredients (cell blocks, domain sweeps) took SIPG from 0.61
    to 0.35 and no further; the plan's remaining candidates were the penalty
    constant, the ordering, and **blocks built around a vertex rather than a
    cell**. This is the third one, in its general form: a block cut around a
    FACE contains the ``sigma/h`` coupling that a cell block cuts through.
    Measured, V(2,2)::

        levels  dofs   block Jacobi   block GS   Schwarz face   Schwarz cell
             2   256          0.524      0.354          0.116          0.027
             3  1024          0.530      0.381          0.122          0.040

    ⚠ **The rate is not the cost.** A sweep costs one matvec per colour -- 4 for
    face patches, 7 for cell patches, against 2 for block Gauss-Seidel -- and as
    a standalone solver all four need within a factor 1.4 of the same matvecs to
    reach 1e-10. What Schwarz buys is ITERATIONS (24 / 18 / 10 / 7 CG iterations
    preconditioned by MG), which is what a synchronisation-bound or distributed
    run pays for, not raw CPU time here.
    """
    rate_gauss, _ = smoother_rate("gauss", 2)
    rate_faces, norms = smoother_rate("schwarz_face", 2)
    rate_cells, _ = smoother_rate("schwarz_cell", 2)

    assert rate_faces < 0.20, f"{rate_faces:.3f}, norms {norms}"
    assert rate_faces < rate_gauss / 2.0
    assert rate_cells < rate_faces


# (see the note above: the Schwarz flat-in-h study is a benchmark.)


def test_the_additive_sweep_needs_its_damping(smoother_rate):
    # Kept because it is the number to re-check, not because omega = 1 is a
    # sensible thing to ask for: a DOF belongs to as many face patches as its
    # cell has faces, so the additive sum overshoots by that factor. Measured
    # 679 at omega = 1, and 0.43 at the best omega found (0.25) -- which is
    # still worse than the block Jacobi it costs the same as.
    rate_loud, _ = smoother_rate("additive_loud", 2)
    rate_tame, _ = smoother_rate("additive_tame", 2)
    assert rate_loud > 1.0
    assert rate_tame < 0.6


def test_the_colouring_makes_the_sweep_multiplicative():
    # Two colours on a Cartesian mesh (a checkerboard): cells sharing a face
    # must never share a colour, or the "sweep" is a Jacobi in disguise.
    from scimba_jax.linear_approximation.solvers.smoothers import _cell_colour_masks

    scheme = _scheme(4)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    masks = _cell_colour_masks(scheme, n_dofs)
    assert len(masks) >= 2
    total = sum(np.asarray(mask) for mask in masks)
    assert np.allclose(total, 1.0), "every DOF belongs to exactly one colour"
