"""Grid transfers: the 1-D kernels, the properties every transfer must have, the
rule that picks one, and the refusals.

Every transfer below is held to the same four properties (one parametrised
test): ``restrict_dual`` is the adjoint of ``prolong`` (the coarse-grid
correction rests on it), ``restrict_primal`` undoes ``prolong`` (injection for
nodal spaces, the per-direction pseudo-inverse for splines, the projection for
the oracle), no array is a PARAMETER while the interpolation matrices are
children (⚠ the old rule "no leaf at all" put them in ``aux_data``, as
compile-time constants: not batchable), and a pytree round trip keeps the
operator. Each kind adds its own exactness check: against the
``ProjectionOracle`` (the coarse space is contained in the fine one, so
interpolation and projection land on the same DOFs: they must agree to
round-off), or a function of the coarse space prolonged exactly.

⚠ Spline DOFs are coefficients, not nodal values: the coarse coefficients are
not a subset of the fine ones, and "one point in two" injection means nothing
there (hence the dedicated pseudo-inverse checked by ``restrict_primal``).
"""

import numpy as np
import pytest
from scipy.interpolate import BSpline

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    bspline_knots,
    bspline_n_functions,
    lagrange_space,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer import (
    ProjectionOracle,
    StructuredTransfer,
    lagrange_prolong_1d,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    level_from_scheme,
    transfer_between,
)
from scimba_jax.linear_approximation.transfer.nested import NestedTransfer
from scimba_jax.linear_approximation.transfer.patch import (
    ConformingPatchTransfer,
    PatchTransfer,
)
from scimba_jax.linear_approximation.transfer.spline import (
    SplineTransfer,
    bspline_prolong_1d,
)
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from tests.test_jax.helpers.la_transfers import (
    contraction,
    lagrange_box,
    macro_grid,
    spline_box,
    two_patch_macro,
    unstructured_lagrange,
)
from tests.test_jax.helpers.linear_approximation import one, zero
from tests.test_jax.linear_approximation.test_conforming_block_fe_scheme import (
    ORDER as C0_ORDER,
)
from tests.test_jax.linear_approximation.test_conforming_block_fe_scheme import (
    QUAD as C0_QUAD,
)
from tests.test_jax.linear_approximation.test_conforming_block_fe_scheme import (
    _container as _c0_container,
)
from tests.test_jax.linear_approximation.test_conforming_block_fe_scheme import (
    _global_positions,
    _patch,
)

# ── the 1-D kernels alone ─────────────────────────────────────────────────────


def test_the_lagrange_kernel_reproduces_polynomials_and_injects():
    # Coarse nodal values of x^q (q <= order) interpolate to the fine nodal
    # values; coarse node j sits on fine node 2j (what makes injection legal).
    order, n_coarse = 2, 3
    mat = lagrange_prolong_1d(order, n_coarse)
    x_c = np.linspace(0.0, 1.0, order * n_coarse + 1)
    x_f = np.linspace(0.0, 1.0, 2 * order * n_coarse + 1)
    for q in range(order + 1):
        assert np.allclose(mat @ (x_c**q), x_f**q, atol=1e-13)
    assert np.allclose(mat[::2], np.eye(mat.shape[1]), atol=1e-14)


@pytest.mark.parametrize("order, regularity", [(2, 0), (3, 2)])
def test_the_spline_kernel_is_the_same_function(order, regularity):
    """Coarse spline and its fine rewriting agree pointwise (measured 2.2e-16).

    ``r = 0`` is the case the de Rham spaces need: a two-scale relation written
    for maximal regularity would be wrong there.
    """
    n_coarse = 4
    matrix = bspline_prolong_1d(n_coarse, order, regularity)
    knots_c = np.asarray(bspline_knots(n_coarse, order, regularity))
    knots_f = np.asarray(bspline_knots(2 * n_coarse, order, regularity))
    coefficients = np.random.default_rng(0).normal(
        size=bspline_n_functions(n_coarse, order, regularity)
    )
    x = np.linspace(0.0, 1.0, 97)
    coarse = BSpline(knots_c, coefficients, order)(x)
    fine = BSpline(knots_f, matrix @ coefficients, order)(x)
    assert np.max(np.abs(coarse - fine)) < 1e-14


# ── the transfers ─────────────────────────────────────────────────────────────


def _rand(shape, seed=0):
    return scimba.xp.asarray(np.random.default_rng(seed).normal(size=shape))


def _against_oracle(coarse, fine):
    def check(transfer, d_coarse):
        slow = ProjectionOracle(coarse, fine).prolong(d_coarse)
        assert np.allclose(transfer.prolong(d_coarse), slow, rtol=1e-10, atol=1e-11)

    return check


def _lagrange_ratio_three():
    # Nothing is tied to bisection; 1-to-3 is the cheapest way to say so.
    coarse, fine = lagrange_box([2], 2), lagrange_box([6], 2)
    return (
        StructuredTransfer(coarse, fine),
        coarse.dofsl.shape,
        _against_oracle(coarse, fine),
    )


def _lagrange_anisotropic():
    # One direction refined, the other kept (a piece with one cell along it).
    coarse, fine = lagrange_box([2, 3], 2), lagrange_box([4, 3], 2)
    transfer = StructuredTransfer(coarse, fine)
    assert transfer.refine == (2, 1)
    return transfer, coarse.dofsl.shape, _against_oracle(coarse, fine)


def _oracle():
    # The reference itself: restrict_primal is a projection, exact on the
    # coarse space.
    coarse, fine = lagrange_box([2], 1), lagrange_box([4], 1)

    def check(transfer, d_coarse):
        d_u = coarse.projector(lambda x: 3.0 * x[..., 0:1] + 0.5)
        back = transfer.restrict_primal(transfer.prolong(d_u))
        assert np.allclose(back, d_u, atol=1e-10)

    return ProjectionOracle(coarse, fine), coarse.dofsl.shape, check


def _nested():
    # Skewed quads: a transfer assuming tensor structure would pass on a square.
    hierarchy = mesh_hierarchy(macro_grid(2, 2), n_levels=2)
    coarse = unstructured_lagrange(hierarchy[0], 2)
    fine = unstructured_lagrange(hierarchy[1], 2)
    transfer = NestedTransfer(coarse, fine, hierarchy.children_of(0))
    # The oracle comparison is the continuity check: a fine node shared by two
    # coarse cells gets ONE value only with the multiplicity weighting.
    return transfer, coarse.dofsl.shape, _against_oracle(coarse, fine)


def _spline_anisotropic():
    coarse, fine = spline_box((2, 3), 3, 2), spline_box((4, 3), 3, 2)
    transfer = SplineTransfer(coarse, fine)
    assert transfer.parents == ((0, 0, 1, 1), (0, 1, 2))
    local, parent = transfer.local_prolongation()
    assert local.shape[0] == 4 * 3 and parent.shape == (12,)
    return transfer, coarse.dofsl.shape, _against_oracle(coarse, fine)


_MODEL = AbstractPhysicalWeakModel(dim=2)
_MODEL.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x, mu=None: one(x)))
for _side in ("south", "north"):
    _MODEL.add_boundary_condition(_side, Dirichlet(lambda x, mu=None: zero(x)))


def _nitsche_container(n_cells):
    block = BlockStructuredMesh(
        two_patch_macro(), n_cells, UnitSquareTensorized(dim=2, order=3)
    )
    schemes = [EllipticFEscheme(_MODEL, lagrange_space(m, 1)) for m in block.meshes]
    return BlockStructuredFEscheme(block, schemes, flux=SIPGFlux(sigma=10.0, h=None))


def _patch_transfer():
    # A container's DOF vector is a concatenation: the transfer is
    # block-diagonal, and an off-by-one block boundary would still give a
    # plausible, wrong prolongation.
    coarse, fine = _nitsche_container(1), _nitsche_container(2)
    transfer = PatchTransfer.structured(coarse, fine)

    def check(transfer, d_coarse):
        assert np.allclose(transfer.prolong(scimba.xp.ones(coarse.n_dofs)), 1.0)
        by_hand = scimba.xp.concatenate(
            [
                sub.prolong(block).reshape(-1)
                for sub, block in zip(transfer.transfers, coarse.split(d_coarse))
            ]
        )
        assert np.allclose(transfer.prolong(d_coarse), by_hand, atol=1e-14)

    return transfer, (coarse.n_dofs,), check


def _c0_level(n_cells):
    macro = two_patch_macro()
    return _c0_container(BlockStructuredMesh(macro, int(n_cells), C0_QUAD))


def _c0_polynomial(container):
    """A continuous Q_ORDER function, at the container's DOF positions."""
    coords, worst = _global_positions(
        container.block_mesh, container.dof_table, C0_ORDER
    )
    assert worst < 1e-13
    x, y = coords[:, 0], coords[:, 1]
    value = 1.0 + x + 2.0 * y + x * y
    if C0_ORDER >= 2:
        value = value + x * x - y * y
    return value.reshape(-1)


def _conforming():
    # Patches that SHARE their DOFs: the scatter must average, not sum (a sum
    # doubles exactly the interface DOFs, and nothing else would see it).
    coarse, fine = _c0_level(1), _c0_level(2)
    transfer = ConformingPatchTransfer.structured(coarse, fine)

    def check(transfer, d_coarse):
        prolonged = np.asarray(
            transfer.prolong(scimba.xp.asarray(_c0_polynomial(coarse)))
        )
        assert np.abs(prolonged - _c0_polynomial(fine)).max() < 1e-12
        multiplicity = np.bincount(
            np.concatenate([np.asarray(t) for t in transfer.fine_index]),
            minlength=transfer.fine_shape[0],
        )
        assert int(np.sum(multiplicity > 1)) > 0  # shared DOFs exist
        assert scimba.jit(transfer.prolong)(d_coarse).shape == (transfer.n_fine,)

    return transfer, (transfer.n_coarse,), check


_KINDS = {
    "lagrange-ratio-3": _lagrange_ratio_three,
    "lagrange-anisotropic": _lagrange_anisotropic,
    "oracle": _oracle,
    "nested-q2": _nested,
    "spline-anisotropic": _spline_anisotropic,
    "patch": _patch_transfer,
    "conforming-patch": _conforming,
}


@pytest.mark.parametrize("kind", list(_KINDS))
def test_every_transfer_has_the_transfer_properties(kind):
    transfer, coarse_shape, check = _KINDS[kind]()
    d_coarse = _rand(coarse_shape, 1)
    d_fine = transfer.prolong(d_coarse)
    r_fine = _rand(d_fine.shape, 2)
    left = scimba.xp.vdot(d_fine, r_fine)
    right = scimba.xp.vdot(d_coarse, transfer.restrict_dual(r_fine))
    assert np.allclose(left, right, rtol=1e-10, atol=1e-10)
    back = transfer.restrict_primal(d_fine)
    assert np.allclose(back, d_coarse, atol=1e-10)
    assert scimba.tree_util.tree_leaves(transfer), "matrices must be children"
    active, _ = auto_partition(transfer)
    assert scimba.tree_util.tree_leaves(active) == []
    leaves, treedef = scimba.tree_util.tree_flatten(transfer)
    rebuilt = scimba.tree_util.tree_unflatten(treedef, leaves)
    assert np.allclose(rebuilt.prolong(d_coarse), d_fine)
    if check is not None:
        check(transfer, d_coarse)


def test_the_rule_reads_the_numbering():
    """``transfer_between`` picks by what the levels DECLARE, not by class name.

    ⚠ Without the spline branch two spline levels got a ``StructuredTransfer``
    reading one coefficient in two as nodal values: no error, a wrong operator.
    A C0 container carries ``patch_to_global`` (shared DOFs, not
    block-diagonal); the Nitsche one keeps the block-diagonal transfer.
    """

    class _Scheme:
        def __init__(self, variables):
            self.variables = variables

    spline = transfer_between(
        _Scheme(spline_box((4, 4), 2, 1)), _Scheme(spline_box((8, 8), 2, 1))
    )
    assert isinstance(spline, SplineTransfer)
    coarse, fine = _c0_level(1), _c0_level(2)
    assert isinstance(transfer_between(coarse, fine), ConformingPatchTransfer)
    weak_coarse, weak_fine = (_weak(c) for c in (coarse, fine))
    weak = transfer_between(weak_coarse, weak_fine)
    assert isinstance(weak, PatchTransfer)
    assert not isinstance(weak, ConformingPatchTransfer)
    with pytest.raises(ValueError, match="PatchTransfer is the transfer it wants"):
        ConformingPatchTransfer.structured(weak_coarse, fine)


def _weak(container):
    flux = SIPGFlux(sigma=10.0 * C0_ORDER * (C0_ORDER + 1), h=None)
    return BlockStructuredFEscheme(
        container.block_mesh,
        [_patch(m) for m in container.block_mesh.meshes],
        flux=flux,
    )


def _wrong_patch_count():
    coarse, fine = _nitsche_container(1), _nitsche_container(2)
    transfer = PatchTransfer.structured(coarse, fine)
    PatchTransfer(coarse, fine, list(transfer.transfers)[:1])


def _mismatched_children():
    hierarchy = mesh_hierarchy(macro_grid(2, 2), n_levels=2)
    coarse = unstructured_lagrange(hierarchy[0], 1)
    fine = unstructured_lagrange(hierarchy[1], 1)
    NestedTransfer(coarse, fine, np.zeros((3, 4), dtype=int))


_REFUSALS = {
    "mixed-degrees": (
        lambda: StructuredTransfer(lagrange_box([2], 1), lagrange_box([4], 2)),
        "p-transfer",
    ),
    "non-integer-ratio": (
        lambda: StructuredTransfer(lagrange_box([2], 1), lagrange_box([3], 1)),
        "integer ratio",
    ),
    "spline-degree": (
        lambda: SplineTransfer(spline_box((4, 4), 2, 1), spline_box((8, 8), 3, 2)),
        "degree AND regularity",
    ),
    "spline-regularity": (
        lambda: SplineTransfer(spline_box((4, 4), 2, 1), spline_box((8, 8), 2, 0)),
        "degree AND regularity",
    ),
    # the message names the transfer to use instead
    "spline-on-nodal": (
        lambda: SplineTransfer(lagrange_box([4, 4], 2), lagrange_box([4, 4], 2)),
        "StructuredTransfer",
    ),
    "patch-count": (_wrong_patch_count, "transfers"),
    "children-table": (_mismatched_children, "children_of"),
}


@pytest.mark.parametrize("case", list(_REFUSALS))
def test_a_wrong_pair_is_refused(case):
    build, match = _REFUSALS[case]
    with pytest.raises(ValueError, match=match):
        build()


# ── a cycle on the containers (regressions) ───────────────────────────────────


@pytest.mark.parametrize("kind", ["nitsche-omega-1", "conforming"])
def test_a_two_level_cycle_on_a_container_contracts(kind):
    """Regression: the containers declare their strongly imposed Dirichlet rows.

    Before (2026-10-12) ``Level.constrained`` was None on the Nitsche
    container, the cycle wrote coarse corrections into DOFs that must keep
    their value, and undamped Jacobi diverged (8.06); measured 0.51 since.
    The C0 container imposes Dirichlet strongly too: without the
    cancellation the cycle diverges (measured 0.153 with omega = 2/3).
    """
    if kind == "conforming":
        coarse, fine = _c0_level(1), _c0_level(2)
        transfer = ConformingPatchTransfer.structured(coarse, fine)
        omega, bound = 2 / 3, 0.5
    else:
        coarse, fine = _nitsche_container(1), _nitsche_container(2)
        transfer = PatchTransfer.structured(coarse, fine)
        omega, bound = 1.0, 0.7
    levels = [level_from_scheme(coarse), level_from_scheme(fine)]
    hierarchy = Hierarchy(levels, [transfer])
    assert hierarchy.finest.constrained is not None
    mg = MG(hierarchy, DampedJacobiSmoother(omega=omega), nu_pre=2, nu_post=2)
    b = _rand((hierarchy.finest.n_dofs,), 3)
    rate, norms = contraction(
        lambda u: mg.cycle(u, b), scimba.jit(hierarchy.finest.matvec), b
    )
    assert rate < bound, f"contraction {rate:.3f}, norms {norms}"
