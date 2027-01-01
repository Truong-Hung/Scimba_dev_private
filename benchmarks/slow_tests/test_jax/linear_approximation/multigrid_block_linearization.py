"""Slow runs moved from tests/test_jax/linear_approximation/test_multigrid_block_linearization.py (each took more than 10 s)."""

import pytest
from test_jax.linear_approximation.test_multigrid_block_linearization import (
    MG,
    DampedJacobiSmoother,
    EllipticFEscheme,
    _apply,
    _dg_hierarchy,
    _fem_hierarchy,
    _rate,
    build_hierarchy_structured,
    fem,
    np,
    scimba,
)

from scimba_jax.linear_approximation.solvers.smoothers import BlockJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import assemble_level_operator


@pytest.mark.parametrize(
    "label, build, smoother",
    [
        ("FEM Q1, 2 levels", _fem_hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0)),
        # Block Jacobi, as ``test_multigrid_dg`` uses it; that file asserts
        # the rate under 0.60 on this problem (0.51 measured, point Jacobi 0.62).
        ("DG Q2, 2 levels", _dg_hierarchy, BlockJacobiSmoother(linear_pde=True)),
    ],
)
def bench_block_levels_reproduce_the_jvp_hierarchy(label, build, smoother):
    with_jvp, with_blocks = build("jvp"), build("blocks")
    assert all(level.blocks is None for level in with_jvp.levels)
    assert all(level.blocks is not None for level in with_blocks.levels)

    fine = with_blocks.finest
    v = scimba.random.normal(scimba.random.key(0), (fine.n_dofs,))

    # 2e-15 measured (FEM): same Jacobian, other summation order.
    gap = scimba.xp.abs(_apply(with_blocks.finest, v) - _apply(with_jvp.finest, v))
    assert float(gap.max()) < 1e-12, label
    coarse_gap = scimba.xp.abs(
        assemble_level_operator(with_blocks.levels[0])
        - assemble_level_operator(with_jvp.levels[0])
    )
    assert float(coarse_gap.max()) < 1e-12, label

    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=fine.n_dofs))
    rate_jvp = _rate(MG(with_jvp, smoother, nu_pre=2, nu_post=2), with_jvp, b)
    rate_blocks = _rate(MG(with_blocks, smoother, nu_pre=2, nu_post=2), with_blocks, b)
    # 0.1050 (FEM, measured on 3 levels; bound not probed at 2 levels) and
    # 0.51 (DG), both modes: the cycle does not know which
    # operator it applies. The equality is the test; the bound is a guard.
    assert rate_blocks < 0.6, label
    assert abs(rate_blocks - rate_jvp) < 1e-6, label


def bench_relinearise_reassembles_the_blocks():
    """The blocks depend on the point on a nonlinear problem: a refresh moves them."""

    def scheme(n_cells):
        base = fem._nonlinear_scheme(n_cells)
        return EllipticFEscheme(base.pde, base.variables, linearization="blocks")

    # Rediscretised: every level reassembles at its restricted point.
    hierarchy = build_hierarchy_structured(
        scheme, (6, 6), 2, coarse_blocks="rediscretised"
    )
    mg = MG(hierarchy, DampedJacobiSmoother(omega=0.6))
    fine = scimba.xp.asarray(
        np.random.default_rng(0).normal(size=hierarchy.finest.n_dofs)
    )
    moved = mg.relinearise(fine)
    for level in moved.hierarchy.levels:
        expected = scimba.jit(EllipticFEscheme.element_matrices)(
            level.scheme, level.dofsl_lin
        )
        assert float(scimba.xp.abs(level.blocks - expected).max()) < 1e-12
    # And the blocks did change: A = 1 + 10 u^2 is not the operator at zero.
    before = hierarchy.finest.blocks
    assert float(scimba.xp.abs(moved.hierarchy.finest.blocks - before).max()) > 1e-3
    # Galerkin: the finest reassembles, the coarse level is the PROJECTION of
    # the finest's new blocks -- not a reassembly at the restricted point,
    # which on a nonlinear problem is another matrix.
    galerkin = build_hierarchy_structured(scheme, (6, 6), 2, coarse_blocks="galerkin")
    moved = MG(galerkin, DampedJacobiSmoother(omega=0.6)).relinearise(fine)
    coarse, finest = moved.hierarchy.levels
    expected = scimba.jit(EllipticFEscheme.element_matrices)(
        finest.scheme, finest.dofsl_lin
    )
    assert float(scimba.xp.abs(finest.blocks - expected).max()) < 1e-12
    projected = galerkin.projectors[0](finest.blocks)
    assert float(scimba.xp.abs(coarse.blocks - projected).max()) < 1e-12
    rediscretised = scimba.jit(EllipticFEscheme.element_matrices)(
        coarse.scheme, coarse.dofsl_lin
    )
    assert float(scimba.xp.abs(coarse.blocks - rediscretised).max()) > 1e-3
    # The original hierarchy keeps its own.
    assert float(scimba.xp.abs(hierarchy.finest.blocks - before).max()) == 0.0


def bench_smoothers_read_the_blocks_instead_of_probing():
    """Jacobi's diagonal and Schwarz's dense blocks come out of the COO, exactly.

    The probed and the read versions must agree to rounding: a wrong Dirichlet
    composition in ``coo_from_blocks`` (a corner node counted once per side)
    showed up here first as a cycle rate of 0.115 against 0.050.
    """
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        coloured_jacobi,
    )
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz

    for build in (_fem_hierarchy, _dg_hierarchy):
        with_jvp, with_blocks = build("jvp"), build("blocks")
        fine_jvp, fine_blocks = with_jvp.finest, with_blocks.finest
        assert hasattr(fine_blocks.matvec, "coo")
        probed = coloured_jacobi(fine_jvp.scheme, fine_jvp.dofsl_lin, fine_jvp.matvec)
        read = coloured_jacobi(
            fine_blocks.scheme, fine_blocks.dofsl_lin, fine_blocks.matvec
        )
        assert (
            float(scimba.xp.max(scimba.xp.abs(probed.inverse - read.inverse))) < 1e-12
        )
        # Coarse operator: one scatter of the triplets against the probed columns.
        gap = scimba.xp.abs(
            assemble_level_operator(with_blocks.levels[0])
            - assemble_level_operator(with_jvp.levels[0])
        )
        assert float(gap.max()) < 1e-12
        schwarz = Schwarz()
        state_probed = schwarz.setup(
            fine_jvp.scheme, fine_jvp.dofsl_lin, matvec=fine_jvp.matvec
        )
        state_read = schwarz.setup(
            fine_blocks.scheme, fine_blocks.dofsl_lin, matvec=fine_blocks.matvec
        )
        # the same factors; the read operator's state also carries its rows
        # (the sweep's local residuals, solvers NOTES "Sweep by colour
        # groups"), so the states are compared by what they apply
        rhs = scimba.xp.asarray(
            np.random.default_rng(2).normal(size=int(fine_jvp.n_dofs))
        )
        leaves = scimba.tree_util.tree_leaves
        applied = [state.apply(rhs) for state in (state_probed, state_read)]
        swept = [
            schwarz.smooth(state, rhs * 0, rhs, 1, fine_blocks.matvec)
            for state in (state_probed, state_read)
        ]
        for a, b in (applied, swept):
            assert float(scimba.xp.max(scimba.xp.abs(a - b))) < 1e-10
        if build is _dg_hierarchy:
            # The cell-block smoother: `jacfwd` of the full residual per cell
            # on the "jvp" level, the `cells` of the element matrices on the
            # "blocks" one. 6.8e-14 measured on a 24x24 Q2.
            block = BlockJacobiSmoother(linear_pde=True)
            state_probed = block.setup(
                fine_jvp.scheme, fine_jvp.dofsl_lin, matvec=fine_jvp.matvec
            )
            state_read = block.setup(
                fine_blocks.scheme, fine_blocks.dofsl_lin, matvec=fine_blocks.matvec
            )
            for a, b in zip(leaves(state_probed), leaves(state_read)):
                assert float(scimba.xp.max(scimba.xp.abs(a - b))) < 1e-10
