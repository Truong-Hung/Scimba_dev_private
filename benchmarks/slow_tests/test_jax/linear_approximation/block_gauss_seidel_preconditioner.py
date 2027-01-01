"""Slow runs moved from tests/test_jax/linear_approximation/test_block_gauss_seidel_preconditioner.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation import test_block_jacobi_container as box
from test_jax.linear_approximation.test_block_gauss_seidel_preconditioner import (
    _cg_iterations,
    _reference_sweep,
    small,
)

import scimba
from scimba_jax.linear_approximation.solvers.preconditioners import (
    BlockGaussSeidelPreconditioner,
    BlockJacobiPreconditioner,
)


def bench_cg_iterations_are_not_worse_than_block_jacobi():
    jacobi = _cg_iterations(
        BlockJacobiPreconditioner(uniform_mesh=False, linear_pde=True)
    )
    gs = _cg_iterations(
        BlockGaussSeidelPreconditioner(uniform_mesh=False, linear_pde=True)
    )
    print(f"\n[CG, SIPG Q1 8 x 4 cells] block Jacobi {jacobi}, block GS {gs}")
    assert gs <= jacobi


def bench_the_preconditioner_is_symmetric_positive_definite(small):
    scheme, dofsl, matvec, dense, _ = small
    n = dense.shape[0]
    jvp = type(scheme)._make_jvp_base_fn()
    for n_sweeps in (1, 2):
        pc = BlockGaussSeidelPreconditioner(
            n_sweeps=n_sweeps, uniform_mesh=False, linear_pde=True
        )
        apply = pc.build(
            scheme,
            dofsl,
            None,
            lambda d, w: jvp(scheme, d, w.reshape(dofsl.shape)),
        )
        m_inv = box._dense(scimba.jit(apply), n)
        assert np.abs(m_inv - m_inv.T).max() < 1e-10 * np.abs(m_inv).max()
        assert np.linalg.eigvalsh((m_inv + m_inv.T) / 2).min() > 0.0


def bench_one_symmetric_pair_matches_two_dense_sweeps(small):
    scheme, dofsl, matvec, dense, cells = small
    n = dense.shape[0]
    jvp = type(scheme)._make_jvp_base_fn()
    pc = BlockGaussSeidelPreconditioner(n_sweeps=1, uniform_mesh=False, linear_pde=True)
    apply = pc.build(
        scheme, dofsl, None, lambda d, w: jvp(scheme, d, w.reshape(dofsl.shape))
    )
    b = np.random.default_rng(1).normal(size=n)
    got = np.asarray(apply(scimba.xp.asarray(b)))
    x = _reference_sweep(dense, np.zeros(n), b, cells)
    x = _reference_sweep(dense, x, b, cells, reverse=True)
    assert np.abs(got - x).max() < 1e-12
