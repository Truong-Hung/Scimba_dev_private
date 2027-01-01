"""Slow runs moved from tests/test_jax/linear_approximation/test_block_schur_spaces.py (each over 5 s); run by hand, not by pytest."""

from test_jax.linear_approximation.test_block_schur_spaces import stokes

from scimba_jax.linear_approximation.solvers.schur import SpaceLayout, block_layout


def bench_the_layout_follows_the_scheme(stokes):
    scheme, zeros, _, _ = stokes
    assert isinstance(block_layout(scheme, zeros), SpaceLayout)
