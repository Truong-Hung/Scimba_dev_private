"""Slow runs moved from tests/test_jax/linear_approximation/test_schwarz_coarse_spaces.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_schwarz import (
    _high_contrast_scheme,
    _matvec,
    _poisson,
)
from test_jax.linear_approximation.test_schwarz_coarse_spaces import (
    _contrast_iterations,
    _z,
)

import scimba
from scimba_jax.linear_approximation.solvers.schwarz import GDSWCoarse, Subdomains
from scimba_jax.linear_approximation.solvers.schwarz import coarse as coarse_module
from scimba_jax.linear_approximation.solvers.schwarz import local as local_module
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme


@pytest.mark.parametrize("reduced", [False, True])
def bench_gdsw_extensions_by_banded_solves(monkeypatch, reduced):
    """With the operator's triplets the extensions are banded solves read off
    the entries (no dense closure block): the same ``Z`` as the dense probed
    blocks of a plain matvec, concrete and traced, one seed per batch or all
    at once. The banded storage is below the dense one (Q2, 3 x 3 seeds of
    4 x 4 cells: 3 n_b m^2 against w^2)."""
    scheme = _poisson(12, order=2)
    rule = Subdomains(parts=(3, 3), overlap=1)
    space = GDSWCoarse(rule, reduced=reduced)
    operator = level_from_scheme(scheme).matvec
    reference = _z(space.setup(scheme, _matvec(scheme)))
    for budget in (1, local_module.BANDED_ENTRY_BYTES):
        monkeypatch.setattr(local_module, "BANDED_ENTRY_BYTES", budget)
        state = space.setup(scheme, operator)
        np.testing.assert_allclose(_z(state), reference, atol=1e-13)
        traced = scimba.jit(lambda op: space.setup(scheme, op).blocks[2])(operator)
        state.blocks = (*state.blocks[:2], traced)
        np.testing.assert_allclose(_z(state), reference, atol=1e-13)
    topology = coarse_module._gdsw_topology(scheme, rule, reduced)
    ((plan, _),) = topology["extension"].values()
    n, n_b, m = plan["shape"]
    assert 3 * n_b * m * m < topology["closure"].width ** 2


def bench_gdsw_follows_one_channel_per_edge():
    """The channel bench of ``test_schwarz.py`` (one-cell channels across the
    interfaces, stopped near the walls): each edge of the 4 x 4 split is
    crossed by one channel at most, and the edge function, extended with the
    operator, follows it. Measured (CG, contrast 1 / 1e2 / 1e4 / 1e6): GDSW
    16 / 16 / 16 / 17, RGDSW 18 / 23 / 24 / 24, Nicolaides 20 / 25 / 26 / 26
    (geometric 16 / 25 / 28 / 28, GenEO nev = 12 tau = 0.5 18 / 18 / 18 /
    21, one level 22 / 36 / 43 / 48)."""
    gdsw = [_contrast_iterations(_high_contrast_scheme(c), "gdsw") for c in (1.0, 1e6)]
    nicolaides = [
        _contrast_iterations(_high_contrast_scheme(c), "nicolaides") for c in (1.0, 1e6)
    ]
    assert gdsw[1] <= gdsw[0] + 3, gdsw
    assert gdsw[1] < 25, gdsw  # the geometric coarse space needs 28
    assert nicolaides[1] >= nicolaides[0] + 3, nicolaides  # Z ignores kappa
