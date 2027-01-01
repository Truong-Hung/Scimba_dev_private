"""Slow runs moved from tests/test_jax/rom/test_collocation.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.rom.test_collocation import (  # noqa: F401
    SOPTPoints,
    case,
)

from scimba_jax.rom.hyperreduction import QDEIMPoints, ResidualDEIM


def bench_residual_deim_points_keyword(case):
    """``points=QDEIMPoints()`` on the collateral modes is ``method="qdeim"``."""
    kw = {"basis": case.basis}
    a = case.build(ResidualDEIM(method="qdeim", oversampling=2.0), **kw)
    b = case.build(ResidualDEIM(oversampling=2.0, points=QDEIMPoints()), **kw)
    za, zb = a.solve_batch(case.test), b.solve_batch(case.test)
    assert np.array_equal(np.asarray(za), np.asarray(zb))
    c = case.build(ResidualDEIM(oversampling=2.0, points=SOPTPoints()), **kw)
    d = case.build(ResidualDEIM(oversampling=2.0, points=SOPTPoints("state")), **kw)
    assert (
        c.report()["hyper_reduction"] == "ResidualDEIM(SOPTPoints(source='residual'))"
    )
    for rom in (c, d):
        assert np.all(np.isfinite(np.asarray(rom.solve_batch(case.test))))
