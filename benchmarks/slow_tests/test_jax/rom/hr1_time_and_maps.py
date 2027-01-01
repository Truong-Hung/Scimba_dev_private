"""Slow runs moved from tests/test_jax/rom/test_hr1_time_and_maps.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.rom.test_hr1_time_and_maps import (  # noqa: F401
    burgers,
)

from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import CollocatedResidual, ResidualDEIM
from scimba_jax.rom.time_scheme import ReducedTimeScheme


@pytest.mark.parametrize(
    "name,projection,hyper",
    [
        ("galerkin ECSW", "galerkin", "ecsw"),
        ("LSPG residual DEIM", "lspg", ResidualDEIM(oversampling=2.0)),
        ("collocated LSPG", "lspg", CollocatedResidual()),
    ],
)
def bench_bdf2_is_second_order(burgers, name, projection, hyper):
    problem, snaps, basis, mus = burgers
    kw = {"projection": "lspg"} if projection == "lspg" else {}
    rom = ReducedModel.build(
        problem, basis, snaps, time_stride=2, hyper_reduction=hyper, **kw
    )
    final = 0.04

    def last(scheme, k):
        step = ReducedTimeScheme(rom, final / k, projection, 6, scheme=scheme)
        return np.asarray(step.trajectories(mus, 0.0, k))[:, -1]

    ratios = {}
    for scheme in ("implicit_euler", "bdf2"):
        ref = last(scheme, 160)
        errors = [np.abs(last(scheme, k) - ref).max() for k in (10, 20)]
        ratios[scheme] = errors[0] / errors[1]
    print(
        f"{name}: error ratio dt -> dt/2, implicit Euler {ratios['implicit_euler']:.2f}"
        f", BDF2 {ratios['bdf2']:.2f}"
    )
    assert 1.7 < ratios["implicit_euler"] < 2.5
    assert 3.4 < ratios["bdf2"] < 4.8
    traj = ReducedTimeScheme(rom, 0.004, projection, 2, scheme="bdf2").trajectories(
        mus, 0.0, 6
    )
    assert traj.shape == (2, 7, 5)
    with pytest.raises(ValueError, match="scheme"):
        ReducedTimeScheme(rom, 0.004, projection, scheme="bdf3")
