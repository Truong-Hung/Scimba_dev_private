"""Continuous decoder on the annulus with mixed conditions (paper Sec. 7.7, P3).

    -Lap u = 0 on 0.25 < |x| < 1,
    u = 1 - ln(mu)/ln 4 on the outer circle (Dirichlet),
    du/dn + u = 2 + (4 - ln mu)/ln 4 on the inner circle (Robin, n outward),
    exact u = 1 - ln(mu |x|)/ln 4,  mu in [2.4, 2.6].

Q1 quadrilaterals (16 x 128) of an unstructured mesh wrapped in angle; the
polygon approximates the circles, so the errors are reported against the FOM,
and the FOM against the exact solution separately. The FE data are affine in
ln(mu): the homogeneous snapshots lie on a line (POD r = 2 exact, test T9).
Targets: linear ROM < 1e-10; decoder r = 1 < 1e-4 vs FOM.
Outputs: ``outputs/continuous_decoder_annulus.{png,json}``.

Run: ``uv run python examples/examples_jax/rom/continuous_decoder_annulus.py``
(``--quick`` for a small smoke run).
"""

import sys

from continuous_decoder_common import run  # noqa: E402

import scimba
from scimba_jax.rom.manifold import continuous_problems as cp
from scimba_jax.rom.manifold.continuous_training import TrainingConfig

QUICK = "--quick" in sys.argv


def exact(x, mu):
    return cp.annulus_exact(scimba.xp.asarray(x), scimba.xp.asarray(mu))


if __name__ == "__main__":
    n_train, n_test = (20, 5) if QUICK else (100, 20)
    mesh = [4, 16] if QUICK else [16, 128]
    run(
        "continuous_decoder_annulus" + ("_quick" if QUICK else ""),
        cp.annulus_problem(*mesh),
        cp.latin_hypercube(n_train, cp.ANNULUS_BOX, 0),
        cp.latin_hypercube(n_test, cp.ANNULUS_BOX, 1),
        r_decoder=1,
        config=TrainingConfig(
            steps=200 if QUICK else 20000,
            learning_rate=2e-3,
            batch_snapshots=32,
            batch_dofs=1024,
            seed=0,
        ),
        hidden=[64, 64, 64, 64],
        exact=exact,
        # the homogeneous snapshots have rank 2 (a line): modes 3+ are zero
        pod_ranks=range(1, 3),
        validation=cp.latin_hypercube(5 if QUICK else 20, cp.ANNULUS_BOX, 2),
        problem_spec={"name": "annulus", "args": mesh},
    )
