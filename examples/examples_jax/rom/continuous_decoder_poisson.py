"""Continuous decoder on the low-frequency Poisson problem (paper Sec. 7.5, P1).

    -Lap u = f on (-pi/2, pi/2)^2,  u = 0 on the boundary,
    u = exp(-((x-mu1)^2 + (y-mu2)^2)/2) sin(2x) sin(2y),  mu in [-0.5, 0.5]^2.

Q1 FEM on 65 x 65 nodes; 400 Latin hypercube training parameters, 50 held-out.
POD-Galerkin / POD-LSPG for r = 1..16 against the continuous decoder D(z, x)
with r = p = 2 (Galerkin and LSPG, no hyper-reduction then ECSW). Targets:
decoder mean relative L2 error vs FOM < 1e-2 and better than POD at r = 2.
Outputs: ``outputs/continuous_decoder_poisson.{png,json}``.

Run: ``uv run python examples/examples_jax/rom/continuous_decoder_poisson.py``
(``--quick`` for a smoke run, ``--small`` for a 33 x 33 run; ECSW runs in ``--quick`` only).
"""

import sys

from continuous_decoder_common import run  # noqa: E402

import scimba
from scimba_jax.rom.manifold import continuous_problems as cp
from scimba_jax.rom.manifold.continuous_training import TrainingConfig

QUICK = "--quick" in sys.argv
#: A second, smaller run (33 x 33 nodes, 100 train / 20 test, 5000 steps).
#: ECSW runs only at N <= ECSW_MAX_DOFS (the --quick run, 17 x 17 nodes).
SMALL = "--small" in sys.argv


def exact(x, mu):
    return cp.poisson_exact(scimba.xp.asarray(x), scimba.xp.asarray(mu))


if __name__ == "__main__":
    n_train, n_test = (40, 6) if QUICK else ((100, 20) if SMALL else (400, 50))
    suffix = "_quick" if QUICK else ("_n33" if SMALL else "")
    n_nodes = 17 if QUICK else (33 if SMALL else 65)
    run(
        "continuous_decoder_poisson" + suffix,
        cp.poisson_problem(n_nodes),
        cp.latin_hypercube(n_train, cp.POISSON_BOX, 0),
        cp.latin_hypercube(n_test, cp.POISSON_BOX, 1),
        r_decoder=2,
        config=TrainingConfig(
            steps=200 if QUICK else (5000 if SMALL else 20000),
            learning_rate=2e-3,
            batch_snapshots=32,
            batch_dofs=1024,
            seed=0,
        ),
        hidden=[64, 64, 64, 64],
        exact=exact,
        pod_ranks=range(1, 5) if QUICK else range(1, 17),
        validation=cp.latin_hypercube(
            6 if QUICK else (20 if SMALL else 40), cp.POISSON_BOX, 2
        ),
        problem_spec={"name": "poisson", "args": [n_nodes]},
    )
