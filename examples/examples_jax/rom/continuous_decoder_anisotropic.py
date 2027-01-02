"""Continuous decoder on the anisotropic diffusion problem (paper Sec. 7.6, P2).

    -div(D grad u) = f on (0, 1)^2,  u = 0 on the boundary,
    D = [[eps x^2 + y^2, (eps-1) x y], [(eps-1) x y, x^2 + eps y^2]],
    f = exp(-((x-mu1)^2 + (y-mu2)^2) / (0.025 sigma^2)),
    mu = (mu1, mu2, eps, sigma) in [0.4,0.6]^2 x [0.01,1] x [0.1,0.8].

No closed form: the reference is the FOM (Q1, 65 x 65 nodes). 400 Latin
hypercube training parameters; test = the three fixed sets of the paper plus
47 held-out Latin hypercube points. Decoder r = p = 4 against POD r = 1..16
(no hard target). Outputs: ``outputs/continuous_decoder_anisotropic.{png,json}``.

Run: ``uv run python examples/examples_jax/rom/continuous_decoder_anisotropic.py``
(``--quick`` for a small smoke run).
"""

import sys

import numpy as np
from continuous_decoder_common import run  # noqa: E402

from scimba_jax.rom.manifold import continuous_problems as cp
from scimba_jax.rom.manifold.continuous_training import TrainingConfig

QUICK = "--quick" in sys.argv

if __name__ == "__main__":
    n_train, n_test = (40, 3) if QUICK else (400, 47)
    n_nodes = 17 if QUICK else 65
    test = np.concatenate(
        [cp.ANISOTROPIC_TESTS, cp.latin_hypercube(n_test, cp.ANISOTROPIC_BOX, 1)]
    )
    run(
        "continuous_decoder_anisotropic" + ("_quick" if QUICK else ""),
        cp.anisotropic_problem(n_nodes),
        cp.latin_hypercube(n_train, cp.ANISOTROPIC_BOX, 0),
        test,
        r_decoder=4,
        config=TrainingConfig(
            steps=200 if QUICK else 20000,
            learning_rate=2e-3,
            batch_snapshots=32,
            batch_dofs=1024,
            seed=0,
        ),
        hidden=[64, 64, 64, 64],
        pod_ranks=range(1, 5) if QUICK else range(1, 17),
        validation=cp.latin_hypercube(6 if QUICK else 40, cp.ANISOTROPIC_BOX, 2),
        problem_spec={"name": "anisotropic", "args": [n_nodes]},
    )
