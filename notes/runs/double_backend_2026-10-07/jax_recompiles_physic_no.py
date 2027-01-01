"""What JAX recompiles when the physic-NO example trains a second time.

Usage: jax_recompiles_physic_no.py [physics]
Each compilation of the second call is printed with the scimba lines it comes
from; jax_explain_cache_misses gives the reason (on stderr).
"""

import collections
import logging
import sys
import time
import traceback

import jax

import scimba

scimba.set_backend("jax")
sys.path.insert(0, "examples/examples_jax/neural_operators/physic_no")
import laplacian_2d_strong_residual_fno as ex  # noqa: E402

physics = "physics" in sys.argv[1:]
key = ex.key
compiles = collections.Counter()
recording = [False]


class Where(logging.Filter):
    def filter(self, record):
        message = record.getMessage()
        if recording[0] and message.startswith("Compiling"):
            frames = [
                f"{f.filename.split('src/')[-1]}:{f.lineno}"
                for f in traceback.extract_stack()
                if "/src/scimba" in f.filename
            ][-3:]
            compiles[(message.split(" with ")[0][:90], tuple(frames))] += 1
        return True


logging.getLogger("jax._src.interpreters.pxla").addFilter(Where())
jax.config.update("jax_log_compiles", True)


PROJECTORS = {}


def stage(epochs):
    global key
    if "reuse" in sys.argv[1:] and "p" in PROJECTORS:
        projector = PROJECTORS["p"]
        colloc = ex.N_COLLOC if physics else 0
    elif physics:
        projector = ex.PhysicNOProjector(
            ex.train_models, ex.space, ex.sampler, optimizer="Adam",
            learning_rate=ex.LEARNING_RATE, losses=ex.losses,
        )
        colloc = ex.N_COLLOC
    else:
        projector = ex.PhysicNOProjector(
            ex.train_models, ex.space, ex.sampler, optimizer="Adam",
            learning_rate=ex.LEARNING_RATE, only_data=True,
            weights={"data": [ex.WEIGHT_DATA]},
        )
        colloc = 0
    PROJECTORS["p"] = projector
    t0 = time.perf_counter()
    key, _ = projector.project(
        key, ex.space, epochs, ex.BATCH_SIZE, n_colloc=colloc, n_bc_colloc=0,
        n_dl_colloc=ex.N_SENSORS, verbose=False,
    )
    return time.perf_counter() - t0


print(f"first call {stage(3):.2f} s")
recording[0] = True
jax.config.update("jax_explain_cache_misses", True)
print(f"second call {stage(3):.2f} s, {sum(compiles.values())} compilations:")
for (name, frames), n in compiles.most_common(12):
    print(f"  {n:3d}  {name}")
    for f in frames:
        print(f"         {f}")
