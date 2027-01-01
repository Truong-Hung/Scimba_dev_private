"""Per-epoch time of the strong-residual FNO example (both stages), JAX or torch.

Usage: profile_physic_no.py N_EPOCHS [profile]   (backend from SCIMBA_BACKEND)
"""

import cProfile
import io
import pathlib
import pstats
import sys
import time

import scimba

sys.path.insert(0, "examples/examples_jax/neural_operators/physic_no")
import laplacian_2d_strong_residual_fno as ex  # noqa: E402

n = int(sys.argv[1])
key = ex.key


PROJECTORS = {}


def stage(physics, epochs):
    global key
    if physics in PROJECTORS:  # the second call reuses the projector: no recompilation
        projector = PROJECTORS[physics]
        colloc = ex.N_COLLOC if physics else 0
    elif physics:
        projector = ex.PhysicNOProjector(
            ex.train_models, ex.space, ex.sampler, optimizer="Adam",
            learning_rate=ex.LEARNING_RATE, losses=ex.losses,
        )
        colloc = ex.N_COLLOC
    else:
        projector = ex.data_projector
        colloc = 0
    PROJECTORS[physics] = projector
    t0 = time.perf_counter()
    key, _ = projector.project(
        key, ex.space, epochs, ex.BATCH_SIZE, n_colloc=colloc, n_bc_colloc=0,
        n_dl_colloc=ex.N_SENSORS, verbose=True,
    )
    return time.perf_counter() - t0


for physics in (False, True):
    name = "physics" if physics else "data"
    first = stage(physics, n)
    second = stage(physics, n)
    print(f"{name:8s} {n} epochs: first {first:6.2f} s  second {second:6.2f} s  ({1e3 * second / n:7.1f} ms/epoch)", flush=True)
if "profile" in sys.argv[2:]:
    profile = cProfile.Profile()
    profile.enable()
    stage(True, n)
    profile.disable()
    for key_ in ("tottime", "cumulative"):
        out = io.StringIO()
        pstats.Stats(profile, stream=out).sort_stats(key_).print_stats(28)
        lines = out.getvalue().splitlines()
        start = next(i for i, line in enumerate(lines) if "ncalls" in line)
        print(f"--- by {key_}")
        for line in lines[start : start + 29]:
            print(line.replace(str(pathlib.Path.cwd()) + "/", "")[:170])
