"""Saving and reloading a continuous decoder without retraining.

S1 save then load: same ``decode(z, mu)`` at random ``z`` and the same online
solve (Galerkin and LSPG); S2 the ``.pth`` files give the npz result; S3 a
wrong mesh or a wrong ``r`` raises; S4 loading works in a fresh process. Also:
the best checkpoint is the lowest validation error.
"""

import json
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.rom.manifold import continuous_problems as cp
from scimba_jax.rom.manifold.continuous_io import load_model, load_spec, save_model
from scimba_jax.rom.manifold.continuous_training import (
    TrainingConfig,
    train_continuous_decoder,
)
from scimba_jax.rom.nonlinear import NonlinearROM
from tests.test_jax.helpers import rom_continuous_cases as cc

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def case():
    return cc.ContinuousCase("poisson", 2, 24, 4)


@pytest.fixture(scope="module")
def run(case, tmp_path_factory):
    """A short training with validation, both checkpoints saved."""
    folder = tmp_path_factory.mktemp("run")
    config = TrainingConfig(
        steps=400, steps_per_block=100, batch_snapshots=8, batch_dofs=32
    )
    values = case.values.T
    trained, history = train_continuous_decoder(
        case.manifold(key=0), values[:18], config, validation=values[18:]
    )
    meta = {"problem": {"name": "poisson", "args": [9]}, "seed": 0}
    save_model(folder, trained, which="last", mean_code=np.full(2, 0.1), metadata=meta)
    save_model(folder, history.best, which="best", metadata=meta)
    return folder, trained, history


def _rom(case, manifold, projection):
    return NonlinearROM.build(
        case.problem,
        None,
        case.train,
        manifold=manifold,
        snapshots=case.snapshots,
        hyper_reduction="none",
        projection=projection,
        n_iterates=0,
    )


def _decodes(manifold, case):
    zs = np.random.default_rng(5).normal(size=(6, 2))
    return np.stack(
        [np.asarray(manifold.decode(scimba.xp.asarray(z), case.test[0])) for z in zs]
    )


def test_best_is_the_lowest_validation_error(run):
    _, _, history = run
    errors = history.validation_error
    assert len(errors) == 4
    assert history.best_step == history.steps[int(np.argmin(errors))]
    print(f"validation errors {errors}, best step {history.best_step}")


def test_s1_save_load_same_decode_and_solve(case, run):
    folder, trained, _ = run
    loaded, spec, extras = load_model(folder, best=False)
    gap = np.abs(_decodes(loaded, case) - _decodes(trained, case)).max()
    assert gap <= 1e-12
    assert np.allclose(np.asarray(extras["mean_code"]), 0.1)
    assert spec["problem"]["name"] == "poisson" and spec["r"] == 2
    for projection in ("galerkin", "lspg"):
        # from the mean code (as the examples): from z = 0 the 40-step decoder
        # runs away at the first mu (|z| ~ 250), where rounding dominates
        z0, rep = _rom(case, trained, projection).solve_batch(
            case.test, return_report=True, initial="mean"
        )
        z1 = _rom(case, loaded, projection).solve_batch(case.test, initial="mean")
        if projection == "galerkin":  # LSPG stalls near tol on this small net
            assert np.asarray(rep.converged).all()
        z0, z1 = np.asarray(z0), np.asarray(z1)
        assert np.abs(z1 - z0).max() <= 1e-10
        print(
            f"S1 {projection}: decode gap {gap:.1e}, z* gap {np.abs(z1 - z0).max():.1e}"
        )


def test_s2_pth_equals_npz(case, run):
    pytest.importorskip("torch")
    folder, _, _ = run
    a, _, _ = load_model(folder, fmt="npz")
    b, _, _ = load_model(folder, fmt="pth")
    assert np.abs(_decodes(a, case) - _decodes(b, case)).max() == 0.0
    la = scimba.tree_util.tree_leaves((a.phi.network, a.encoder))
    lb = scimba.tree_util.tree_leaves((b.phi.network, b.encoder))
    assert all(x.dtype == np.float64 and np.array_equal(x, y) for x, y in zip(la, lb))


def test_s3_wrong_mesh_or_r_raises(run, tmp_path):
    folder, _, _ = run
    with pytest.raises(ValueError, match="mesh mismatch"):
        load_model(folder, space=cp.poisson_problem(11).shared)
    with pytest.raises(ValueError, match="latent dimension mismatch"):
        load_model(folder, r=3)
    # a spec edited to another r no longer matches the saved decoder
    bad = tmp_path / "bad"
    (bad / "checkpoints").mkdir(parents=True)
    src = folder / "checkpoints" / "best"
    dst = bad / "checkpoints" / "best"
    dst.mkdir()
    for f in src.iterdir():
        dst.joinpath(f.name).write_bytes(f.read_bytes())
    spec = load_spec(bad)
    spec["r"] = 3
    (dst / "spec.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="latent dimension mismatch"):
        load_model(bad)


def test_s4_fresh_process(case, run):
    folder, _, _ = run
    loaded, _, _ = load_model(folder)
    expected = _decodes(loaded, case)
    code = (
        "import jax, numpy as np, scimba\n"
        "jax.config.update('jax_enable_x64', True)\n"
        "from scimba_jax.rom.manifold.continuous_io import load_model\n"
        "from scimba_jax.rom.manifold import continuous_problems as cp\n"
        f"m, _, _ = load_model({str(folder)!r})\n"
        "mu = scimba.xp.asarray(cp.latin_hypercube(4, cp.POISSON_BOX, 1))[0]\n"
        "zs = np.random.default_rng(5).normal(size=(6, 2))\n"
        "out = np.stack([np.asarray(m.decode(scimba.xp.asarray(z), mu)) for z in zs])\n"
        "np.save(sys.argv[1], out)\n"
    )
    target = folder / "fresh.npy"
    subprocess.run(
        [sys.executable, "-c", "import sys\n" + code, str(target)],
        check=True,
        cwd=ROOT,
        timeout=600,
    )
    assert np.abs(np.load(target) - expected).max() <= 1e-12
