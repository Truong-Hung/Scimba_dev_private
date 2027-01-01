"""Save / reload of continuous-decoder models (``rom/manifold/continuous_io.py``).

S1 same decode and same online solve after reload (Galerkin, LSPG); S2 ``.pth``
= ``.npz``; S3 a wrong mesh or ``r`` raises; S4 reload in a fresh process.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

import scimba
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    dof_coordinates,
)
from scimba_jax.rom.manifold.continuous_encoders import PointNetEncoder
from scimba_jax.rom.manifold.continuous_io import (
    decoder_network,
    load_model,
    save_model,
)
from scimba_jax.rom.nonlinear import NonlinearROM
from tests.test_jax.helpers import rom_continuous_cases as cc

R = 2
SPEC = {"in_size": R + 2, "hidden": [16, 16], "activation": "tanh"}


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    problem = cc.p1(9)
    coords = dof_coordinates(problem.shared)
    free = problem.free(scimba.xp.zeros(2))
    net = decoder_network(SPEC, scimba.random.key(3))
    enc = PointNetEncoder(coords, R, (8, 16), (8,), key=scimba.random.key(4))
    m = ContinuousDecoderManifold(
        net, coords, space=problem.shared, r=R, encoder=enc, free=free, scale=0.5
    )
    run = tmp_path_factory.mktemp("run")
    save_model(run, m, SPEC, enc, metadata={"problem": "P1", "n_nodes": 9})
    return problem, m, enc, run, free


def _solve(problem, m, projection):
    train = cc.uniform("P1", 0, 6)
    rom = NonlinearROM.build(
        problem,
        None,
        train,
        manifold=m,
        projection=projection,
        hyper_reduction="none",
        n_iterates=0,
    )
    return np.stack(
        [np.asarray(rom.solve_pure(mu)[0]) for mu in cc.uniform("P1", 1, 2)]
    )


@pytest.mark.parametrize("projection", ["galerkin", "lspg"])
def test_s1_reload_same_decode_and_solve(saved, projection):
    problem, m, enc, run, free = saved
    m2, enc2, spec = load_model(run, problem.shared, free)
    assert spec["metadata"]["problem"] == "P1"
    for seed in range(3):
        z = scimba.xp.asarray(np.random.default_rng(seed).normal(size=R))
        assert np.max(np.abs(np.asarray(m.decode(z) - m2.decode(z)))) <= 1e-12
    assert (
        np.max(np.abs(_solve(problem, m, projection) - _solve(problem, m2, projection)))
        <= 1e-10
    )


def test_s2_pth_equals_npz(saved):
    pytest.importorskip("torch")
    problem, m, enc, run, free = saved
    a, ea, _ = load_model(run, problem.shared, free, fmt="npz")
    b, eb, _ = load_model(run, problem.shared, free, fmt="pth")
    z = scimba.xp.asarray([0.3, -0.2])
    assert np.array_equal(np.asarray(a.decode(z)), np.asarray(b.decode(z)))
    u = a.decode(z)
    assert np.array_equal(np.asarray(ea(u)), np.asarray(eb(u)))


def test_s3_wrong_mesh_or_r_raises(saved, tmp_path):
    problem, m, enc, run, free = saved
    with pytest.raises(ValueError, match="mesh"):
        load_model(run, cc.p1(11).shared)
    bad = tmp_path / "bad"
    (bad / "checkpoints" / "best").mkdir(parents=True)
    for f in (run / "checkpoints" / "best").iterdir():
        (bad / "checkpoints" / "best" / f.name).write_bytes(f.read_bytes())
    spec = json.loads((bad / "checkpoints/best/spec.json").read_text())
    spec["decoder"]["r"] = 3
    (bad / "checkpoints/best/spec.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        load_model(bad, problem.shared, free)


def test_s4_fresh_process(saved):
    problem, m, enc, run, free = saved
    z = [0.1, 0.4]
    ref = np.asarray(m.decode(scimba.xp.asarray(z)))
    code = (
        "import numpy as np, scimba\n"
        "from tests.test_jax.helpers import rom_continuous_cases as cc\n"
        "from scimba_jax.rom.manifold.continuous_io import load_model\n"
        "p = cc.p1(9)\n"
        f"m, e, s = load_model({str(run)!r}, p.shared, p.free(scimba.xp.zeros(2)))\n"
        f"u = m.decode(scimba.xp.asarray({z}))\n"
        f"np.save({str(run / 'fresh.npy')!r}, np.asarray(u))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=".")
    assert np.max(np.abs(np.load(run / "fresh.npy") - ref)) <= 1e-12
