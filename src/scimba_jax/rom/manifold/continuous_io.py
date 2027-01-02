"""Save and reload a continuous-decoder manifold without retraining.

Layout of a run folder::

    run_dir/checkpoints/last/   decoder.npz  encoder.npz  spec.json  [*.pth]
    run_dir/checkpoints/best/   (same files; chosen on the validation set only)

``decoder.npz`` holds the decoder weights under stable string keys
(``layers.0.weight``, ``layers.0.bias``, ...) plus the static arrays of the
model (``free``, the DOF mask; ``fourier``, the Fourier matrix; ``mean_code``,
the start of ``initial="mean"``; ``latents``, the codes ``z_j`` of an
auto-decoder). ``encoder.npz`` holds the encoder weights the same way.
``spec.json`` holds what rebuilds the networks (layer widths, activations,
Fourier settings, ``r``), the shape and SHA-256 of the DOF coordinates, the
problem and its mesh parameters, the training configuration, the git commit
and the seed. ``decoder.pth`` / ``encoder.pth`` are flat ``{name: tensor}``
dicts of the same arrays (float64), written only if torch is importable and
read with ``torch.load(..., weights_only=True)``. No model object is pickled.

Only scimba ``MLP`` networks with the identity embedding and parameter-free
activations are supported (what the C1 runs use); anything else raises at
save time rather than writing a file that cannot be rebuilt.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    dof_coordinates,
)

__all__ = ["array_hash", "build_problem", "load_model", "load_spec", "save_model"]

FORMAT_VERSION = 1
#: Keys of ``decoder.npz`` that are not network weights.
STATIC_KEYS = ("free", "fourier", "mean_code", "latents")


def array_hash(a: Any) -> str:
    """SHA-256 of a float64 C-contiguous copy of ``a`` (shape not included).

    Args:
        a: An array.

    Returns:
        The hex digest.
    """
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _activation_name(act: Any) -> str:
    name = getattr(act, "name", None)
    if type(act).__name__ != "Elementwise" or not isinstance(name, str):
        raise NotImplementedError(
            f"cannot save activation {type(act).__name__}: only parameter-free "
            "elementwise activations are supported"
        )
    return name


def _mlp_spec(net: Any) -> dict:
    """What rebuilds an MLP, checked against its leaves."""
    if not isinstance(net, MLP):
        raise NotImplementedError(f"cannot save a {type(net).__name__}: MLP only")
    if type(net.embedding).__name__ != "IdentityEmbedding":
        raise NotImplementedError("cannot save an MLP with a non-identity embedding")
    sizes = [int(net.layers[0].weight.shape[1])]
    sizes += [int(layer.weight.shape[0]) for layer in net.layers]
    return {
        "class": "MLP",
        "in_size": sizes[0],
        "out_size": sizes[-1],
        "hidden_sizes": sizes[1:-1],
        "activation": _activation_name(net.activation),
        "activation_output": _activation_name(net.activation_output),
        "final_bias": net.layers[-1].bias is not None,
    }


def _mlp_arrays(net: Any) -> dict:
    out = {}
    for i, layer in enumerate(net.layers):
        out[f"layers.{i}.weight"] = np.asarray(layer.weight, dtype=float)
        if layer.bias is not None:
            out[f"layers.{i}.bias"] = np.asarray(layer.bias, dtype=float)
    if len(out) != len(scimba.tree_util.tree_leaves(net)):
        raise NotImplementedError("the MLP has trainable leaves outside its layers")
    return out


def _build_mlp(spec: dict, arrays: dict, what: str) -> Any:
    net = MLP(
        spec["in_size"],
        spec["out_size"],
        list(spec["hidden_sizes"]),
        activation=spec["activation"],
        activation_output=spec["activation_output"],
        final_bias=spec["final_bias"],
    )
    expected = {k: v.shape for k, v in _mlp_arrays(net).items()}
    got = {k: tuple(v.shape) for k, v in arrays.items() if k not in STATIC_KEYS}
    if expected != got:
        raise ValueError(
            f"{what} weights do not match spec.json: expected {expected}, got {got}"
        )
    for i, layer in enumerate(net.layers):
        layer.weight = scimba.xp.asarray(arrays[f"layers.{i}.weight"])
        if layer.bias is not None:
            layer.bias = scimba.xp.asarray(arrays[f"layers.{i}.bias"])
    return net


def _write_arrays(folder: Path, stem: str, arrays: dict, formats: tuple) -> dict:
    written = {}
    if "npz" in formats:
        np.savez(folder / f"{stem}.npz", **arrays)
        written["npz"] = f"{stem}.npz"
    if "pth" in formats:
        try:
            import torch
        except ImportError:
            written["pth"] = "skipped: torch is not importable"
            print(f"save_model: {stem}.pth skipped (torch is not importable)")
        else:
            torch.save(
                {
                    k: torch.from_numpy(np.array(v, dtype=np.float64))
                    for k, v in arrays.items()
                },
                folder / f"{stem}.pth",
            )
            written["pth"] = f"{stem}.pth"
    return written


def _read_arrays(folder: Path, stem: str, fmt: str) -> dict:
    path = folder / f"{stem}.{fmt}"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if fmt == "npz":
        with np.load(path, allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}
    if fmt == "pth":
        import torch

        data = torch.load(path, weights_only=True)
        return {k: v.numpy().astype(np.float64) for k, v in data.items()}
    raise ValueError(f"fmt={fmt!r}: give 'npz' or 'pth'")


def save_model(
    run_dir: Any,
    manifold: Any,
    formats: tuple = ("npz", "pth"),
    *,
    which: str = "last",
    mean_code: Any = None,
    latents: Any = None,
    metadata: dict | None = None,
) -> Path:
    """Write one checkpoint of a continuous-decoder manifold.

    Args:
        run_dir: The run folder; the files go to ``run_dir/checkpoints/<which>``.
        manifold: A ``ContinuousDecoderManifold`` (MLP decoder, MLP encoder or
            none).
        formats: Subset of ``("npz", "pth")``; ``pth`` is skipped (and the
            skip recorded in spec.json and printed) if torch is missing.
        which: ``"last"`` or ``"best"`` (best on the validation set).
        mean_code: ``(r,)``, the start of ``initial="mean"``, or None.
        latents: ``(S, r)`` codes of an auto-decoder, or None.
        metadata: JSON-serialisable extras: ``problem`` (``{"name", "args"}``,
            see :func:`build_problem`), ``training``, ``seed``, ``step``,
            ``validation_error``, ...

    Returns:
        The checkpoint folder.

    Raises:
        ValueError: On an unknown ``which`` or format.
        NotImplementedError: On a network that cannot be rebuilt from a spec.
    """
    if which not in ("last", "best"):
        raise ValueError(f"which={which!r}: give 'last' or 'best'")
    formats = tuple(formats)
    if not set(formats) <= {"npz", "pth"} or "npz" not in formats:
        raise ValueError(f"formats={formats}: npz is required, pth optional")
    folder = Path(run_dir) / "checkpoints" / which
    folder.mkdir(parents=True, exist_ok=True)
    phi = manifold.phi
    coords = np.asarray(phi.coordinates, dtype=float)
    decoder = _mlp_arrays(phi.network)
    if manifold.free is not None:
        decoder["free"] = np.asarray(manifold.free, dtype=float)
    if phi.fourier is not None:
        decoder["fourier"] = np.asarray(phi.fourier, dtype=float)
    if mean_code is not None:
        decoder["mean_code"] = np.asarray(mean_code, dtype=float)
    if latents is not None:
        decoder["latents"] = np.asarray(latents, dtype=float)
    meta = dict(metadata or {})
    spec = {
        "format_version": FORMAT_VERSION,
        "checkpoint": which,
        "r": int(phi.n_in),
        "decoder": _mlp_spec(phi.network),
        "encoder": None if manifold.encoder is None else _mlp_spec(manifold.encoder),
        "fourier": None
        if phi.fourier is None
        else {"shape": list(phi.fourier.shape), **meta.pop("fourier", {})},
        "coordinates": {"shape": list(coords.shape), "sha256": array_hash(coords)},
        "static_arrays": sorted(k for k in decoder if k in STATIC_KEYS),
        "git_commit": _git_commit(),
        **meta,
    }
    spec["files"] = {"decoder": _write_arrays(folder, "decoder", decoder, formats)}
    if manifold.encoder is not None:
        encoder = _mlp_arrays(manifold.encoder)
        spec["files"]["encoder"] = _write_arrays(folder, "encoder", encoder, formats)
    (folder / "spec.json").write_text(json.dumps(spec, indent=1, default=float))
    return folder


def _folder(run_dir: Any, best: bool) -> Path:
    which = "best" if best else "last"
    folder = Path(run_dir) / "checkpoints" / which
    if not (folder / "spec.json").exists():
        raise FileNotFoundError(f"no '{which}' checkpoint in {Path(run_dir)}")
    return folder


def load_spec(run_dir: Any, best: bool = True) -> dict:
    """The spec.json of a checkpoint.

    Args:
        run_dir: The run folder.
        best: The best-validation checkpoint if True, the last one otherwise.

    Returns:
        The spec as a dict.
    """
    return json.loads((_folder(run_dir, best) / "spec.json").read_text())


def build_problem(spec: dict) -> Any:
    """The ``ParametricProblem`` named in a spec (mesh from its arguments).

    Args:
        spec: A checkpoint spec with ``problem = {"name", "args"}``.

    Returns:
        The problem.

    Raises:
        ValueError: Without a known problem in the spec.
    """
    from scimba_jax.rom.manifold import continuous_problems as cp

    builders = {
        "poisson": cp.poisson_problem,
        "anisotropic": cp.anisotropic_problem,
        "annulus": cp.annulus_problem,
    }
    info = spec.get("problem")
    if not info or info.get("name") not in builders:
        raise ValueError(f"spec problem {info!r}: give one of {sorted(builders)}")
    return builders[info["name"]](*info.get("args", []))


def load_model(
    run_dir: Any,
    fmt: str = "npz",
    best: bool = True,
    *,
    space: Any = None,
    inner_product: Any = None,
    r: int | None = None,
) -> tuple:
    """Rebuild a saved continuous-decoder manifold (no training, no data).

    Args:
        run_dir: The run folder.
        fmt: ``"npz"`` or ``"pth"``.
        best: The best-validation checkpoint if True, the last one otherwise.
        space: The FE space; rebuilt from the spec's problem if None.
        inner_product: Passed to the manifold (the L2 mass if None).
        r: The expected latent dimension, checked if given.

    Returns:
        ``(manifold, spec, extras)``: ``extras`` holds ``mean_code`` and
        ``latents`` when they were saved.

    Raises:
        ValueError: If the DOF coordinates of ``space`` (shape or hash), the
            latent dimension or the weight shapes do not match the spec.
    """
    folder = _folder(run_dir, best)
    spec = json.loads((folder / "spec.json").read_text())
    if space is None:
        space = build_problem(spec).shared
    coords = dof_coordinates(space)
    want = spec["coordinates"]
    if list(coords.shape) != list(want["shape"]):
        raise ValueError(
            f"mesh mismatch: the space has DOF coordinates {list(coords.shape)}, "
            f"the checkpoint was trained on {want['shape']}"
        )
    if array_hash(coords) != want["sha256"]:
        raise ValueError(
            "mesh mismatch: the DOF coordinates of the space differ from the "
            "checkpoint's (same shape, different hash)"
        )
    n_latent = int(spec["r"])
    if r is not None and int(r) != n_latent:
        raise ValueError(f"latent dimension mismatch: asked r={r}, saved r={n_latent}")
    dec = _read_arrays(folder, "decoder", fmt)
    fourier = dec.get("fourier")
    embed = coords.shape[1] + (0 if fourier is None else 2 * fourier.shape[1])
    if spec["decoder"]["in_size"] != n_latent + embed:
        raise ValueError(
            f"latent dimension mismatch: decoder input {spec['decoder']['in_size']} "
            f"!= r + embedding = {n_latent} + {embed}"
        )
    network = _build_mlp(spec["decoder"], dec, "decoder")
    encoder = None
    if spec["encoder"] is not None:
        enc = _read_arrays(folder, "encoder", fmt)
        encoder = _build_mlp(spec["encoder"], enc, "encoder")
        if spec["encoder"]["out_size"] != n_latent:
            raise ValueError(
                f"latent dimension mismatch: encoder output "
                f"{spec['encoder']['out_size']} != r = {n_latent}"
            )
    manifold = ContinuousDecoderManifold(
        network,
        space,
        n_latent,
        encoder=encoder,
        free=None if "free" not in dec else scimba.xp.asarray(dec["free"]),
        inner_product=inner_product,
        coordinates=coords,
        fourier=fourier,
    )
    extras = {
        k: scimba.xp.asarray(dec[k]) for k in ("mean_code", "latents") if k in dec
    }
    return manifold, spec, extras
