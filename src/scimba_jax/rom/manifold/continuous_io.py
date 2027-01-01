"""Save and reload continuous-decoder models without pickling objects.

``checkpoints/<tag>/`` of a run holds, per model part (``decoder``,
``encoder``):

- ``<part>.npz``: the weight arrays under stable string keys (the JAX key
  path of each leaf, e.g. ``.layers[0].weight``), float64 kept;
- ``<part>.pth``: the same flat ``{key: torch.Tensor}`` dict by
  ``torch.save`` when torch is importable (skipped and reported otherwise),
  read back with ``torch.load(weights_only=True)``;
- ``spec.json``: the constructor arguments, latent dimension, decoder scale,
  the shape and sha256 of the DOF coordinates, and the caller's metadata
  (problem, mesh, training configuration, commit, seed).

:func:`load_model` rebuilds the networks from ``spec.json``, fills them with
the stored arrays in tree order (the key paths must match), checks the
coordinates of the given FE space against the stored hash and raises on any
mismatch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    coordinates_hash,
    dof_coordinates,
)
from scimba_jax.rom.manifold.continuous_encoders import (
    AutoDecoderLatents,
    PODCoefficientEncoder,
    PointNetEncoder,
)

__all__ = ["decoder_network", "load_model", "save_model"]


def decoder_network(spec: dict, key: Any = None) -> Any:
    """The decoder MLP of a spec (``in_size``, ``hidden``, ``activation``).

    Args:
        spec: The decoder spec.
        key: PRNG key (the values are overwritten on load).

    Returns:
        An MLP ``(r + d,) -> (1,)``.
    """
    return MLP(
        int(spec["in_size"]),
        1,
        list(spec["hidden"]),
        activation=spec["activation"],
        key=scimba.random.key(0) if key is None else key,
    )


def _flat(tree: Any) -> dict:
    leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
    return {jax.tree_util.keystr(p): np.asarray(v) for p, v in leaves}


def _fill(tree: Any, arrays: dict, what: str) -> Any:
    paths, treedef = jax.tree_util.tree_flatten_with_path(tree)
    keys = [jax.tree_util.keystr(p) for p, _ in paths]
    if sorted(keys) != sorted(arrays):
        raise ValueError(f"{what}: stored keys {sorted(arrays)} != model keys {keys}")
    values = []
    for (p, leaf), k in zip(paths, keys):
        a = np.asarray(arrays[k])
        if a.shape != tuple(leaf.shape):
            raise ValueError(f"{what}: {k} has shape {a.shape}, expected {leaf.shape}")
        values.append(scimba.xp.asarray(a, dtype=leaf.dtype))
    return jax.tree_util.tree_unflatten(treedef, values)


def _write(folder: Path, name: str, arrays: dict, formats: tuple) -> dict:
    out = {}
    if "npz" in formats:
        np.savez(folder / f"{name}.npz", **arrays)
        out["npz"] = f"{name}.npz"
    if "pth" in formats:
        try:
            import torch
        except ImportError:
            out["pth"] = "skipped: torch not importable"
        else:
            torch.save(
                {k: torch.from_numpy(np.array(v)) for k, v in arrays.items()},
                folder / f"{name}.pth",
            )
            out["pth"] = f"{name}.pth"
    return out


def _read(folder: Path, name: str, fmt: str) -> dict:
    if fmt == "npz":
        with np.load(folder / f"{name}.npz") as data:
            return {k: data[k] for k in data.files}
    if fmt == "pth":
        import torch

        data = torch.load(folder / f"{name}.pth", weights_only=True)
        return {k: v.numpy() for k, v in data.items()}
    raise ValueError(f"fmt={fmt!r}: 'npz' or 'pth'")


def save_model(
    run_dir: Any,
    manifold: ContinuousDecoderManifold,
    decoder_spec: dict,
    encoder: Any = None,
    formats: tuple = ("npz", "pth"),
    tag: str = "best",
    metadata: dict | None = None,
) -> dict:
    """Write ``checkpoints/<tag>/`` of a run.

    Args:
        run_dir: The run folder.
        manifold: The trained manifold (its network and scale are saved).
        decoder_spec: ``{"in_size", "hidden", "activation"}`` of the network.
        encoder: A PointNet / POD encoder, :class:`AutoDecoderLatents`, or None.
        formats: Subset of ``("npz", "pth")``.
        tag: ``"best"`` or ``"last"``.
        metadata: Extra JSON-able fields (problem, mesh, config, commit, seed).

    Returns:
        The written spec.
    """
    folder = Path(run_dir) / "checkpoints" / tag
    folder.mkdir(parents=True, exist_ok=True)
    coords = manifold.coordinates
    spec = {
        "format_version": 1,
        "decoder": {
            **decoder_spec,
            "r": int(manifold.n_reduced),
            "scale": float(manifold.phi.scale),
            "ls_iters": int(manifold.ls_iters),
            "latent_mean": None
            if manifold.latent_mean is None
            else np.asarray(manifold.latent_mean).tolist(),
            "encoder_mode": manifold.encoder
            if isinstance(manifold.encoder, str)
            else None,
        },
        "coordinates": {
            "shape": list(coords.shape),
            "sha256": coordinates_hash(coords),
        },
        "metadata": metadata or {},
        "files": {},
    }
    spec["files"]["decoder"] = _write(
        folder, "decoder", _flat(manifold.network), formats
    )
    if encoder is not None:
        enc_spec = encoder.spec()
        if isinstance(encoder, PODCoefficientEncoder):
            np.save(folder / "pod_projection.npy", np.asarray(encoder.projection))
        spec["encoder"] = enc_spec
        spec["files"]["encoder"] = _write(
            folder, "encoder", _flat(encoder.networks()), formats
        )
    (folder / "spec.json").write_text(json.dumps(spec, indent=2))
    return spec


def load_model(
    run_dir: Any, space: Any, free: Any = None, fmt: str = "npz", best: bool = True
) -> tuple:
    """Rebuild ``(manifold, encoder, spec)`` of a run without its data.

    Args:
        run_dir: The run folder.
        space: The FE variables of the problem (checked against the stored
            coordinate hash).
        free: ``(N,)`` free-DOF mask (``problem.free(mu)``), or None.
        fmt: ``"npz"`` or ``"pth"``.
        best: The best-validation checkpoint, else the last one.

    Returns:
        ``(manifold, encoder or None, spec)``.

    Raises:
        ValueError: On a different mesh (shape or hash), a wrong ``r`` or
            mismatched weights.
    """
    folder = Path(run_dir) / "checkpoints" / ("best" if best else "last")
    spec = json.loads((folder / "spec.json").read_text())
    coords = dof_coordinates(space)
    stored = spec["coordinates"]
    if list(coords.shape) != stored["shape"]:
        raise ValueError(
            f"mesh mismatch: {list(coords.shape)} DOF coordinates, "
            f"stored {stored['shape']}"
        )
    if coordinates_hash(coords) != stored["sha256"]:
        raise ValueError("mesh mismatch: the DOF coordinates differ (sha256)")
    dec = spec["decoder"]
    r, d = int(dec["r"]), int(coords.shape[1])
    if int(dec["in_size"]) != r + d:
        raise ValueError(f"spec in_size {dec['in_size']} != r + d = {r + d}")
    network = _fill(decoder_network(dec), _read(folder, "decoder", fmt), "decoder")
    encoder = None
    if "encoder" in spec:
        e = spec["encoder"]
        if int(e["r"]) != r:
            raise ValueError(f"encoder r={e['r']} != decoder r={r}")
        if e["kind"] == "pointnet":
            encoder = PointNetEncoder(
                coords,
                r,
                tuple(e["widths"]),
                tuple(e["head"]),
                e["pooling"],
                e["activation"],
                e["value_scale"],
            )
        elif e["kind"] == "pod":
            encoder = PODCoefficientEncoder(
                np.load(folder / "pod_projection.npy"),
                r,
                tuple(e["hidden"]),
                e["activation"],
                e["coefficient_scale"],
            )
        else:
            encoder = AutoDecoderLatents(int(e["n"]), r)
        encoder = encoder.with_networks(
            _fill(encoder.networks(), _read(folder, "encoder", fmt), "encoder")
        )
    mode = dec.get("encoder_mode")
    manifold = ContinuousDecoderManifold(
        network,
        coords,
        space=space,
        r=r,
        encoder=mode
        if mode
        else (
            encoder if not isinstance(encoder, AutoDecoderLatents) else "least_squares"
        ),
        free=free,
        scale=dec["scale"],
        latent_mean=dec.get("latent_mean"),
        ls_iters=int(dec.get("ls_iters", 20)),
    )
    return manifold, encoder, spec
