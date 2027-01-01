"""Offline training of a continuous decoder and its encoder (a small optax loop).

Phase L (``rom/training.py``) fits decoders ``z -> (N,)`` through the
``Projector``; a coordinate decoder ``D(z, x)`` is trained on random DOFs
of random snapshots instead (the points are an input, so a batch is a set of
``(snapshot, point)`` pairs), hence this loop (decision recorded in
``notes/continuous_decoder_c1.md``).

Loss of a batch of ``B`` snapshots and ``P`` points each:

    mean (free_i D(z_j, x_i) - u_j(x_i))^2 / mean(u^2)
    + lambda_mu mean ||z_j - mu_tilde_j||^2      (latent anchored to mu)
    + lambda_z  mean ||z_j||^2                   (auto-decoder only)

``z_j`` is ``E(u_j)`` (PointNet on ``Q`` random DOFs of which a random
fraction in ``[keep_min, 1]`` is kept: the subsampling augmentation; POD
encoder on the whole field) or the free latent of snapshot ``j``
(auto-decoder). Stage 2 (decoder frozen) is the returned manifold: nothing
of the online model is trained further. Every random draw comes from one
seeded numpy generator (bitwise deterministic on CPU).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable

import jax
import numpy as np
import optax

import scimba

__all__ = ["TrainConfig", "reconstruction_errors", "train_continuous"]


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters of :func:`train_continuous`.

    Args:
        steps: Optimiser steps.
        batch: Snapshots per step.
        points: Decoder points per snapshot.
        encoder_points: PointNet input points per snapshot.
        keep_min: Smallest kept fraction of the PointNet points.
        lr: Initial learning rate (Adam, cosine decay to ``lr * lr_final``).
        lr_final: Final learning-rate factor.
        lambda_mu: Weight of ``||z - mu_tilde||^2``.
        lambda_z: Weight of ``||z||^2`` (auto-decoder).
        lr_latents: Learning-rate factor of the auto-decoder latents.
        eval_every: Validation period (steps).
        seed: Seed of the batches.
    """

    steps: int = 3000
    batch: int = 16
    points: int = 512
    encoder_points: int = 512
    keep_min: float = 0.3
    lr: float = 2e-3
    lr_final: float = 1e-2
    lambda_mu: float = 0.0
    lambda_z: float = 1e-4
    lr_latents: float = 10.0
    eval_every: int = 100
    seed: int = 0


def _kind(encoder: Any) -> str:
    return encoder.spec()["kind"]


def reconstruction_errors(
    manifold: Any, encoder: Any, values: Any, inner: Any = None, latents: Any = None
) -> np.ndarray:
    """Relative errors ``||decode(z_j) - u_j|| / ||u_j||`` (``X``-norm if given).

    Args:
        manifold: The continuous decoder manifold.
        encoder: The encoder (PointNet / POD), or None to use ``latents`` or
            the manifold's own ``encode`` (least squares).
        values: ``(Ns, N)`` homogeneous fields.
        inner: An ``InnerProduct`` (the mass), or None for the Euclidean norm.
        latents: ``(Ns, r)`` given latents, or None.

    Returns:
        ``(Ns,)``.
    """
    values = scimba.xp.asarray(values)
    if latents is None:
        if encoder is None:
            latents = scimba.jit(scimba.vmap(manifold.encode))(values)
        else:
            latents = scimba.jit(scimba.vmap(encoder))(values)
    decoded = scimba.jit(scimba.vmap(manifold.decode))(latents)
    gap = decoded - values
    if inner is None:
        num = np.linalg.norm(np.asarray(gap), axis=1)
        den = np.linalg.norm(np.asarray(values), axis=1)
    else:
        num = np.asarray(inner.norm(gap.T))
        den = np.asarray(inner.norm(values.T))
    return num / den


def train_continuous(
    manifold: Any,
    encoder: Any,
    train_values: Any,
    val_values: Any,
    train_anchor: Any,
    val_anchor: Any,
    config: TrainConfig,
    log: Callable | None = None,
) -> dict:
    """Train decoder and encoder jointly; keep the best-validation and last weights.

    Args:
        manifold: A ``ContinuousDecoderManifold``
            (its network is the initial decoder).
        encoder: A PointNet / POD encoder, or :class:`AutoDecoderLatents`.
        train_values: ``(Ns, N)`` homogeneous training fields.
        val_values: ``(Nv, N)`` validation fields (never the test set).
        train_anchor: ``(Ns, r)`` the rescaled ``mu_tilde`` (or zeros).
        val_anchor: ``(Nv, r)``.
        config: The :class:`TrainConfig`.
        log: Called as ``log(row: dict)`` at every evaluation.

    Returns:
        A dict with ``best`` and ``last`` ``(decoder_network, encoder)``,
        ``best_step``, ``history`` (list of rows) and ``time``.
    """
    kind = _kind(encoder)
    cfg = config
    rng = np.random.default_rng(cfg.seed)
    u_train = scimba.xp.asarray(train_values)
    u_val = np.asarray(val_values)
    anchor = scimba.xp.asarray(train_anchor)
    n_snap, n_dof = int(u_train.shape[0]), int(u_train.shape[1])
    coords = scimba.xp.asarray(manifold.coordinates)
    free = (
        scimba.xp.ones(n_dof)
        if manifold.free is None
        else scimba.xp.asarray(manifold.free)
    )
    phi = manifold.phi
    var = float(np.mean(np.asarray(u_train) ** 2))
    params = {"decoder": manifold.network, "encoder": encoder.networks()}

    schedule = optax.cosine_decay_schedule(cfg.lr, cfg.steps, alpha=cfg.lr_final)
    if kind == "autodecoder":
        lat_schedule = optax.cosine_decay_schedule(
            cfg.lr * cfg.lr_latents, cfg.steps, alpha=cfg.lr_final
        )
        tx = optax.multi_transform(
            {"net": optax.adam(schedule), "lat": optax.adam(lat_schedule)},
            _broadcast_labels(params),
        )
    else:
        tx = optax.adam(schedule)
    opt_state = tx.init(params)
    n_points = min(cfg.points, n_dof)
    n_enc = min(cfg.encoder_points, n_dof)

    def latent(p, idx, pool, mask):
        enc = encoder.with_networks(p["encoder"])
        if kind == "autodecoder":
            return enc.latents[idx]
        if kind == "pointnet":
            return jax.vmap(
                lambda j, q, m: enc.encode_points(coords[q], u_train[j, q], m)
            )(idx, pool, mask)
        return jax.vmap(enc)(u_train[idx])

    def loss_fn(p, idx, pts, pool, mask):
        z = latent(p, idx, pool, mask)
        feats = dataclasses_replace_network(phi, p["decoder"])
        pred = jax.vmap(lambda zj, q: free[q] * feats.evaluate(zj, coords[q]))(z, pts)
        target = jax.vmap(lambda j, q: u_train[j, q])(idx, pts)
        rec = scimba.xp.mean((pred - target) ** 2) / var
        total = rec
        if cfg.lambda_mu:
            total = total + cfg.lambda_mu * scimba.xp.mean(
                scimba.xp.sum((z - anchor[idx]) ** 2, axis=1)
            )
        if kind == "autodecoder" and cfg.lambda_z:
            total = total + cfg.lambda_z * scimba.xp.mean(scimba.xp.sum(z * z, axis=1))
        return total, rec

    @jax.jit
    def step(p, state, idx, pts, pool, mask):
        (total, rec), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            p, idx, pts, pool, mask
        )
        updates, state = tx.update(grads, state, p)
        return optax.apply_updates(p, updates), state, total, rec

    def validate(p):
        dec = manifold.with_network(p["decoder"])
        if kind == "autodecoder":
            dec.latent_mean = scimba.xp.mean(p["encoder"]["latents"], axis=0)
            dec.encoder = "least_squares"
            errs = reconstruction_errors(dec, None, u_val)
        else:
            errs = reconstruction_errors(
                dec, encoder.with_networks(p["encoder"]), u_val
            )
        return float(np.mean(errs))

    history, best, best_val, best_step = [], params, np.inf, -1
    start = time.perf_counter()
    batch = min(cfg.batch, n_snap)
    for it in range(cfg.steps):
        idx = rng.choice(n_snap, batch, replace=False)
        pts = np.stack([rng.choice(n_dof, n_points, replace=False) for _ in idx])
        pool = np.stack([rng.choice(n_dof, n_enc, replace=False) for _ in idx])
        keep = rng.uniform(cfg.keep_min, 1.0, size=(batch, 1))
        mask = rng.uniform(size=(batch, n_enc)) < keep
        mask[:, 0] = True
        params, opt_state, total, rec = step(
            params,
            opt_state,
            scimba.xp.asarray(idx),
            scimba.xp.asarray(pts),
            scimba.xp.asarray(pool),
            scimba.xp.asarray(mask),
        )
        if (it + 1) % cfg.eval_every == 0 or it == cfg.steps - 1:
            val = validate(params)
            row = {
                "step": it + 1,
                "train_loss": float(total),
                "train_reconstruction": float(rec),
                "val_rel_l2": val,
                "lr": float(schedule(it)),
                "wall_time": time.perf_counter() - start,
            }
            history.append(row)
            if log is not None:
                log(row)
            if val < best_val:
                best_val, best, best_step = val, params, it + 1

    def unpack(p):
        return p["decoder"], encoder.with_networks(p["encoder"])

    return {
        "best": unpack(best),
        "last": unpack(params),
        "best_step": best_step,
        "best_val": best_val,
        "history": history,
        "time": time.perf_counter() - start,
    }


def _broadcast_labels(params: Any) -> Any:
    """Labels of every leaf: ``"net"`` for the decoder, ``"lat"`` for the latents."""
    return {
        "decoder": jax.tree_util.tree_map(lambda _: "net", params["decoder"]),
        "encoder": {"latents": "lat"},
    }


def dataclasses_replace_network(phi: Any, network: Any) -> Any:
    """``phi`` over another network (a shallow copy).

    Args:
        phi: A :class:`~scimba_jax.rom.manifold.continuous.CoordinateFeatures`.
        network: The network.

    Returns:
        The copy.
    """
    import copy

    out = copy.copy(phi)
    out.network = network
    return out
