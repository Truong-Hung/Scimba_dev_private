"""Offline training of a continuous decoder ``D(z, x)`` and its encoder (Adam, seeded).

Why not phase L's ``Projector`` (``training.py``): ``CoderSpace`` would work
(the decoder side is ``free * phi``), but its default optimiser is ENG on the
full residual rows, ``S x N`` of them (400 x 4225 = 1.7e6 rows on the
anisotropic benchmark) at every step, and a new ``Projector`` recompiles.
A continuous decoder is trained here on random minibatches of snapshots and
DOFs, the cost of a step independent of ``N`` on the decoder side.

Loss (one step): the relative squared reconstruction error on the batch,
``sum_{j, i} (free_i D(E(u_j), x_i) - u_ji)^2 / sum_{j, i} u_ji^2``, ``u_j``
the homogeneous snapshots (``u - lifting``), ``i`` a random subset of DOFs,
``E`` reads the whole snapshot (offline only: the encoder is dropped after).
Adam (the rule of ``ScimbaAdam``, no weight decay) with a cosine learning
rate; the batches are drawn on the host from one numpy seed, so the same seed
gives the same weights.

Not done: a derivative (Sobolev) term in ``x`` (needs target gradients of the
snapshots; see ``rom/notes/continuous_decoder_c1.md``).
"""

from __future__ import annotations

import copy
import dataclasses
import time
from typing import Any

import numpy as np

import scimba

__all__ = ["TrainingConfig", "TrainingHistory", "train_continuous_decoder"]


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    """Settings of :func:`train_continuous_decoder`.

    Args:
        steps: Number of Adam steps.
        learning_rate: Initial learning rate.
        final_ratio: Final / initial learning rate (cosine decay).
        batch_snapshots: Snapshots per step.
        batch_dofs: DOFs per step (all if ``>= N``).
        steps_per_block: Steps fused in one compiled ``scan``.
        seed: Seed of the batches.
        b1: Adam first moment rate.
        b2: Adam second moment rate.
        eps: Adam epsilon.
    """

    steps: int = 5000
    learning_rate: float = 3e-3
    final_ratio: float = 1e-2
    batch_snapshots: int = 32
    batch_dofs: int = 512
    steps_per_block: int = 250
    seed: int = 0
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8


@dataclasses.dataclass
class TrainingHistory:
    """What the training measured.

    Args:
        steps: Step index of each record.
        batch_loss: Mean batch loss over the block ending there.
        full_error: Mean relative Euclidean reconstruction error on all
            snapshots there.
        seconds: Wall time of the training (compilation included).
        compile_seconds: Wall time of the first block (mostly compilation).
        validation_error: Mean relative reconstruction error on the validation
            snapshots at each record (empty without validation).
        best_step: The record with the lowest validation error, or None.
        best: The manifold at ``best_step`` (chosen on the validation set
            only), or None without validation.
    """

    steps: list
    batch_loss: list
    full_error: list
    seconds: float = 0.0
    compile_seconds: float = 0.0
    validation_error: list = dataclasses.field(default_factory=list)
    best_step: int | None = None
    best: Any = None


def reconstruction_errors(manifold: Any, snapshots: Any, chunk: int = 64) -> Any:
    """Relative Euclidean errors ``|free D(E(u)) - u| / |u|`` per snapshot.

    Args:
        manifold: The manifold (with an encoder).
        snapshots: ``(S, N)`` homogeneous snapshots.
        chunk: Snapshots per vmapped chunk.

    Returns:
        ``(S,)`` numpy array.
    """
    fn = scimba.jit(
        scimba.vmap(lambda m, u: m.decode(m.encode(u)) - u, in_axes=(None, 0))
    )
    out = []
    u_all = np.asarray(snapshots)
    for s in range(0, u_all.shape[0], chunk):
        u = u_all[s : s + chunk]
        gap = np.asarray(fn(manifold, scimba.xp.asarray(u)))
        out.append(np.linalg.norm(gap, axis=1) / np.linalg.norm(u, axis=1))
    return np.concatenate(out)


def _loss(params: Any, manifold: Any, u: Any, rows: Any, free: Any) -> Any:
    network, encoder = params
    phi = copy.copy(manifold.phi)
    phi.network = network
    z = scimba.vmap(encoder)(u)  # (b, r)
    values = scimba.vmap(lambda zj: phi.at(zj, rows))(z)  # (b, q)
    target = u[:, rows]
    gap = free[rows] * values - target
    return scimba.xp.sum(gap * gap) / scimba.xp.sum(target * target)


def train_continuous_decoder(
    manifold: Any,
    snapshots: Any,
    config: TrainingConfig | None = None,
    validation: Any = None,
) -> tuple:
    """Train the decoder and encoder of a continuous-decoder manifold (eager).

    Args:
        manifold: A ``ContinuousDecoderManifold`` with an encoder ``u -> z``.
        snapshots: ``(S, N)`` homogeneous snapshots (``u - lifting``).
        config: The settings; defaults if None.
        validation: ``(V, N)`` homogeneous validation snapshots (never trained
            on), or None. With them, ``history.best`` is the manifold of the
            record with the lowest mean validation reconstruction error.

    Returns:
        ``(trained manifold, TrainingHistory)``; the input is not modified.

    Raises:
        ValueError: Without an encoder.
    """
    if manifold.encoder is None:
        raise ValueError("train_continuous_decoder needs an encoder on the manifold")
    cfg = TrainingConfig() if config is None else config
    u_all = np.asarray(snapshots, dtype=float)
    n_snap, n = u_all.shape
    free = (
        scimba.xp.ones(n) if manifold.free is None else scimba.xp.asarray(manifold.free)
    )
    rng = np.random.default_rng(cfg.seed)
    bs, bd = min(cfg.batch_snapshots, n_snap), min(cfg.batch_dofs, n)
    params = (manifold.phi.network, manifold.encoder)
    leaves, treedef = scimba.tree_util.tree_flatten(params)
    state = (
        [scimba.xp.zeros_like(x) for x in leaves],
        [scimba.xp.zeros_like(x) for x in leaves],
    )
    grad = scimba.value_and_grad(_loss)
    u_dev = scimba.xp.asarray(u_all)
    total = max(int(cfg.steps), 1)

    def step(carry, batch):
        leaves, m1, m2, count = carry
        snap, rows = batch
        params = scimba.tree_util.tree_unflatten(treedef, leaves)
        value, g = grad(params, manifold, u_dev[snap], rows, free)
        g = scimba.tree_util.tree_leaves(g)
        count = count + 1
        progress = scimba.xp.minimum(count / total, 1.0)
        cosine = 0.5 * (1.0 + scimba.xp.cos(np.pi * progress))
        rate = cfg.learning_rate * (cfg.final_ratio + (1 - cfg.final_ratio) * cosine)
        new_leaves, new_m1, new_m2 = [], [], []
        for x, gi, a, b in zip(leaves, g, m1, m2):
            a = cfg.b1 * a + (1 - cfg.b1) * gi
            b = cfg.b2 * b + (1 - cfg.b2) * gi * gi
            a_hat = a / (1 - cfg.b1**count)
            b_hat = b / (1 - cfg.b2**count)
            new_leaves.append(x - rate * a_hat / (scimba.xp.sqrt(b_hat) + cfg.eps))
            new_m1.append(a)
            new_m2.append(b)
        return (new_leaves, new_m1, new_m2, count), value

    @scimba.jit
    def block(carry, snaps, rows):
        return scimba.lax.scan(step, carry, (snaps, rows))

    carry = (leaves, state[0], state[1], scimba.xp.asarray(0.0))
    history = TrainingHistory([], [], [])
    start = time.perf_counter()
    done = 0
    while done < total:
        k = min(cfg.steps_per_block, total - done)
        snaps = np.stack([rng.choice(n_snap, bs, replace=False) for _ in range(k)])
        rows = np.stack([np.sort(rng.choice(n, bd, replace=False)) for _ in range(k)])
        t0 = time.perf_counter()
        carry, values = block(carry, scimba.xp.asarray(snaps), scimba.xp.asarray(rows))
        values = np.asarray(values)
        if done == 0:
            history.compile_seconds = time.perf_counter() - t0
        done += k
        trained = _with_params(manifold, treedef, carry[0])
        history.steps.append(done)
        history.batch_loss.append(float(values.mean()))
        history.full_error.append(float(reconstruction_errors(trained, u_all).mean()))
        if validation is not None:
            err = float(reconstruction_errors(trained, validation).mean())
            history.validation_error.append(err)
            if history.best_step is None or err < min(history.validation_error[:-1]):
                history.best_step, history.best = done, trained
    history.seconds = time.perf_counter() - start
    return _with_params(manifold, treedef, carry[0]), history


def _with_params(manifold: Any, treedef: Any, leaves: Any) -> Any:
    network, encoder = scimba.tree_util.tree_unflatten(treedef, leaves)
    out = copy.copy(manifold)
    out.phi = copy.copy(manifold.phi)
    out.phi.network = network
    out.encoder = encoder
    return out
