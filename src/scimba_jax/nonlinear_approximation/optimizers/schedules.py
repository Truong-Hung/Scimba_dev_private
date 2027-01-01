r"""Learning-rate schedules for the native optimizers.

``lr_k = learning_rate * schedule(k)``, with ``k`` the optimizer's step count
(one per mini-batch, not per epoch). Schedules are frozen dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass

import scimba

NDARRAY_TYPE = scimba.xp.ndarray


@dataclass(frozen=True)
class ConstantSchedule:
    """No schedule: the multiplier is 1 at every step. The default."""

    def __call__(self, count: NDARRAY_TYPE) -> float:
        """The multiplier at step ``count``."""
        del count
        return 1.0


@dataclass(frozen=True)
class CosineDecay:
    """Cosine decay from 1 to ``final_ratio`` over ``n_steps``, then held.

    ``0.5 (1 + cos(pi p))`` rescaled to end at ``final_ratio``, with
    ``p = clip((k - 1) / (n_steps - 1), 0, 1)``: 1 at the first step
    (``k = 1``), ``final_ratio`` at step ``n_steps``.

    Args:
        n_steps: how many steps the decay spans,
        final_ratio: the multiplier reached at ``n_steps`` (``0.1`` divides the
            rate by ten).
    """

    n_steps: int
    final_ratio: float = 0.1

    def __call__(self, count: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The multiplier at step ``count``."""
        progress = scimba.xp.clip((count - 1) / max(self.n_steps - 1, 1), 0.0, 1.0)
        cosine = 0.5 * (1.0 + scimba.xp.cos(scimba.xp.pi * progress))
        return self.final_ratio + (1.0 - self.final_ratio) * cosine


@dataclass(frozen=True)
class ExponentialDecay:
    """Geometric decay from 1 to ``final_ratio`` over ``n_steps``, then held.

    ``final_ratio ** p``, with ``p = clip((k - 1) / (n_steps - 1), 0, 1)``:
    1 at the first step (``k = 1``), ``final_ratio`` at step ``n_steps``.

    Args:
        n_steps: how many steps the decay spans,
        final_ratio: the multiplier reached at ``n_steps``, positive.

    Raises:
        ValueError: ``final_ratio`` is not positive.
    """

    n_steps: int
    final_ratio: float = 0.1

    def __post_init__(self) -> None:
        """Check that ``final_ratio`` is positive (its logarithm is taken)."""
        if not self.final_ratio > 0.0:
            raise ValueError(
                f"ExponentialDecay needs final_ratio > 0, got {self.final_ratio}: "
                "a geometric decay never reaches 0 (use CosineDecay)"
            )

    def __call__(self, count: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The multiplier at step ``count``."""
        progress = scimba.xp.clip((count - 1) / max(self.n_steps - 1, 1), 0.0, 1.0)
        return scimba.xp.exp(progress * scimba.xp.log(self.final_ratio))


__all__ = ["ConstantSchedule", "CosineDecay", "ExponentialDecay"]
