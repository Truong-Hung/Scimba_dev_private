"""A noisy (VAE-type) encoder for the ``encoder=`` slot of a manifold.

Cocola et al. (arXiv 2303.09630) train the autoencoder with a Gaussian latent
``z = m(u) + s(u) eps``, ``eps ~ N(0, I)``, and a ``beta``-weighted
Kullback-Leibler term. Every existing path (``encode``, the initial state, the
training states) reads the mean; :meth:`GaussianEncoder.sample` and
:meth:`GaussianEncoder.kl` are the pieces of the training loss, which is
handed to the projectors in phase L (nothing trains here).

Plan: ``notes/rom_hyperreduction_autoencoders_plan.md`` (2.9).
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

__all__ = ["GaussianEncoder"]


class GaussianEncoder(ScimbaPytree):
    """``u -> N(m(u), diag(exp(log_var)))``; called, it returns the mean.

    Args:
        mean: The network ``m`` (the deterministic encoder it replaces).
        log_var: ``"learned_constant"`` (one trainable log-variance per latent
            entry, the same for every ``u``) or a network ``u -> log s^2``.
        r: Size of the latent (required for ``"learned_constant"``).
        init_log_var: Initial value of the learned constant.

    Raises:
        ValueError: On ``"learned_constant"`` without ``r``.
    """

    log_var = trainable(True)

    def __init__(
        self,
        mean: Any,
        log_var: Any = "learned_constant",
        r: int | None = None,
        init_log_var: float = -6.0,
    ):
        self.mean = mean
        if isinstance(log_var, str):
            if log_var != "learned_constant":
                raise ValueError(
                    f"log_var={log_var!r}: 'learned_constant' or a network"
                )
            if r is None:
                raise ValueError("log_var='learned_constant' needs r=")
            log_var = scimba.xp.full((int(r),), float(init_log_var))
        self.log_var = log_var

    def __call__(self, u: Any) -> Any:
        """The mean ``m(u)`` (what ``encode`` reads).

        Args:
            u: The encoder's input.

        Returns:
            ``(r,)``.
        """
        return self.mean(u)

    def log_variance(self, u: Any) -> Any:
        """``log s(u)^2``.

        Args:
            u: The encoder's input.

        Returns:
            ``(r,)``.
        """
        if callable(self.log_var):
            return self.log_var(u)
        return self.log_var

    def sample(self, u: Any, key: Any) -> Any:
        """A reparametrised draw ``m(u) + exp(log_var / 2) eps``.

        Args:
            u: The encoder's input.
            key: A PRNG key (a per-problem batch leaf).

        Returns:
            ``(r,)``.
        """
        m = self.mean(u)
        eps = scimba.random.normal(key, m.shape, dtype=m.dtype)
        return m + scimba.xp.exp(0.5 * self.log_variance(u)) * eps

    def kl(self, u: Any) -> Any:
        """``KL(N(m, s^2) || N(0, I)) = 0.5 sum(m^2 + s^2 - 1 - log s^2)``.

        Args:
            u: The encoder's input.

        Returns:
            A scalar.
        """
        m, lv = self.mean(u), self.log_variance(u)
        return 0.5 * scimba.xp.sum(m * m + scimba.xp.exp(lv) - 1.0 - lv)
