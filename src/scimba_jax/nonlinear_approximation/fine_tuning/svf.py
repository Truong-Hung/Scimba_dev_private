# ruff: noqa: N803
"""Singular value fine-tuning adapter."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.utils.scimba_pytree import trainable


class SVF(Adapter):
    """Shift of the singular values: ``Delta W = U diag(ds) V^T``.

    ``U`` and ``V`` are the singular vectors of the pre-trained weight, kept
    frozen (the ``k`` leading ones); ``ds`` starts at zero, so the layer keeps
    ``W0`` untouched and the identity at initialisation is exact. The
    directions ``u_i v_i^T`` are orthonormal: the Gram matrix of the adapter is
    the identity, with no gauge.

    Args:
        U: Left singular vectors, shape ``(out, k)`` (frozen).
        Vt: Transposed right singular vectors, shape ``(k, in)`` (frozen).
        ds: Singular value shifts, shape ``(k,)``.
    """

    ds = trainable(True)
    U = trainable(False)
    Vt = trainable(False)

    def __init__(self, U: scimba.Array, Vt: scimba.Array, ds: scimba.Array):
        self.U = U
        self.Vt = Vt
        self.ds = ds

    @classmethod
    def init(
        cls,
        weight: scimba.Array,
        *,
        key: scimba.Array | None = None,
        r: int | None = None,
        **cfg: Any,
    ) -> tuple[SVF, scimba.Array]:
        """Build the adapter from the SVD of the weight; the weight is unchanged.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Unused (deterministic).
            r: Number of leading singular values adapted (all by default).
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown SVF options: {sorted(cfg)}")
        out_f, in_f = weight.shape
        k = min(out_f, in_f) if r is None else max(1, min(int(r), out_f, in_f))
        U, _, Vt = scimba.xp.linalg.svd(weight, full_matrices=False)
        ds = scimba.xp.zeros((k,), dtype=weight.dtype)
        return cls(U[:, :k], Vt[:k, :], ds), weight

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Return ``((x V) * ds) U^T`` without forming the dense correction."""
        return ((x @ self.Vt.T) * self.ds) @ self.U.T

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense ``U diag(ds) V^T``."""
        return (self.U * self.ds[None, :]) @ self.Vt

    def n_params(self) -> int:
        """Number of trainable scalars, ``k`` (``min(out, in)`` by default)."""
        return int(scimba.xp.size(self.ds))
