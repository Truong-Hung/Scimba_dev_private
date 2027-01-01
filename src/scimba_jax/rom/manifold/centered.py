"""The centred manifold ``u = lifting(mu) + u_ref + decode(z)`` (a centred POD).

A POD of snapshots that are not centred spends its first mode on the mean and
its reduced solves start (``z = 0``) at ``u = 0``, far from the solution set.
Centring writes the mean ``u_ref`` of the training snapshots (or any given
vector) as a constant offset of the decoder.

The Dirichlet lifting is NOT the place for ``u_ref``: it is read from the
scheme (``problem.lifting``, the jets at the zero DOFs of every sampled
entity), so an offset added there is seen by the full residual and not by the
hyper-reduced ones (measured: ECSW and DEIM models of a centred problem miss
it, error 0.88 against 4.6e-4 with the full decode). The offset is instead the
LAST COLUMN of the modes ``B`` with a constant feature ``phi'(z) = [phi(z);
1]``: ``B' = [B | u_ref]`` is sampled, closed and fitted by every
hyper-reduction as any other mode, and nothing else changes.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.rom.manifold.base import FeatureManifold, FeatureMap

__all__ = ["AffineFeatures", "CenteredManifold", "center_snapshots"]


def center_snapshots(snapshots: Any, center: Any = "mean") -> tuple:
    """The snapshots minus ``u_ref``, and ``u_ref``.

    Args:
        snapshots: The homogeneous snapshots (``Snapshots`` or ``(N, S)``).
        center: ``"mean"`` (the mean of the snapshots), or an ``(N,)`` vector.

    Returns:
        ``(centred snapshots, u_ref)``. For a ``Snapshots`` the reference
        moves from the values to the lifting (``full()`` unchanged).

    Raises:
        ValueError: On an unknown string or a vector of the wrong size.
    """
    values = getattr(snapshots, "values", snapshots)
    if isinstance(center, str):
        if center != "mean":
            raise ValueError(f"center={center!r}: give 'mean' or an (N,) vector")
        ref = scimba.xp.mean(values, axis=1)
    else:
        ref = scimba.xp.asarray(center)
        if ref.shape != (values.shape[0],):
            raise ValueError(
                f"center has shape {ref.shape}, expected ({values.shape[0]},)"
            )
    if hasattr(snapshots, "shifted"):
        return snapshots.shifted(ref), ref
    return values - ref[:, None], ref


class AffineFeatures(FeatureMap):
    """``phi'(z) = [phi(z); 1]``: the features of ``phi`` and a constant.

    Args:
        features: The :class:`FeatureMap` ``phi``.
    """

    def __init__(self, features: FeatureMap):
        self.features = features

    def __call__(self, z: Any) -> Any:
        """``[phi(z); 1]``.

        Args:
            z: ``(r,)``.

        Returns:
            ``(m + 1,)``.
        """
        phi = self.features(z)
        return scimba.xp.concatenate([phi, scimba.xp.ones(1, dtype=phi.dtype)])

    def jacobian(self, z: Any) -> Any:
        """``[T(z); 0]``.

        Args:
            z: ``(r,)``.

        Returns:
            ``(m + 1, r)``.
        """
        jac = self.features.jacobian(z)
        return scimba.xp.concatenate(
            [jac, scimba.xp.zeros((1, jac.shape[1]), dtype=jac.dtype)]
        )


class CenteredManifold(FeatureManifold):
    """``decode(z) = u_ref + decode_0(z)`` for a manifold with stored modes.

    ``encode(u) = encode_0(u - u_ref)``. ``B' = [B | u_ref]``, ``phi'(z) =
    [phi(z); 1]`` (see the module docstring). Build it from snapshots with
    :meth:`build` (the POD of the centred snapshots), or from a manifold and a
    vector. A reduced model solved from ``z = 0`` then starts at ``u_ref`` (plus
    ``decode_0(0)``), not at ``u = 0``.

    Args:
        manifold: The manifold of the centred snapshots (stored modes).
        reference: ``(N,)``, ``u_ref``.

    Raises:
        ValueError: On a manifold without stored modes or a vector of the
            wrong size.
    """

    def __init__(self, manifold: Any, reference: Any):
        if not manifold.has_stored_modes:
            raise ValueError("CenteredManifold needs stored modes (modes=None: B = Id)")
        ref = scimba.xp.asarray(reference)
        if ref.shape != (manifold.n,):
            raise ValueError(
                f"reference has shape {ref.shape}, expected ({manifold.n},)"
            )
        modes = scimba.xp.concatenate([manifold.feature_modes(), ref[:, None]], axis=1)
        super().__init__(
            AffineFeatures(manifold.feature_map()),
            modes,
            space=manifold.spaces,
            inner_product=manifold.full_inner_product(),
            r=manifold.n_reduced,
        )
        self.reference = ref
        self.centered_encoder = manifold

    @classmethod
    def build(
        cls, snapshots: Any, make: Callable, center: Any = "mean"
    ) -> "CenteredManifold":
        """The manifold ``make(centred snapshots)`` plus the offset (eager).

        Args:
            snapshots: The homogeneous snapshots (``Snapshots`` or ``(N, S)``).
            make: ``centred snapshots -> manifold`` (a POD basis wrapped in a
                :class:`~scimba_jax.rom.manifold.linear.LinearManifold`, a
                closure manifold, ...): everything fitted on the snapshots is
                fitted on the centred ones.
            center: ``"mean"`` or an ``(N,)`` vector.

        Returns:
            The :class:`CenteredManifold`.
        """
        centred, ref = center_snapshots(snapshots, center)
        return cls(make(centred), ref)

    def encode(self, u: Any, mu: Any = None) -> Any:
        """``encode_0(u - u_ref)``.

        Args:
            u: ``(N,)``, ``u - lifting``.
            mu: Unused.

        Returns:
            ``(r,)``.
        """
        return self.centered_encoder.encode(u - self.reference, mu)
