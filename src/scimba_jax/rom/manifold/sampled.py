"""A decoder known on a sample only (hyper-decoder, student decoder).

Cocola et al. (arXiv 2303.09630) train a decoder ``phi_s: z -> R^{n_s}`` on the
restricted snapshots ``P_s u`` only (``P_s`` the closure DOFs of the
collocation points) and reconstruct a full field by gappy POD; the student
decoder of Romor, Stabile and Rozza (JCP 524, 2025) reproduces a teacher on
the same kind of sub-mesh. Both are a :class:`SampledManifold`:

- the solve reads ``phi_s`` on the sample (``decode_at``, exact: it IS the
  model), with ``CollocatedResidual(points=GivenPoints(sample))``, LSPG only;
- :meth:`SampledManifold.decode` is an approximate reconstruction
  (:class:`~scimba_jax.rom.hyperreduction.points.GappyPOD`, ``O(N r_g)``),
  ``decode_is_exact = False``, and the model report says so.

Order of construction: snapshots, POD, ``CollocationSample.from_modes``,
``sample.restrict(snapshots)`` (the training data of ``phi_s``, phase L),
``NonlinearROM.build(manifold=SampledManifold(...), projection="lspg",
hyper_reduction=CollocatedResidual(points=GivenPoints(sample)))``.

Plan: ``notes/rom_hyperreduction_autoencoders_plan.md`` (2.6).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.rom.manifold.base import (
    FeatureMap,
    SpaceBasis,
    TrialManifold,
    closure_indices,
)

__all__ = ["SampledFeatures", "SampledManifold", "teacher_targets"]


def _positions(closure: np.ndarray, index: Any) -> np.ndarray:
    """Where the flat DOFs ``index`` sit in the sorted ``closure`` (eager)."""
    index = np.asarray(index, dtype=int).reshape(-1)
    pos = np.searchsorted(closure, index)
    pos = np.clip(pos, 0, closure.size - 1)
    if not np.array_equal(closure[pos], index):
        raise ValueError(
            "a decoder known on its sample only was asked DOFs outside the "
            "sample's closure: build the hyper-reduction on the manifold's "
            "sample (CollocatedResidual(points=GivenPoints(manifold.sample)))"
        )
    return pos


class SampledFeatures(FeatureMap):
    """The feature map the online programs read: ``phi_s`` at closure DOFs.

    Args:
        phi_s: The decoder ``z -> (n_s,)`` (closure order).
        closure: ``(n_s,)`` sorted numpy flat DOFs.
    """

    def __init__(self, phi_s: Any, closure: Any):
        self.phi_s = phi_s
        self.closure = np.asarray(closure, dtype=int)

    def __call__(self, z: Any) -> Any:
        """Refused: the full field is a reconstruction (``SampledManifold.decode``).

        Args:
            z: Unused.

        Returns:
            Nothing (raises).

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            "a SampledManifold knows its closure only: decode() reconstructs the "
            "full field (gappy POD)"
        )

    def at(self, z: Any, index: Any) -> Any:
        """``phi_s(z)`` at the flat DOFs ``index`` (a subset of the closure).

        Args:
            z: ``(r,)``.
            index: ``(q,)`` numpy flat DOFs (static).

        Returns:
            ``(q,)``.
        """
        pos = _positions(self.closure, index)
        values = self.phi_s(z)
        if np.array_equal(pos, np.arange(self.closure.size)):
            return values  # the whole closure, in order (the model's case)
        return values[pos]


class SampledManifold(TrialManifold):
    """``z -> phi_s(z)`` on the closure of a sample; the full field by reconstruction.

    Args:
        phi_s: A network (any pytree callable) ``z -> (n_s,)``, the values of the
            homogeneous field at ``sample.closure`` (in that order).
        sample: The :class:`~scimba_jax.rom.hyperreduction.points.CollocationSample`.
        space: The FE/DG variables (or the list of a multi-space scheme).
        r: Number of reduced unknowns.
        reconstruction: A callable closure values ``(n_s,) -> (N,)``
            (:class:`~scimba_jax.rom.hyperreduction.points.GappyPOD`), or None
            (then :meth:`decode` refuses).
        encoder: A network ``P_s u -> z`` (Cocola et al.: the encoder reads the
            sample), or None (then :meth:`encode` refuses).
        inner_product: ``X`` on the full DOFs; the L2 mass if None.
    """

    decode_is_exact = False
    free: Any = None

    def __init__(
        self,
        phi_s: Any,
        sample: Any,
        *,
        space: Any,
        r: int,
        reconstruction: Any = None,
        encoder: Any = None,
        inner_product: Any = None,
    ):
        self.phi_s = phi_s
        self.sample = sample
        self.basis = SpaceBasis(space, inner_product)
        self.n_unknowns = int(r)
        self.reconstruction = reconstruction
        self.encoder = encoder

    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns ``r``.

        Returns:
            ``r``.
        """
        return int(self.n_unknowns)

    @property
    def has_stored_modes(self) -> bool:
        """No ``B``: the model goes through the closure route.

        Returns:
            False.
        """
        return False

    def feature_map(self) -> SampledFeatures:
        """``phi_s`` read at closure DOFs (what the online programs take).

        Returns:
            A :class:`SampledFeatures`.
        """
        return SampledFeatures(self.phi_s, self.sample.closure)

    def decode(self, z: Any, mu: Any = None) -> Any:
        """The reconstructed full field (approximate).

        Args:
            z: ``(r,)``.
            mu: Unused.

        Returns:
            ``(N,)``.

        Raises:
            ValueError: Without a reconstruction.
        """
        if self.reconstruction is None:
            raise ValueError(
                "SampledManifold without reconstruction: give reconstruction="
                "GappyPOD(modes, sample) to output full fields"
            )
        return self.reconstruction(self.phi_s(z))

    def encode(self, u: Any, mu: Any = None) -> Any:
        """``encoder(P_s u)``.

        Args:
            u: ``(N,)``, ``u - lifting``.
            mu: Unused.

        Returns:
            ``(r,)``.

        Raises:
            ValueError: Without an encoder.
        """
        if self.encoder is None:
            raise ValueError("SampledManifold: give an encoder (P_s u -> z)")
        return self.encoder(self.sample.restrict(u))

    def sample_rows(self, scheme: Any, plan: Any) -> Any:
        """The closure DOFs of ``plan``, which must be the manifold's sample.

        Args:
            scheme: A concrete scheme.
            plan: The ``SamplePlan``.

        Returns:
            One ``(c, k, o)`` integer array of flat DOFs per space.

        Raises:
            ValueError: When ``plan`` is not the sample's plan.
        """
        if not np.array_equal(plan.cells, self.sample.plan.cells):
            raise ValueError(
                "SampledManifold: the plan is not the manifold's sample; use "
                "CollocatedResidual(points=GivenPoints(manifold.sample))"
            )
        return closure_indices(scheme, plan, self.n)

    def decode_at(self, z: Any, rows: Any, mu: Any = None) -> Any:
        """``phi_s(z)`` in the closure layout (exact: it is the model).

        Args:
            z: ``(r,)``.
            rows: What :meth:`sample_rows` returned.
            mu: Unused.

        Returns:
            Per space ``(c, k, o)``.
        """
        values = self.phi_s(z)
        closure = self.sample.closure
        return tuple(
            values[_positions(closure, idx)].reshape(np.shape(idx)) for idx in rows
        )

    def report(self) -> dict:
        """The keys a model report adds: ``decode`` and ``output_cost``.

        Returns:
            A dict.
        """
        if hasattr(self.reconstruction, "report"):
            return dict(self.reconstruction.report())
        return {
            "decode": (
                "approximate: a reconstruction from "
                f"{self.sample.n_closure} sampled DOFs"
                if self.reconstruction is not None
                else "none: the decoder knows its sample only"
            ),
            "output_cost": "the reconstruction's, only when a full field is asked",
        }


def teacher_targets(teacher: Any, z: Any, sample: Any) -> Any:
    """The closure values of a teacher manifold: the targets of a student ``phi_s``.

    ``teacher.decode`` restricted to ``sample.closure`` for a batch of latent
    codes (Romor, Stabile and Rozza: the student is trained to reproduce the
    teacher on the sub-mesh; the training is phase L). Offline: the full decode,
    ``O(N)`` per code.

    Args:
        teacher: A trial manifold with an exact decode.
        z: ``(B, r)``.
        sample: The ``CollocationSample``.

    Returns:
        ``(B, n_s)``.
    """
    return scimba.vmap(lambda x: sample.restrict(teacher.decode(x)))(z)
