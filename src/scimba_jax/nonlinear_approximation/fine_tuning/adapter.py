"""Interface of a fine-tuning adapter attached to a :class:`Linear` layer.

An adapter lives in ``Linear.adapter`` and adds a correction to the layer, so
that the layer computes ``x @ weight.T + adapter(x, weight) + bias``. The fields of an
adapter are declared ``trainable(True)`` by the adapter class itself; the base
weight and bias of the layer are frozen per instance by
:func:`scimba_jax.nonlinear_approximation.fine_tuning.api.fine_tune`.

Convention: the weight of a :class:`Linear` has shape ``(out, in)``.
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule


class Adapter(ScimbaModule):
    """Base class of the adapters (one subclass per family, one file per family).

    A subclass implements :meth:`init`, :meth:`__call__`, :meth:`delta_weight`
    and :meth:`n_params`. :meth:`merge` has a default implementation.
    """

    @classmethod
    def init(
        cls, weight: scimba.Array, *, key: scimba.Array, **cfg: Any
    ) -> tuple[Adapter, scimba.Array]:
        """Build the adapter of a layer from its pre-trained weight.

        Args:
            weight: Pre-trained weight ``W0`` of the layer, shape ``(out, in)``.
            key: Random key (ignored by deterministic families).
            **cfg: Family specific options.

        Returns:
            ``(adapter, base_weight)``, where ``base_weight`` is the weight the
            layer keeps (frozen) so that ``base_weight + adapter.delta_weight()``
            equals ``W0`` up to rounding: the output of the adapted layer is
            identical to the one of the original layer at initialisation.

        Raises:
            NotImplementedError: in the base class.
        """
        raise NotImplementedError

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Correction added to the output of the layer, shape ``(..., out)``.

        Args:
            x: Input of the layer, shape ``(..., in)``.
            weight: The frozen weight held by the layer, shape ``(out, in)``
                (needed by the multiplicative families, ignored by the others).

        Returns:
            The correction, to be added to ``x @ weight.T``.

        Raises:
            NotImplementedError: in the base class.
        """
        raise NotImplementedError

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense correction ``Delta W`` of shape ``(out, in)``.

        Args:
            weight: The frozen weight held by the layer (see :meth:`__call__`).

        Returns:
            The dense correction.

        Raises:
            NotImplementedError: in the base class.
        """
        raise NotImplementedError

    def merge(self, weight: scimba.Array) -> scimba.Array:
        """Weight of the equivalent classic layer.

        Args:
            weight: The (frozen) weight held by the adapted layer.

        Returns:
            ``weight + Delta W``.
        """
        return weight + self.delta_weight(weight)

    def merge_bias(self, bias: scimba.Array | None) -> scimba.Array | None:
        """Bias of the equivalent classic layer (unchanged by default).

        Args:
            bias: The (frozen) bias held by the adapted layer, or ``None``.

        Returns:
            The merged bias.
        """
        return bias

    def n_params(self) -> int:
        """Number of trainable scalars of the adapter.

        Returns:
            The count of scalars the optimiser may move.

        Raises:
            NotImplementedError: in the base class.
        """
        raise NotImplementedError
