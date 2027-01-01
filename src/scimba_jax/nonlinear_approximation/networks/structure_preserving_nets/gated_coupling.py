"""Gated coupling flows: invertible maps conditional on time, identity at their start.

``__call__`` is the map ``S`` (data -> base, the density-flow spaces' convention),
:meth:`GatedCouplingFlow.backward` its closed-form inverse and
:meth:`GatedCouplingFlow.log_abs_det_jacobian` its exact log-determinant. Design:
NOTES.md, ``GatedCouplingFlow``.
"""

from __future__ import annotations

import copy
from typing import Sequence

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.scimba_pytree import ScimbaPytree, stack_pytrees
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class GatedCoupling(ScimbaPytree):
    """One coupling layer: ``y' = m y + (1 - m) (y e^{g s} + g b)``.

    ``(s, b)`` come from one conditioner of ``(m y, c)``; the gate is ``g = a
    clip(t - t_on, 0, t_off - t_on)`` (continuous) or ``a`` (discrete).

    Args:
        size: the state dimension ``d``.
        conditional_size: the size of the conditional input ``c``.
        mask: ``(d,)`` 0/1, the components that condition (kept).
        affine: whether the layer scales (else additive).
        continuous: whether ``c[0]`` is the time of the gate.
        hidden_sizes: the conditioner's hidden layers.
        activation: its activation.
        key: the random key.
        periods: ``{axis: period}`` of the periodic state axes.
    """

    def __init__(
        self,
        size: int,
        conditional_size: int,
        mask: np.ndarray,
        affine: bool,
        continuous: bool,
        hidden_sizes: Sequence[int],
        activation: str,
        key: NDARRAY_TYPE,
        periods: dict[int, float],
    ):
        self.size, self.affine, self.continuous = size, affine, continuous
        axes = tuple(sorted(periods))
        embedding = {}
        if axes:
            embedding = dict(
                embedding="periodic",
                embedding_axes=axes,
                periods=tuple(float(periods[a]) for a in axes),
            )
        net = MLP(
            in_size=size + conditional_size,
            out_size=(2 if affine else 1) * size,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key,
            **embedding,
        )
        last = net.layers[-1]
        last.weight = scimba.xp.zeros_like(last.weight)
        if last.bias is not None:
            last.bias = scimba.xp.zeros_like(last.bias)
        self.net = net
        free = np.ones(size)
        free[list(axes)] = 0.0
        self.mask = scimba.xp.asarray(mask)
        self.scale_free = scimba.xp.asarray((1.0 - mask) * free)
        self.t_on, self.t_off, self.active = (
            scimba.xp.asarray(np.asarray(v, dtype=float)) for v in (0.0, np.inf, 1.0)
        )

    def _scale_shift(
        self, y: NDARRAY_TYPE, cond: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
        """``(kept part, g s, g b)``; the conditioner reads ``min(t, t_off)``."""
        kept, g = self.mask * y, self.active
        if self.continuous:
            span = scimba.xp.maximum(self.t_off - self.t_on, 0.0)
            g = g * scimba.xp.clip(cond[0] - self.t_on, 0.0, span)
            clamped = scimba.xp.minimum(cond[:1], self.t_off)
            cond = scimba.xp.concatenate([clamped, cond[1:]], axis=-1)
        out = self.net(scimba.xp.concatenate([kept, cond], axis=-1))
        if self.affine:
            s = self.scale_free * 2.0 * scimba.xp.tanh(out[: self.size] / 2.0)
            b = out[self.size :]
        else:
            s, b = scimba.xp.zeros((self.size,), dtype=out.dtype), out
        return kept, g * s, g * (1.0 - self.mask) * b

    def forward(
        self, y: NDARRAY_TYPE, cond: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """The layer and its log-determinant.

        Args:
            y: ``(d,)``.
            cond: ``(c,)``.

        Returns:
            ``(y', log det)``.
        """
        kept, gs, gb = self._scale_shift(y, cond)
        out = kept + (1.0 - self.mask) * y * scimba.xp.exp(gs) + gb
        return out, scimba.xp.sum(gs)

    def inverse(self, y: NDARRAY_TYPE, cond: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The inverse layer (closed form).

        Args:
            y: ``(d,)``.
            cond: ``(c,)``.

        Returns:
            ``(d,)``.
        """
        kept, gs, gb = self._scale_shift(y, cond)
        return kept + ((1.0 - self.mask) * y - gb) * scimba.xp.exp(-gs)


class GatedCouplingFlow(ScimbaModule):
    """``L`` gated coupling layers, stacked and applied by one ``lax.scan``.

    Inputs are ``concat(x, c)``, ``c = (t - t_0, mu)`` for a continuous flow
    and ``mu`` for a discrete one.

    Args:
        size: the state dimension ``d``.
        conditional_size: the size of ``c``.
        n_layers: ``L``.
        continuous: whether ``c[0]`` is the time of the gates.
        coupling: ``"affine"`` or ``"additive"`` (volume preserving).
        hidden_sizes: each conditioner's hidden layers.
        activation: their activation.
        key: the random key.
        periods: ``{axis: period}`` of the periodic state axes.

    Raises:
        ValueError: for an unknown coupling, or a continuous flow without time.
    """

    def __init__(
        self,
        size: int,
        conditional_size: int = 0,
        n_layers: int = 4,
        continuous: bool = True,
        coupling: str = "affine",
        hidden_sizes: Sequence[int] = (16,),
        activation: str = "tanh",
        key: NDARRAY_TYPE | None = None,
        periods: dict[int, float] | None = None,
    ):
        if coupling not in ("affine", "additive"):
            raise ValueError(f"coupling is 'affine' or 'additive', got {coupling!r}")
        if continuous and conditional_size < 1:
            raise ValueError("a continuous flow reads the time: conditional_size >= 1")
        self.size = int(size)
        keys = scimba.random.split(
            scimba.random.key(0) if key is None else key, n_layers
        )
        idx = np.arange(self.size)
        self.layers = stack_pytrees(
            *(
                GatedCoupling(
                    self.size,
                    int(conditional_size),
                    (((idx + i) % 2 == 0) & (self.size > 1)).astype(float),
                    coupling == "affine",
                    bool(continuous),
                    hidden_sizes,
                    activation,
                    keys[i],
                    dict(periods or {}),
                )
                for i in range(n_layers)
            )
        )

    def forward_and_log_det(
        self, inputs: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """``(S(x), log det grad_x S(x))`` in one pass.

        Args:
            inputs: ``concat(x, c)``.

        Returns:
            ``((d,), ())``.
        """
        y, cond = inputs[: self.size], inputs[self.size :]

        def step(carry, layer):
            y, dld = layer.forward(carry[0], cond)
            return (y, carry[1] + dld), None

        zero = scimba.xp.zeros((), y.dtype)
        return scimba.lax.scan(step, (y, zero), self.layers)[0]

    def __call__(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``S(x)`` (data -> base).

        Args:
            inputs: ``concat(x, c)``.

        Returns:
            ``(d,)``.
        """
        return self.forward_and_log_det(inputs)[0]

    def backward(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``S^{-1}(z)`` (base -> data, the push), closed form.

        Args:
            inputs: ``concat(z, c)``.

        Returns:
            ``(d,)``.
        """
        y, cond = inputs[: self.size], inputs[self.size :]

        def step(y, layer):
            return layer.inverse(y, cond), None

        return scimba.lax.scan(step, y, self.layers, reverse=True)[0]

    def log_abs_det_jacobian(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``log |det grad_x S|`` (exact).

        Args:
            inputs: ``concat(x, c)``.

        Returns:
            A scalar.
        """
        return self.forward_and_log_det(inputs)[1]

    def abs_det_jacobian(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``|det grad_x S|``.

        Args:
            inputs: ``concat(x, c)``.

        Returns:
            A scalar.
        """
        return scimba.xp.exp(self.log_abs_det_jacobian(inputs))

    def with_gates(
        self,
        t_on: NDARRAY_TYPE | None = None,
        t_off: NDARRAY_TYPE | None = None,
        active: NDARRAY_TYPE | None = None,
    ) -> GatedCouplingFlow:
        """A copy with new gate arrays (frozen children: no recompilation).

        Args:
            t_on: ``(L,)`` start times; None keeps the current ones.
            t_off: ``(L,)`` end times (``inf``: never clamped); None keeps them.
            active: ``(L,)`` activities (0 or 1); None keeps them.

        Returns:
            The new flow.
        """
        new, layers = copy.copy(self), copy.copy(self.layers)
        for name, value in dict(t_on=t_on, t_off=t_off, active=active).items():
            if value is not None:
                old = getattr(layers, name)
                setattr(layers, name, scimba.xp.asarray(value).astype(old.dtype))
        new.layers = layers
        return new


__all__ = ["GatedCoupling", "GatedCouplingFlow"]
