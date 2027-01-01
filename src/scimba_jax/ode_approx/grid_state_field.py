"""A grid operator (FNO, U-Net, ...) as the vector field or step of a flow.

The flows of ``ode_approx`` and the ParamFunction algebra work on a flat state
``(dim,)``; a neural operator on a grid works on ``(*grid_shape, channels)``.
:class:`GridStateField` is the reshape in both directions around the operator,
and holds the operator as a pytree field, so its declared weights are trained
(a closure over the operator would bake them into the program).
"""

from __future__ import annotations

from math import prod
from typing import Any, Callable, Sequence

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class GridStateField(ScimbaPytree):
    """``F(u, mu) = flat(op(grid(u)))``, a grid operator on a flat state.

    ``grid(u)`` reshapes ``(prod(grid_shape) * channels,)`` to
    ``(*grid_shape, channels)`` (channels last, the convention of the grid
    operators of ``neural_operator``) and ``flat`` reshapes back; both are free
    in XLA. Called positionally in the flow's ``f_type`` order: ``(u, mu)`` or
    ``(t, u, mu)``, ``t`` being ignored (a time-dependent operator reads ``t``
    through ``mu`` or a channel of its own).

    Args:
        op: The grid operator, a pytree callable ``op(grid)`` or
            ``op(grid, mu)``; its declared trainable leaves are trained.
        grid_shape: The spatial shape, e.g. ``(32, 32)``.
        channels: Channels of the state.
        pass_mu: Whether ``op`` takes ``mu`` (a modulated operator).
        mu_channels: Whether ``mu`` is appended to the input as constant
            channels (``op`` then declares ``channels + params_dim`` inputs).
    """

    def __init__(
        self,
        op: Callable[..., NDARRAY_TYPE],
        grid_shape: Sequence[int],
        channels: int = 1,
        pass_mu: bool = False,
        mu_channels: bool = False,
    ):
        self.op = op
        self.grid_shape = tuple(int(s) for s in grid_shape)
        self.channels = int(channels)
        self.pass_mu = bool(pass_mu)
        self.mu_channels = bool(mu_channels)

    @property
    def dim(self) -> int:
        """Size of the flat state.

        Returns:
            ``prod(grid_shape) * channels``.
        """
        return prod(self.grid_shape) * self.channels

    def to_grid(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``(dim,)`` -> ``(*grid_shape, channels)``.

        Args:
            u: The flat state.

        Returns:
            The state on the grid.
        """
        return u.reshape(*self.grid_shape, self.channels)

    def to_flat(self, g: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``(*grid_shape, c)`` -> ``(prod(grid_shape) * c,)``.

        Args:
            g: A field on the grid.

        Returns:
            The flat field.
        """
        return g.reshape(-1)

    def __call__(self, *args: Any) -> NDARRAY_TYPE:
        """The operator on the flat state ``args[-2]``, parameters ``args[-1]``.

        Args:
            *args: ``(u, mu)`` or ``(t, u, mu)``.

        Returns:
            The flat output, ``(dim,)`` for an operator that keeps the channels.
        """
        u, mu = args[-2], args[-1]
        g = self.to_grid(u)
        if self.mu_channels:
            const = scimba.xp.broadcast_to(mu, (*self.grid_shape, mu.shape[-1]))
            g = scimba.xp.concatenate([g, const], axis=-1)
        out = self.op(g, mu) if self.pass_mu else self.op(g)
        return self.to_flat(out)
