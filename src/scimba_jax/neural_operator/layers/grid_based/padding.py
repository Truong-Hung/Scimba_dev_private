r"""Padding and cropping on a cartesian grid, to choose a transform's extension.

``u -> Padding -> transform -> ... -> inverse -> Cropping -> v``. One sample,
channels last, spatial axes only, no learned parameter.
"""

from typing import Sequence

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

#: Extension name -> ``scimba.xp.pad`` mode and options.
PADDING_MODES = {
    "zeros": ("constant", {}),
    "even": ("symmetric", {}),
    "mirror": ("reflect", {}),
    "odd": ("reflect", {"reflect_type": "odd"}),
    "periodic": ("wrap", {}),
    "edge": ("edge", {}),
}


def _as_widths(
    width: int | Sequence[int] | Sequence[tuple[int, int]], dim: int
) -> tuple[tuple[int, int], ...]:
    """Normalise the padding width to one ``(before, after)`` pair per axis."""
    if isinstance(width, int):
        return ((width, width),) * dim
    values = list(width)
    if len(values) != dim:
        raise ValueError(f"expected {dim} widths, got {len(values)}")
    pairs = []
    for value in values:
        if isinstance(value, int):
            pairs.append((value, value))
        else:
            pairs.append((int(value[0]), int(value[1])))
    return tuple(pairs)


class Padding(ScimbaPytree):
    """Extend the field along the spatial axes.

    Args:
        dim: number of spatial axes,
        width: added width, an int, one per axis, or a ``(before, after)``
            pair per axis,
        mode: a key of :data:`PADDING_MODES`; default ``"zeros"``.

    Raises:
        ValueError: unknown mode.
    """

    def __init__(
        self,
        dim: int,
        width: int | Sequence[int] | Sequence[tuple[int, int]],
        mode: str = "zeros",
    ):
        if mode not in PADDING_MODES:
            raise ValueError(
                f"unknown extension: {mode!r}, expected one of {sorted(PADDING_MODES)}"
            )
        self.dim = dim
        self.width = _as_widths(width, dim)
        self.mode = mode

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Pad one sample."""
        jax_mode, options = PADDING_MODES[self.mode]
        widths = list(self.width) + [(0, 0)] * (u.ndim - self.dim)
        return scimba.xp.pad(u, widths, mode=jax_mode, **options)


class Cropping(ScimbaPytree):
    """Remove what :class:`Padding` added.

    Args:
        dim: number of spatial axes,
        width: removed width, in the format of :class:`Padding`.
    """

    def __init__(
        self,
        dim: int,
        width: int | Sequence[int] | Sequence[tuple[int, int]],
    ):
        self.dim = dim
        self.width = _as_widths(width, dim)

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Crop one sample."""
        slices = tuple(
            slice(before, u.shape[axis] - after)
            for axis, (before, after) in enumerate(self.width)
        )
        return u[slices]
