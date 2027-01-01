"""Format evaluation output."""

import scimba

NDARRAY_TYPE = scimba.xp.ndarray


def _normalize_shape(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Format the shape of evaluation output."""
    if x.ndim == 0:
        x = scimba.xp.expand_dims(x, axis=0)
    if x.ndim == 1:
        x = scimba.xp.expand_dims(x, axis=1)
    return x


def _make_tuple(
    x: NDARRAY_TYPE | tuple[NDARRAY_TYPE, ...],
    one_loss_by_equation: bool,
) -> tuple[NDARRAY_TYPE, ...]:
    """Format evaluation output."""
    if isinstance(x, tuple):
        return x
    else:
        if one_loss_by_equation:
            # print("x.shape avant: ", x.shape)
            x = _normalize_shape(x)
            # print("x.shape après: ", x.shape)
            return tuple(x[..., i : i + 1] for i in range(x.shape[-1]))
        else:
            return (x,)
