"""Vector/field/scalar ParamFunction subclasses and operators on such likes."""

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamFieldFunction,  # noqa: F401
    ParamMatrixFunction,  # noqa: F401
    ParamScalarFunction,  # noqa: F401
    ParamVecFunction,  # noqa: F401
    arg,  # noqa: F401
)


def project_off(u: ParamVecFunction, f: Any, eps: float = 1e-30) -> ParamVecFunction:
    """Pointwise projection of ``u`` off ``f``: ``u - (f·u / f·f) f``, matrix-free.

    Args:
        u: the field to project, a ParamVecFunction (or ParamFieldFunction).
        f: the direction; a ParamFunction, callable or constant, promoted to
            ``u``'s signature like the binary operators.
        eps: guard added to ``f·f`` to avoid 0/0 where ``f`` vanishes.

    Returns:
        A ParamVecFunction of the size of ``u`` (a ParamFieldFunction if ``u`` is).
    """
    fpf = u._to_paramfunc(f)
    up, fp = u.get_paramfunc_promoted(fpf)

    def _proj(*args: Any) -> scimba.xp.ndarray:
        uv = up(*args)
        fv = fp(*args)
        return uv - (scimba.xp.dot(fv, uv) / (scimba.xp.dot(fv, fv) + eps)) * fv

    if isinstance(u, ParamFieldFunction):
        return ParamFieldFunction(up.dims, _proj, up.f_type, u.main_var)
    return ParamVecFunction(u.size, up.dims, _proj, f_type=up.f_type)


def orthogonal_projector(
    f: ParamVecFunction, eps: float = 1e-30
) -> ParamMatrixFunction:
    """The local orthogonal projector matrix ``P = I - f fᵀ / ‖f‖²``, ``(d, d)``.

    Args:
        f: the direction; a ParamVecFunction/ParamFieldFunction of size ``d``.
        eps: guard added to ``f·f`` to avoid division by zero.

    Returns:
        A ParamMatrixFunction giving ``P(space, x, mu)`` of shape ``(d, d)``.
    """
    d = f.size

    def _mat(*args: Any) -> scimba.xp.ndarray:
        fv = f(*args)
        return scimba.xp.eye(d) - scimba.xp.outer(fv, fv) / (
            scimba.xp.dot(fv, fv) + eps
        )

    return ParamMatrixFunction(f.dims, _mat, f_type=f.f_type)
