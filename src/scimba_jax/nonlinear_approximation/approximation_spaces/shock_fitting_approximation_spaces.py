r"""Shock-fitting space: one network per cell between shock lines, one per line.

Non-diffusive neural network (NDNN) method of Lorin and Novruzi (J. Comput.
Phys. 513, 2024), in the "modified" form of Pascal, Duvigneau and Monasse (Inria
RR-9605, 2025). The residuals are in
:mod:`scimba_jax.physical_models.temporal_pde.shock_fitting`.
"""

from __future__ import annotations

from typing import Callable, Sequence

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
    default_post_processing,
    default_pre_processing,
    per_model,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def heaviside(v: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Heaviside function, 1 for ``v > 0``.

    Args:
        v: The argument.

    Returns:
        ``H(v)``.
    """
    return scimba.xp.where(v > 0.0, 1.0, 0.0)


def coordinate(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """The space coordinate, as a callable composable with ParamFunctions.

    Args:
        x: The position.

    Returns:
        ``x``.
    """
    return x


def cell_indicators(shocks: Sequence[ParamFunction]) -> list[ParamFunction]:
    """Indicators of the K + 1 cells of K shock lines, left to right.

    Cell ``k`` lies between the ``k``-th and ``(k + 1)``-th lines in sorted
    order, so the cells cover the domain once even after lines cross (merged
    shocks).

    Args:
        shocks: The shock positions ``s_1, ..., s_K``, ordered at the start.

    Returns:
        The indicators ``chi_0, ..., chi_K``.
    """
    lines = list(shocks)
    if len(lines) > 1:
        ordered = scimba.xp.sort << ParamVecFunction.cat(lines)
        lines = ordered.components()
    chis = [heaviside << (lines[0] - coordinate)]
    for left, right in zip(lines[:-1], lines[1:]):
        chis.append(heaviside << ((coordinate - left) * (right - coordinate)))
    chis.append(heaviside << (coordinate - lines[-1]))
    return chis


def piecewise(
    chis: Sequence[ParamFunction], fields: Sequence[ParamFunction]
) -> ParamFunction:
    """``sum_k chi_k field_k``.

    Args:
        chis: The cell indicators.
        fields: One field per cell.

    Returns:
        The piecewise field.
    """
    out = chis[0] * fields[0]
    for chi, field in zip(chis[1:], fields[1:]):
        out = out + chi * field
    return out


def shock_pre_processing(t: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Pre-processing of a shock network: it sees ``t`` only.

    Args:
        t: The time.
        *args: The other inputs, dropped.

    Returns:
        ``t``.
    """
    return t


class ShockPostProcessing:
    """Post-processing of a shock network: ``s(t) = s0 + (t - t0) y``.

    Compared by value, so that two identical spaces share their treedef.

    Args:
        t0: The initial time.
        s0: The shock position at ``t0``.
    """

    def __init__(self, t0: float, s0: float):
        self.t0 = float(t0)
        self.s0 = float(s0)

    def __call__(self, y: NDARRAY_TYPE, t: NDARRAY_TYPE, *args: NDARRAY_TYPE):
        """``s0 + (t - t0) y``."""
        return self.s0 + (t - self.t0) * y

    def __eq__(self, other: object) -> bool:
        """Equal if both have the same ``t0`` and ``s0``."""
        return isinstance(other, ShockPostProcessing) and (self.t0, self.s0) == (
            other.t0,
            other.s0,
        )

    def __hash__(self) -> int:
        """Hash of ``(t0, s0)``."""
        return hash((ShockPostProcessing, self.t0, self.s0))


class ShockFittingApproximationSpace(ApproximationSpace):
    r"""K + 1 state networks between K shock lines, composite solution first.

    The variables are ``(u, N_0, ..., N_K, s_1, ..., s_K)``: ``N_k`` approximates
    the solution in the cell ``k`` of the lines (see :func:`cell_indicators`),
    ``s_i(t)`` the position of line ``i``, and ``u`` is ``N_k`` in cell ``k``.
    Residuals that read ``vars[0]`` (initial and Dirichlet conditions) apply to
    ``u``. A shock network sees ``t`` only, and ``s_i(t0) = s0[i]`` is imposed
    exactly unless ``s0[i]`` is ``None``.

    Args:
        dims: The dimensions of the input variables, ``{"x": 1}``.
        states: The K + 1 state networks, left to right, as
            ``(model, type, size)`` tuples (all of the same type and size).
        shocks: The K shock networks, of input and output size 1.
        model_type: The model type, ``"t_x"``.
        t0: The initial time.
        s0: The shock positions at ``t0``, one per line (``None``: free); a
            single value for a single line.
        pre_processing: Pre-processing of the state networks, one or one per
            network.
        post_processing: Post-processing of the state networks, one or one per
            network.

    Raises:
        ValueError: If there are not K + 1 state networks, or not K values of
            ``s0``.
    """

    def __init__(
        self,
        dims: dict[str, int],
        states: list[tuple[ScimbaModule, str, int | None]],
        shocks: list[ScimbaModule],
        model_type: str = "t_x",
        t0: float = 0.0,
        s0: float | None | Sequence[float | None] = None,
        pre_processing: Callable | list[Callable] = default_pre_processing,
        post_processing: Callable | list[Callable] = default_post_processing,
    ):
        # K lines cut the domain into K + 1 cells, one state network per cell
        if len(states) != len(shocks) + 1:
            raise ValueError(
                f"{len(shocks)} shock lines need {len(shocks) + 1} state networks, "
                f"got {len(states)}"
            )
        # one initial position per line; a single value is repeated for every line
        s0s = list(s0) if isinstance(s0, Sequence) else [s0] * len(shocks)
        if len(s0s) != len(shocks):
            raise ValueError(f"one s0 per shock line expected, got {len(s0s)}")
        # s(t0) = s0 imposed exactly, or a free line if s0 is None
        shock_posts = [
            default_post_processing if s is None else ShockPostProcessing(t0, s)
            for s in s0s
        ]
        n_states = len(states)
        # models: states first, then lines; a line sees t only
        super().__init__(
            dims,
            [*states, *[(m, "scalar", None) for m in shocks]],
            model_type=model_type,
            pre_processing=per_model(pre_processing, n_states, "pre_processing")
            + [shock_pre_processing] * len(shocks),
            post_processing=per_model(post_processing, n_states, "post_processing")
            + shock_posts,
        )
        self.n_shocks = len(shocks)

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Composite solution, then the K + 1 state networks and the K lines.

        Returns:
            The variables ``(u, N_0, ..., N_K, s_1, ..., s_K)``.
        """
        variables = super().create_variables()
        states, shocks = variables[: self.n_shocks + 1], variables[self.n_shocks + 1 :]
        u = states[0]._like(piecewise(cell_indicators(shocks), states))
        return (u, *states, *shocks)
