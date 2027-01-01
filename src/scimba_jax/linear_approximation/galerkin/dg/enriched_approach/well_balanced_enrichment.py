r"""Helpers shared by the well-balanced enriched-DG examples.

Relative L2 drift from a steady state, a timed solve and a frozen PINN prior.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector


def relative_l2_errors_traced(
    variables: VariablesDG,
    dofsl: scimba.xp.ndarray,
    exact_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    x_grid: scimba.xp.ndarray,
    groups: tuple[tuple[int, ...], ...] | None = None,
) -> tuple[scimba.xp.ndarray, ...]:
    """:func:`relative_l2_errors` as JAX scalars, usable under ``jit``/``vmap``.

    Each group of output columns is combined by its vector L2 norm.

    Args:
        variables: The DG variables (mesh + basis + DOFs).
        dofsl: The DOFs to measure against the exact solution.
        exact_fn: ``x -> value`` exact solution, vectorised over points.
        x_grid: Points at which to evaluate both the DOFs and the exact.
        groups: Tuples of output columns, or None for one group per column.

    Returns:
        One relative L2 error per group.
    """
    variables.dofsl = dofsl
    w_h = variables.evaluate(x_grid)
    w_ex = scimba.vmap(exact_fn)(x_grid)

    if groups is None:
        groups = tuple((col,) for col in range(w_h.shape[1]))

    def rel_err(cols: tuple[int, ...]) -> scimba.xp.ndarray:
        cols_arr = scimba.xp.array(cols)
        diff2 = scimba.xp.sum((w_h[:, cols_arr] - w_ex[:, cols_arr]) ** 2, axis=1)
        norm2 = scimba.xp.sum(w_ex[:, cols_arr] ** 2, axis=1)
        return scimba.xp.sqrt(scimba.xp.mean(diff2)) / scimba.xp.sqrt(
            scimba.xp.mean(norm2)
        )

    return tuple(rel_err(cols) for cols in groups)


def relative_l2_errors(
    variables: VariablesDG,
    dofsl: scimba.xp.ndarray,
    exact_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    x_grid: scimba.xp.ndarray,
    groups: tuple[tuple[int, ...], ...] | None = None,
) -> tuple[float, ...]:
    """Per-group relative L2 error of ``variables`` against ``exact_fn``, as floats.

    Args:
        variables: The field; ``variables.dofsl`` is set to ``dofsl``.
        dofsl: DOFs to evaluate ``variables`` at.
        exact_fn: Reference solution ``x -> value``, ``(dim,) -> (out_dim,)``.
        x_grid: Physical points, ``(n_points, dim)``.
        groups: Tuples of output columns, or None for one group per column.

    Returns:
        One relative L2 error per group (one per column by default).
    """
    return tuple(
        float(e)
        for e in relative_l2_errors_traced(variables, dofsl, exact_fn, x_grid, groups)
    )


def solve(
    scheme: Any,
    initial_condition_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    nt: int,
    t0: float = 0.0,
    description: str | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """Initialize then solve ``nt`` steps, timed until the result is ready.

    Args:
        scheme: A time-discrete scheme with ``initialize`` and ``solve``.
        initial_condition_fn: The initial condition ``x -> value``.
        nt: Number of time steps.
        t0: Initial time.
        description: Label of the printed timing line; ``None`` prints nothing.

    Returns:
        ``(dofsl_init, dofsl_final)``.
    """
    start = time.time()
    dofsl_init = scheme.initialize(initial_condition_fn)
    dofsl_final, _ = scheme.solve(dofsl_init, t0=t0, nt=nt)
    scimba.block_until_ready(dofsl_final)
    end = time.time()
    if description is not None:
        print(f"{description} took {end - start:.3f}s")
    return dofsl_init, dofsl_final


def make_prior_fn(
    pinn: Projector,
    mu: scimba.xp.ndarray,
    postprocess: Callable[[scimba.xp.ndarray, scimba.xp.ndarray], scimba.xp.ndarray]
    | None = None,
) -> Callable[[scimba.xp.ndarray], scimba.xp.ndarray]:
    """A trained prior frozen at parameters ``mu``, as a differentiable ``x -> value``.

    Args:
        pinn: The trained prior, queried via ``pinn.evaluate_pointwise(x, mu)``.
        mu: The parameters the prior is frozen at.
        postprocess: Optional ``(x, pinn_output) -> value`` applied to the output.

    Returns:
        ``prior_fn(x) -> value``, ready for ``enriched_basis.make_variables``.
    """

    def prior_fn(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        raw = pinn.evaluate_pointwise(x, mu)
        return raw if postprocess is None else postprocess(x, raw)

    return prior_fn
