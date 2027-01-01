"""Time-marching PINN: chain Projectors over equal sub-intervals of [t0, T].

Each window [t_k, t_{k+1}] gets its own Projector. The IC of window k+1 is
the solution of window k evaluated at t_{k+1}.
"""

from __future__ import annotations

import timeit
from typing import Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DEFAULT_N_BC_COLLOC,
    DEFAULT_N_COLLOC,
    DEFAULT_N_IC_COLLOC,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel

MODEL_FACTORY_TYPE = Callable[[float, float, Callable], AbstractPhysicalModel]
PROJECTOR_FACTORY_TYPE = Callable[
    [AbstractPhysicalModel, AbstractApproxSpace, TensorizedSampler], Projector
]


def _broadcast(value, n: int) -> list:
    if isinstance(value, (list, tuple)):
        assert len(value) == n, f"Expected {n} values, got {len(value)}"
        return list(value)
    return [value] * n


def sampler_model_type(sampler: TensorizedSampler) -> str:
    """Rebuild the model_type string a sampler was built with.

    Args:
        sampler: the tensorized sampler.

    Returns:
        the snake-case model type, e.g. ``"t_x"``.
    """
    inv = {v: k for k, v in sampler.argnums.items()}
    return "_".join(inv[i] for i in sorted(inv))


def _update_time_domain(
    sampler: TensorizedSampler, t_start: float, t_end: float
) -> TensorizedSampler:
    # Return a copy of ``sampler`` with the time domain replaced by ``(t_start, t_end)``
    t_idx = sampler.argnums["t"]
    new_list = list(sampler.list_sampler)
    new_list[t_idx] = UniformTimeSampler((t_start, t_end))

    return TensorizedSampler(
        new_list,
        model_type=sampler_model_type(sampler),
        bc=sampler.bc,
        ic=sampler.ic,
        data_samplers=sampler.data_samplers,
    )


class _WindowLookup:
    """Which window, hence which projector and space, answers for a time."""

    windows: list[tuple[float, float]]
    projectors: list[Projector]

    def which_projector(self, t_val: float) -> Projector:
        """Return the Projector responsible for time ``t_val``.

        Args:
            t_val: the time value.

        Returns:
            the Projector responsible for time ``t_val``.
        """
        for w, (_, we) in enumerate(self.windows):
            if t_val <= we + 1e-12:
                return self.projectors[w]
        return self.projectors[-1]

    def which_space(self, t_val: float) -> AbstractApproxSpace:
        """Return the trained space responsible for time ``t_val``.

        Args:
            t_val: the time value.

        Returns:
            the trained space responsible for time ``t_val``.
        """
        return self.which_projector(t_val).space


class MultiTimeProjector(_WindowLookup):
    """Chain PINNs over time sub-intervals with automatic IC hand-off.

    Args:
        windows: List of ``(t_start, t_end)`` tuples defining the time sub-intervals.
            Windows can be non-uniform. Example: ``[(0., 0.1), (0.1, 0.3), (0.3, 1.)]``.
        model_factory: ``(t_start, t_end, f_ic_rhs) -> AbstractPhysicalModel``.
        projector_factory: ``(model, space, sampler) -> Projector``.
        spaces: List of pre-built :class:`ApproximationSpace`, one per window.
        sampler: A :class:`TensorizedSampler` whose time domain is updated
            automatically for each window. Use ``windows[0]`` as placeholder.
        f_ic_0: Analytical IC ``(xy, mu) -> state`` for window 0.
        key: JAX random key (forwarded to each :meth:`Projector.project`).
        n_epochs: Epochs per window, int (all) or list[int].
        n_colloc: Interior collocation points, int or list[int].
        n_ic_colloc: IC collocation points, int or list[int].
        n_bc_colloc: BC collocation points, int or list[int].
        verbose: Print per-window loss and timing.
    """

    def __init__(
        self,
        windows: list[tuple[float, float]],
        model_factory: MODEL_FACTORY_TYPE,
        projector_factory: PROJECTOR_FACTORY_TYPE,
        spaces: list[AbstractApproxSpace],
        sampler: TensorizedSampler,
        f_ic_0: Callable,
        key: scimba.xp.ndarray,
        n_epochs: int | list[int] = 500,
        n_colloc: int | list[int] = DEFAULT_N_COLLOC,
        n_ic_colloc: int | list[int] = DEFAULT_N_IC_COLLOC,
        n_bc_colloc: int | list[int] = DEFAULT_N_BC_COLLOC,
        verbose: bool = True,
    ):
        n_windows = len(windows)
        assert len(spaces) == n_windows, (
            f"Expected {n_windows} spaces, got {len(spaces)}"
        )
        self.windows: list[tuple[float, float]] = list(windows)

        epochs_list = _broadcast(n_epochs, n_windows)
        colloc_list = _broadcast(n_colloc, n_windows)
        ic_list = _broadcast(n_ic_colloc, n_windows)
        bc_list = _broadcast(n_bc_colloc, n_windows)

        self.projectors: list[Projector] = []
        self.spaces: list[AbstractApproxSpace] = []
        self.loss_histories: list = []

        f_ic = f_ic_0
        for w, (ws, we) in enumerate(self.windows):
            if verbose:
                print(f"Window {w + 1}/{n_windows}  t ∈ [{ws:.4f}, {we:.4f}]")

            win_sampler = _update_time_domain(sampler, ws, we)
            win_model = model_factory(ws, we, f_ic)
            win_space = spaces[w]

            pinn = projector_factory(win_model, win_space, win_sampler)

            t0 = timeit.default_timer()
            key, pinn = pinn.project(
                key,
                win_space,
                epochs_list[w],
                colloc_list[w],
                bc_list[w],
                ic_list[w],
            )
            elapsed = timeit.default_timer() - t0

            self.projectors.append(pinn)
            self.spaces.append(pinn.space)
            self.loss_histories.append(pinn.losses.losses_history)

            if verbose:
                print(f"  loss = {pinn.best_loss['total']:.4e}  ({elapsed:.1f}s)")

            f_ic = self._make_ic_from_space(pinn.space, we)

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _make_ic_from_space(space: AbstractApproxSpace, t_val: float) -> Callable:
        # Return f(*args) = network(t_val, *args) from a trained space.
        vars_ = space.create_variables()
        uv_fn = vars_[0]
        t = scimba.xp.array([t_val])

        def f_ic(*args: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return uv_fn(space, t, *args)

        return f_ic
