"""Time-marching PINN compiled once for every window (experimental, not the default).

Same method as :class:`MultiTimeProjector`. What changes per window (time offset,
IC values) travels through the ``sample_dict``; windows have equal lengths.
"""

from __future__ import annotations

import copy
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
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.multi_time_projector import (  # noqa: E501
    MODEL_FACTORY_TYPE,
    PROJECTOR_FACTORY_TYPE,
    _WindowLookup,
    sampler_model_type,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import (
    PARAM_FUNC_TYPE,
    DataResidual,
    InitialResidual,
)


class _ICDataResidual(DataResidual):
    """The initial condition, written as a data residual: ``u(t_k, x_i) = v_i``.

    Args:
        size: the number of scalar equations,
        model_type: the features the residual is written in, e.g. ``"t_x"``,
        data: ``(*args, values)``; only its shapes matter.
    """

    def __init__(self, size: int, model_type: str, data: tuple):
        super().__init__(
            size=size, model_type=model_type, data=data, batchable_args=True
        )

    def construct_residual(self, *variables: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the quantity compared to the data: the state itself.

        Args:
            *variables: the variables of the approximation space.

        Returns:
            the state, as a parametric function.
        """
        if len(variables) == 1:
            return variables[0]
        return ParamVecFunction.cat(list(variables))


class _ShiftedProjector(Projector):
    """A projector that injects into the sample dict what changes per window.

    The time offset and the IC block are children (traced).
    """

    def build_sample_func(self, *counts: int | dict) -> Callable:
        """Wrap the sampler's function with the per-window traced values.

        Args:
            *counts: the collocation counts, forwarded to the sampler.

        Returns:
            a function mapping a PRNG state to (new state, sample dict).
        """
        base_func = super().build_sample_func(*counts)
        t_idx = self.sampler.argnums["t"]
        n_sampler = self.sampler.n_sampler
        data_labels = set(self.sampler.data_samplers)
        offset = self.t_offset
        ic_label = self.ic_label
        ic_block = tuple(self.ic_args) + (self.ic_vals,)

        def shifted_sample_func(key):
            key, samples = base_func(key)
            shifted = {}
            for label, sample in samples.items():
                if len(sample) == n_sampler and label not in data_labels:
                    sample = (
                        sample[:t_idx] + (sample[t_idx] + offset,) + sample[t_idx + 1 :]
                    )
                shifted[label] = sample
            shifted[ic_label] = ic_block
            return key, shifted

        return shifted_sample_func


def _local_time_sampler(sampler: TensorizedSampler, dt: float) -> TensorizedSampler:
    # A copy of `sampler` drawing local time in [0, dt], with `ic` off.
    t_idx = sampler.argnums["t"]
    new_list = list(sampler.list_sampler)
    new_list[t_idx] = UniformTimeSampler((0.0, dt))

    inv = {v: k for k, v in sampler.argnums.items()}
    model_type = "_".join(inv[i] for i in sorted(inv))

    return TensorizedSampler(
        new_list,
        model_type=model_type,
        bc=sampler.bc,
        ic=False,
        data_samplers=sampler.data_samplers,
    )


def _ic_label(model: AbstractPhysicalModel) -> str:
    # The label the initial residual is filed under.
    for label, residual in model.physical_residuals.items():
        if isinstance(residual, InitialResidual):
            return label
    raise ValueError("the model has no initial residual to turn into data")


class MultiTimeProjectorScan(_WindowLookup):
    """Chain PINNs over time sub-intervals, compiling once for all windows.

    Same arguments as :class:`MultiTimeProjector`, plus ``warm_start``.

    Args:
        windows: list of ``(t_start, t_end)``, all of the same length.
        model_factory: ``(t_start, t_end, f_ic_rhs) -> AbstractPhysicalModel``,
            called once.
        projector_factory: ``(model, space, sampler) -> Projector``, called once.
        spaces: list of pre-built spaces, one per window (same architecture).
        sampler: a :class:`TensorizedSampler`; its time is redrawn in
            ``[0, dt]`` and shifted back by a traced offset.
        f_ic_0: analytical IC ``(x, ...) -> state`` for window 0.
        key: JAX random key.
        n_epochs: epochs per window (a single int: it is the scan length).
        n_colloc: interior collocation points (a single int: it is a shape).
        n_ic_colloc: IC collocation points, drawn once per window.
        n_bc_colloc: BC collocation points (a single int).
        warm_start: when True, window k starts from the weights of window k-1.
        verbose: print per-window loss and timing.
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
        n_epochs: int = 500,
        n_colloc: int = DEFAULT_N_COLLOC,
        n_ic_colloc: int = DEFAULT_N_IC_COLLOC,
        n_bc_colloc: int = DEFAULT_N_BC_COLLOC,
        warm_start: bool = False,
        verbose: bool = True,
    ):
        n_windows = len(windows)
        assert len(spaces) == n_windows, (
            f"Expected {n_windows} spaces, got {len(spaces)}"
        )
        for name, value in (
            ("n_epochs", n_epochs),
            ("n_colloc", n_colloc),
            ("n_ic_colloc", n_ic_colloc),
            ("n_bc_colloc", n_bc_colloc),
        ):
            assert isinstance(value, int), (
                f"{name} must be a single int here: it is a scan length or a "
                "sample shape, so a per-window value would mean a per-window "
                "compilation, which is what this class exists to avoid. Use "
                "MultiTimeProjector for per-window values."
            )

        lengths = [t_end - t_start for t_start, t_end in windows]
        assert max(lengths) - min(lengths) < 1e-12 * max(1.0, max(lengths)), (
            "windows must all have the same length: the sampler draws a local "
            f"time in [0, dt] once and for all, got lengths {lengths}"
        )
        dt = lengths[0]

        self.windows: list[tuple[float, float]] = list(windows)
        self.warm_start = warm_start

        # ── One sampler, one model, one projector, for every window ──────────
        local_sampler = _local_time_sampler(sampler, dt)
        model = model_factory(windows[0][0], windows[0][1], f_ic_0)

        label = _ic_label(model)
        ic_residual = model.physical_residuals.pop(label)
        self._t_idx = sampler.argnums["t"]

        key, ic_args, ic_vals = self._make_ic_block(
            key, local_sampler, n_ic_colloc, windows[0][0], f_ic_0
        )
        model.data_residuals[label] = _ICDataResidual(
            size=ic_residual.size,
            model_type=sampler_model_type(sampler),
            data=tuple(ic_args) + (ic_vals,),
        )

        base = projector_factory(model, spaces[0], local_sampler)
        # A copy seen as a `_ShiftedProjector`, with the window fields added.
        projector = copy.copy(base)
        projector.__class__ = _ShiftedProjector
        projector.ic_label = label
        projector.t_offset = scimba.xp.asarray(windows[0][0])
        projector.ic_args, projector.ic_vals = tuple(ic_args), ic_vals

        self.projectors: list[Projector] = []
        self.spaces: list[AbstractApproxSpace] = []
        self.loss_histories: list = []

        # The pristine per-window state, restored at each window.
        pristine = (projector.losses, projector.optimizer, projector.best_loss)

        space = spaces[0]
        next_ic = None
        for w, (t_start, t_end) in enumerate(self.windows):
            if verbose:
                print(f"Window {w + 1}/{n_windows}  t ∈ [{t_start:.4f}, {t_end:.4f}]")

            # Rebuild rather than mutate: `self.projectors` keeps the previous one.
            projector = self._reset(projector, pristine, t_start, next_ic)

            t0 = timeit.default_timer()
            key, projector = projector.project_scan(
                key, space, n_epochs, n_colloc, n_bc_colloc, n_ic_colloc
            )
            # Blocks on the asynchronous `project_scan` before reading the clock.
            best = float(projector.best_loss["total"])
            elapsed = timeit.default_timer() - t0

            self.projectors.append(projector)
            self.spaces.append(projector.space)
            self.loss_histories.append(projector.losses.losses_history)

            if verbose:
                print(f"  loss = {best:.4e}  ({elapsed:.1f}s)")

            if w + 1 < n_windows:
                # Next IC: the trained network at the junction, evaluated outside
                # the graph.
                trained = projector.space

                def f_ic(*args, _space=trained, _t=t_end):
                    variables = _space.create_variables()
                    return variables[0](_space, scimba.xp.array([_t]), *args)

                key, ic_args, ic_vals = self._make_ic_block(
                    key, local_sampler, n_ic_colloc, self.windows[w + 1][0], f_ic
                )
                next_ic = (tuple(ic_args), ic_vals)
                space = (
                    scimba.tree.map(scimba.xp.array, trained)
                    if warm_start
                    else spaces[w + 1]
                )

    @staticmethod
    def _reset(
        projector: Projector,
        pristine: tuple,
        t_start: float,
        next_ic: tuple | None,
    ) -> Projector:
        """Return a copy of ``projector`` with the per-window state restored."""
        new = copy.copy(projector)
        new.losses, new.optimizer, new.best_loss = pristine
        new.t_offset = scimba.xp.asarray(t_start)
        if next_ic is not None:
            new.ic_args, new.ic_vals = next_ic
        return new

    def _make_ic_block(
        self,
        key: scimba.xp.ndarray,
        local_sampler: TensorizedSampler,
        n_ic: int,
        t_val: float,
        f_ic: Callable,
    ) -> tuple:
        # IC points drawn once per window at absolute time `t_val`, outside
        # any graph.
        key, samples = local_sampler.in_sample(key, n_ic)
        block = next(iter(samples.values()))
        t_idx = self._t_idx
        space_args = block[:t_idx] + block[t_idx + 1 :]
        args = (
            block[:t_idx]
            + (scimba.xp.full_like(block[t_idx], t_val),)
            + block[t_idx + 1 :]
        )
        values = scimba.vmap(f_ic)(*space_args)
        return key, args, values
