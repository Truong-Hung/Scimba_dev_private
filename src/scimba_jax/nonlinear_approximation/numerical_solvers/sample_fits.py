"""Fits of a trainable space to samples, by the space's own optimiser.

- :class:`Trainer`: the training settings shared by the fits.
- :func:`fit_values`: the weighted least squares of values on any trainable
  space, ``sum_p vol_p (u(z_p) - y_p)^2``, with an optional smoothness penalty
  ``eps sum_q omega_q |D^m u(z_q)|^2``, trained by ``train_pytree`` (one
  compiled scan, the best epoch kept).
- :func:`project_values`: the network's own L2 projection of samples by a
  ``Projector`` on a ``CollocDataResidual`` (ENG by default).

Both start from the given space (a warm start). They are generic: the learned
closures of the FEM examples use them.
"""

from __future__ import annotations

from typing import Any, Sequence

import scimba
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    ScimbaLBfgs,
    train_pytree,
)
from scimba_jax.utils.model_type import state_vars
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class Trainer(ScimbaPytree):
    """The training settings of a trainable fit.

    Args:
        n_epochs: optimisation steps of a fit that starts from scratch (the
            user's initial space).
        n_warm: steps of a fit that starts from a previous fit (a warm
            start); ``n_epochs`` when None.
        optimizer_class: the rule; None for the fit's own default (L-BFGS,
            ENG for a trajectory regression, which is a projection).
        **optimizer_kwargs: its settings.
    """

    def __init__(
        self,
        n_epochs: int = 200,
        n_warm: int | None = None,
        optimizer_class: type | str | None = None,
        **optimizer_kwargs: Any,
    ):
        self.n_epochs = int(n_epochs)
        self.n_warm = self.n_epochs if n_warm is None else int(n_warm)
        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = tuple(sorted(optimizer_kwargs.items()))

    def epochs(self, warm: bool) -> int:
        """The number of steps of a fit.

        Args:
            warm: whether the fit starts from a previous fit.

        Returns:
            ``n_warm`` or ``n_epochs``.
        """
        return self.n_warm if warm else self.n_epochs

    def train(self, problem: Any, params: Any, data: tuple, warm: bool) -> Any:
        """``train_pytree`` with these settings.

        Args:
            problem: the loss, ``loss(params, *data)``.
            params: the starting point.
            data: the data.
            warm: whether ``params`` is a previous fit.

        Returns:
            The best parameters.
        """
        best, _, _ = train_pytree(
            problem,
            params,
            data,
            self.epochs(warm),
            ScimbaLBfgs if self.optimizer_class is None else self.optimizer_class,
            self.optimizer_kwargs,
        )
        return best

    def dict(self) -> dict:
        """The settings as keyword arguments of a space's own fit."""
        return dict(optimizer_class=self.optimizer_class, **dict(self.optimizer_kwargs))


def _inputs(
    space: Any, sizes: Sequence[int], z: NDARRAY_TYPE
) -> tuple[NDARRAY_TYPE, ...]:
    """The inputs of a space at ONE point of the variables concatenated.

    A space whose plain variables are the distribution's gets them one by
    one; a space with a single plain variable of the total size gets the
    point (a merged phase-space point). ``mu`` (or any extra) of size 0 is
    filled in; ``dofsl`` is appended by the space itself.

    Args:
        space: the space.
        sizes: the sizes of the variables, in order.
        z: ``(d,)``.

    Returns:
        The inputs in the space's ``model_type`` order.

    Raises:
        ValueError: for an input of non-zero size that is not a variable.
    """
    names = list(state_vars(space.model_type))
    parts = {}
    if len(names) == 1 and space.dims.get(names[0]) == sum(sizes):
        parts[names[0]] = z
    else:
        lo = 0
        for name, size in zip(names, sizes):
            parts[name] = z[lo : lo + size]
            lo += size
    args = []
    for name in space.model_type.split("_"):
        if name in parts:
            args.append(parts[name])
        elif name == "dofsl":
            continue
        elif space.dims.get(name, 0) == 0:
            args.append(scimba.xp.zeros((0,)))
        else:
            raise ValueError(
                f"the fitted space needs {name!r} (dim {space.dims[name]}), which "
                "the samples do not give"
            )
    return tuple(args)


def _value(space: Any, sizes: Sequence[int], z: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """The first output of a space at one point.

    Args:
        space: the space.
        sizes: the variables' sizes.
        z: ``(d,)``.

    Returns:
        A scalar.
    """
    return space.evaluate_pointwise(*_inputs(space, sizes, z))[0]


class _ValueLoss(ScimbaPytree):
    """The weighted least squares of values plus a smoothness penalty.

    ``sum_p vol_p (u(z_p) - y_p)^2 / sum vol + eps sum_q omega_q |D^m u|^2 /
    sum omega``.

    ``D^m u`` is the tensor of the ``m``-th derivatives of the first output in
    the point (``m = 0``: no penalty), by forward-mode autodiff, so the penalty
    works on any space differentiable in the point.

    Args:
        sizes: the variables' sizes.
        penalty: ``eps``.
        order: ``m``.
    """

    def __init__(self, sizes: Sequence[int], penalty: float, order: int):
        self.sizes = tuple(int(s) for s in sizes)
        self.penalty = scimba.xp.asarray(penalty, float)
        self.order = int(order)

    def loss(
        self,
        space: Any,
        z: NDARRAY_TYPE,
        y: NDARRAY_TYPE,
        vol: NDARRAY_TYPE,
        zq: NDARRAY_TYPE,
        wq: NDARRAY_TYPE,
    ) -> NDARRAY_TYPE:
        """The loss.

        Args:
            space: the space being trained.
            z: ``(n, d)``, the data points.
            y: ``(n,)``, the data.
            vol: ``(n,)``, their quadrature weights.
            zq: ``(nq, d)``, the penalty's points.
            wq: ``(nq,)``, their weights.

        Returns:
            A scalar.
        """
        sizes = self.sizes

        def u(point: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return _value(space, sizes, point)

        r = scimba.vmap(u)(z) - y
        loss = scimba.xp.sum(vol * r * r) / scimba.xp.sum(vol)
        if self.order == 0:
            return loss
        d = u
        for _ in range(self.order):
            d = scimba.jacfwd(d)
        dd = scimba.vmap(lambda p: scimba.xp.sum(d(p) ** 2))(zq)
        return loss + self.penalty * scimba.xp.sum(wq * dd) / scimba.xp.sum(wq)


def fit_values(
    space: Any,
    sizes: Sequence[int],
    points: NDARRAY_TYPE,
    values: NDARRAY_TYPE,
    volumes: NDARRAY_TYPE,
    trainer: Trainer,
    warm: bool = False,
    penalty: float = 0.0,
    order: int = 0,
    penalty_points: tuple | None = None,
) -> Any:
    """The weighted least squares of values on a trainable space.

    ``sum_p vol_p (u(z_p) - y_p)^2`` (the samples the quadrature of the L2
    error, a discrete least squares)
    plus ``eps sum_q omega_q |D^m u(z_q)|^2`` (``penalty_points = (z_q,
    omega_q)``; the samples and their volumes when None). The space starts
    from its own parameters (a warm start when it is the previous fit).

    Args:
        space: the space (its declared parameters are trained).
        sizes: the variables' sizes.
        points: ``(n, d)``.
        values: ``(n, 1)`` or ``(n,)``.
        volumes: ``(n, 1)`` or ``(n,)``.
        trainer: the settings.
        warm: whether ``space`` is a previous fit (``n_warm`` steps).
        penalty: ``eps``.
        order: ``m``.
        penalty_points: ``(z_q, omega_q)`` or None.

    Returns:
        The trained space.
    """
    n = points.shape[0]
    y = scimba.xp.reshape(values, (n,))
    vol = scimba.xp.reshape(volumes, (n,))
    zq, wq = (points, vol) if penalty_points is None else penalty_points
    problem = _ValueLoss(sizes, penalty, order if penalty else 0)
    data = (points, y, vol, scimba.xp.asarray(zq), scimba.xp.reshape(wq, (-1,)))
    return trainer.train(problem, space, data, warm)


def project_values(
    space: Any,
    sizes: Sequence[int],
    points: NDARRAY_TYPE,
    values: NDARRAY_TYPE,
    trainer: Trainer,
) -> Any:
    """The network's own L2 projection of samples, ``u(z_p) = y_p``, by a ``Projector``.

    The rule of the reconstruction: a fit calls the space's own projection
    (``sample_projector`` for FE / DG variables); for an approximation space
    (a network) it is a ``Projector`` on a ``CollocDataResidual`` of the
    samples, as the density-flow regression (``densityflow_subflows.
    _project_sub_flow``), natural gradient (ENG) by default. The Monte-Carlo
    mean of the squared residual over the samples: the samples' volumes are
    not weights here. Starts from ``space`` (a warm start).

    Args:
        space: the approximation space (its declared parameters are trained).
        sizes: the sizes of the variables, in order.
        points: ``(n, d)``, the variables concatenated.
        values: ``(n, 1)`` or ``(n,)``.
        trainer: ``n_epochs`` steps; ``optimizer_class`` (None: ``"ENG"``) and
            its settings go to the ``Projector``.

    Returns:
        The projected space.
    """
    from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_subflows import (  # noqa: E501
        optimizer_name,
    )
    from scimba_jax.nonlinear_approximation.integration.data_sampler import (
        DataSampler,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        TensorizedSampler,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (  # noqa: E501
        UniformParametricSampler,
    )
    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )
    from scimba_jax.physical_models.abstract_physical_model import (
        AbstractPhysicalModel,
    )
    from scimba_jax.physical_models.data_residuals import CollocDataResidual

    xp = scimba.xp
    n = points.shape[0]
    model_type = space.model_type
    names = list(state_vars(model_type))
    parts = {}
    if len(names) == 1 and space.dims.get(names[0]) == sum(sizes):
        parts[names[0]] = points  # a merged phase-space point
    else:
        lo = 0
        for name, size in zip(names, sizes):
            parts[name] = points[:, lo : lo + size]
            lo += size
    inputs = [name for name in model_type.split("_") if name != "dofsl"]
    args = tuple(
        parts[name] if name in parts else xp.zeros((n, space.dims.get(name, 0)))
        for name in inputs
    )
    data = (*args, xp.reshape(values, (n, 1)))
    pde = AbstractPhysicalModel(time_domain=(0.0, 1.0))
    pde.add_data_residual(
        "data", CollocDataResidual(1, model_type, data=data, batchable_args=True)
    )
    sampler = TensorizedSampler(
        [UniformParametricSampler([(0.0, 1.0)] * space.dims.get(name, 0))
         for name in inputs],
        model_type=model_type,
        bc=False,
        ic=False,
        domain_vars=[],
        data_samplers={"data": DataSampler(data)},
    )  # fmt: skip
    projector = Projector(
        pde,
        space,
        sampler,
        optimizer=optimizer_name(trainer.optimizer_class),
        **dict(trainer.optimizer_kwargs),
    )
    _, projector = projector.project_scan(
        scimba.random.key(0),
        space,
        trainer.n_epochs,
        n_colloc=0,
        n_bc_colloc=0,
        n_ic_colloc=0,
        n_dl_colloc=n,
        resample=False,
    )
    return projector.space
