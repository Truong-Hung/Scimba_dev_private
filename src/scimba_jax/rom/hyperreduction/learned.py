"""Learned hyper-reduction: a model of ``mu`` in place of an online sample (H1, H2).

- :class:`LearnedCoefficients` (the plan's H1): the coefficients
  ``theta(mu)``, ``eta(mu)`` of an :class:`OperatorEIM` given by a network
  of ``mu`` instead of the magic-point samples; online, no entity program
  at all (the network and the reduced terms only).
- :class:`LearnedQuadrature` (H2): the weights of an
  :class:`EmpiricalQuadrature` given by ``w_e(mu) = softplus(c_e +
  NN_e(mu))`` on the entities the NNLS selected (``c_e`` the inverse
  softplus of the NNLS weights: a zero network gives back the ECSW weights);
  linear and nonlinear models.

What is learned is exactly the model's declared trainable leaves (the
``trainable`` rule of the repository: a scimba ``MLP`` declares its weights,
everything else of the hyper-reduction is frozen). The fit is a data residual
trained by the ``Projector`` (SS-BFGS by default in both classes: ENG over-fits
the H1 coefficients; ``projector_fit`` alone defaults to ENG), the idiom of
the coders of phase
L: the hyper-reduction is the model of a :class:`FitSpace`, the data go through
``learned_dynamics.data_projector`` and ``project_learned``. Every learned value
is a child: new weights reuse the compiled solves.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
    default_post_processing,
    default_pre_processing,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
    n_trainable,
)
from scimba_jax.rom.hyperreduction.base import TrainingData
from scimba_jax.rom.hyperreduction.operator_eim import OperatorEIM
from scimba_jax.rom.hyperreduction.quadrature import EmpiricalQuadrature

__all__ = ["FitSpace", "LearnedCoefficients", "LearnedQuadrature", "projector_fit"]


# ----------------------------------------------------------------------------
# The fit: a data residual on the Projector
# ----------------------------------------------------------------------------

#: The default settings of the fits (``options=``).
FIT_OPTIONS: dict = {}


class FitSpace(AbstractApproxSpace):
    """A learned hyper-reduction as an approximation space: one variable, its fit.

    The variable is ``type(hyper).training_value(hyper, *inputs)`` (the inputs
    in the order of ``dims``), compared with the data's target by a data
    residual; the hyper-reduction's declared leaves (its network) are trained.

    Args:
        hyper: The hyper-reduction (the starting point).
        dims: ``{input name: size}``.
        size: The size of the value.
    """

    def __init__(self, hyper: Any, dims: dict, size: int):
        super().__init__(
            dict(dims),
            "_".join(dims),
            [hyper],
            ["vec"],
            [int(size)],
            [default_pre_processing],
            [default_post_processing],
        )

    def compute_ndof(self) -> int:
        """The trainable reals of the hyper-reduction.

        Returns:
            The size of its declared trainable leaves.
        """
        return n_trainable(self.models[0]) if self.models else 0

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """The one ``ParamVecFunction`` of the inputs.

        Returns:
            A one-tuple.
        """

        def fn(space, *inputs):
            hyper = space.models[0]
            return type(hyper).training_value(hyper, *inputs)

        return (ParamVecFunction(self.size_models[0], self.dims, fn, self.model_type),)

    def learned_model(self) -> Any:
        """The (trained) hyper-reduction.

        Returns:
            ``models[0]``.
        """
        return self.models[0]


def projector_fit(
    hyper: Any,
    dims: dict,
    data: tuple,
    n_epochs: int,
    optimizer: str = "ENG",
    **kwargs: Any,
) -> tuple:
    """Train the declared leaves of ``hyper`` on ``data`` by the ``Projector``.

    Args:
        hyper: A hyper-reduction whose class has ``training_value``.
        dims: ``{input name: size}``, the inputs of ``training_value``.
        data: ``(inputs..., targets)``, batched on the first axis.
        n_epochs: The optimiser's steps (0: nothing trained).
        optimizer: A ``Projector`` optimiser name.
        **kwargs: Passed to the ``Projector`` (the optimiser's settings).

    Returns:
        ``(trained hyper (the best epoch), loss history)``, the history starting
        with the loss of ``hyper``.
    """
    from scimba_jax.rom.learned_dynamics import (
        data_projector,
        learned_losses,
        project_learned,
    )

    if int(n_epochs) == 0:
        return hyper, ()
    space = FitSpace(hyper, dims, int(data[-1].shape[1]))
    projector = data_projector(space, {"fit": data}, optimizer, **kwargs)
    start = float(learned_losses(projector)["total"])
    hyper, projector = project_learned(projector, int(n_epochs))
    history = np.asarray(projector.losses.losses_history["total"])
    return hyper, (start,) + tuple(float(x) for x in history)


def _vector(mu: Any) -> Any:
    """``mu`` as a 1-D array (a scalar becomes ``(1,)``)."""
    mu = scimba.xp.asarray(mu)
    return mu.reshape(-1)


def _default_network(in_size: int, out_size: int, hidden: tuple, seed: int) -> Any:
    """An MLP whose last layer is zero: its output is 0 before the fit."""
    from scimba_jax.nonlinear_approximation.networks.mlp import MLP

    net = MLP(
        in_size,
        out_size,
        hidden_sizes=list(hidden),
        key=scimba.random.key(seed),
    )
    last = net.layers[-1]
    last.weight = scimba.xp.zeros_like(last.weight)
    if getattr(last, "bias", None) is not None:
        last.bias = scimba.xp.zeros_like(last.bias)
    return net


# ----------------------------------------------------------------------------
# H1: learned interpolation coefficients
# ----------------------------------------------------------------------------


@scimba.jit
def _sampled_coefficients(hyper: Any, problem: Any, mus: Any) -> tuple:
    """The magic-point coefficients of an ``OperatorEIM`` over ``mus``."""
    return scimba.vmap(lambda mu: OperatorEIM.coefficients(hyper, problem, mu))(mus)


class LearnedCoefficients(OperatorEIM):
    """An :class:`OperatorEIM` whose coefficients come from a network of ``mu``.

    The fit first builds the operator interpolation (the reduced terms, as
    :class:`OperatorEIM`), then trains the network on the interpolation
    coefficients at the training parameters (inputs scaled to ``[-1, 1]``,
    outputs centred and scaled). Online: ``theta = (1, NN_D(mu))``, ``eta =
    (1, NN_N(mu))``, no entity program.

    Args:
        model: A network ``(dim mu,) -> (terms,)`` whose trainable leaves are
            declared (a scimba ``MLP``), or None (an ``MLP`` with ``hidden``
            layers and a zero last layer, made by the fit).
        m: As :class:`OperatorEIM`.
        tol: As :class:`OperatorEIM`.
        hidden: Hidden sizes of the default network.
        n_iter: Epochs of the ``Projector`` fit.
        optimizer: The ``Projector`` optimiser (``"SS-BFGS"``: ENG over-fits
            these small regressions, notes ``nonlinear_rom.md``).
        seed: Seed of the default network.
        options: The optimiser's settings (``Projector`` keyword arguments).
    """

    def __init__(
        self,
        model: Any = None,
        m: Any = None,
        tol: float = 1e-14,
        hidden: tuple = (32, 32),
        n_iter: int = 1000,
        optimizer: str = "SS-BFGS",
        seed: int = 0,
        options: dict | None = None,
    ):
        super().__init__(m, tol, False)
        self.model = model
        self.hidden = tuple(hidden)
        self.n_iter = int(n_iter)
        self.optimizer = str(optimizer)
        self.seed = int(seed)
        self.options = dict(FIT_OPTIONS if options is None else options)
        self.mu_low = None
        self.mu_high = None
        self.out_mean = None
        self.out_scale = None
        self.n_theta = 0
        self.history = ()

    def _new(self) -> "LearnedCoefficients":
        """An unfitted copy with the same hyper-parameters.

        Returns:
            The copy.
        """
        return LearnedCoefficients(
            self.model,
            self.m,
            self.tol,
            self.hidden,
            self.n_iter,
            self.optimizer,
            self.seed,
            self.options,
        )

    def fit(self, data: TrainingData) -> "LearnedCoefficients":
        """The operator interpolation, then the network on its coefficients (eager).

        Args:
            data: The training data of a linear model.

        Returns:
            The fitted copy.
        """
        out = super().fit(data)
        theta, eta = _sampled_coefficients(out.online(), data.problem, data.mus)
        targets = scimba.xp.concatenate([theta[:, 1:], eta[:, 1:]], axis=1)
        mus = scimba.vmap(_vector)(data.mus)
        out.n_theta = int(theta.shape[1]) - 1
        low, high = scimba.xp.min(mus, axis=0), scimba.xp.max(mus, axis=0)
        out.mu_low = low
        out.mu_high = scimba.xp.where(high > low, high, low + 1.0)
        out.out_mean = scimba.xp.mean(targets, axis=0)
        spread = scimba.xp.std(targets, axis=0)
        out.out_scale = scimba.xp.where(spread > 0.0, spread, 1.0)
        if out.model is None:
            out.model = _default_network(
                int(mus.shape[1]), int(targets.shape[1]), self.hidden, self.seed
            )
        out, history = projector_fit(
            out,
            {"mu": int(mus.shape[1])},
            (mus, targets / out.out_scale),
            self.n_iter,
            self.optimizer,
            **self.options,
        )
        out.history = history
        return out

    def _outputs(self, mu: Any) -> Any:
        mu = _vector(mu)
        x = 2.0 * (mu - self.mu_low) / (self.mu_high - self.mu_low) - 1.0
        return self.out_mean + self.out_scale * self.model(x)

    @staticmethod
    def training_value(obj: "LearnedCoefficients", mu: Any) -> Any:
        """The network outputs at ``mu``, scaled (the target: the coefficients).

        Args:
            obj: The hyper-reduction.
            mu: ``(p,)``.

        Returns:
            ``(terms,)``.
        """
        return obj._outputs(mu) / obj.out_scale

    def coefficients(self, problem: Any, mu: Any) -> tuple:
        """``theta(mu)`` and ``eta(mu)`` from the network.

        Args:
            problem: The ``ParametricProblem`` (unused).
            mu: The parameter.

        Returns:
            ``((J,), (L,))``, the constant parts' 1 first.
        """
        y = self._outputs(mu)
        one = scimba.xp.ones((1,))
        return (
            scimba.xp.concatenate([one, y[: self.n_theta]]),
            scimba.xp.concatenate([one, y[self.n_theta :]]),
        )

    def n_entity_programs(self) -> int:
        """No entity program online.

        Returns:
            0.
        """
        return 0

    def report(self) -> dict:
        """The interpolation report and the fit.

        Returns:
            A dict.
        """
        out = super().report()
        out["hyper_reduction"] = "LearnedCoefficients"
        out["entity_programs"] = 0
        out["fit_loss"] = (self.history[0], min(self.history)) if self.history else None
        return out


# ----------------------------------------------------------------------------
# H2: learned quadrature weights
# ----------------------------------------------------------------------------


def _softplus(x: Any) -> Any:
    return scimba.xp.logaddexp(x, 0.0)


def _inverse_softplus(w: Any) -> Any:
    return scimba.xp.where(w > 30.0, w, scimba.xp.log(scimba.xp.expm1(w)))


class LearnedQuadrature(EmpiricalQuadrature):
    """An :class:`EmpiricalQuadrature` with weights ``w_e(mu) >= 0`` from a network.

    The NNLS selects the entities and gives the weights ``w_e``; then
    ``w_e(mu) = softplus(c_e + NN_e(mu))``, ``c_e = softplus^{-1}(w_e)``, the
    network trained on the same scaled entity contributions as the NNLS,
    sample by sample (training parameters, or the training states of a
    nonlinear model with their parameter). Same entities, maps and online
    path as the empirical quadrature: only the weights change.

    Args:
        model: A network ``(dim mu,) -> (n_sel,)`` whose trainable leaves are
            declared, or None (an ``MLP`` with ``hidden`` layers and a zero
            last layer, made by the fit: the ECSW weights at start).
        n_entities: As :class:`EmpiricalQuadrature`.
        tol: As :class:`EmpiricalQuadrature`.
        hidden: Hidden sizes of the default network.
        n_iter: Epochs of the ``Projector`` fit.
        optimizer: The ``Projector`` optimiser (``"SS-BFGS"``: ENG over-fits
            these small regressions, notes ``nonlinear_rom.md``).
        seed: Seed of the default network.
        options: The optimiser's settings (``Projector`` keyword arguments).
    """

    def __init__(
        self,
        model: Any = None,
        n_entities: int | None = None,
        tol: float = 1e-10,
        hidden: tuple = (32,),
        n_iter: int = 1000,
        optimizer: str = "SS-BFGS",
        seed: int = 0,
        options: dict | None = None,
    ):
        super().__init__(n_entities, tol)
        self.model = model
        self.hidden = tuple(hidden)
        self.n_iter = int(n_iter)
        self.optimizer = str(optimizer)
        self.seed = int(seed)
        self.options = dict(FIT_OPTIONS if options is None else options)
        self.offsets = None
        self.mu_low = None
        self.mu_high = None
        self.history = ()

    def _new(self) -> "LearnedQuadrature":
        """An unfitted copy with the same hyper-parameters.

        Returns:
            The copy.
        """
        return LearnedQuadrature(
            self.model,
            self.n_entities,
            self.tol,
            self.hidden,
            self.n_iter,
            self.optimizer,
            self.seed,
            self.options,
        )

    def fit(self, data: TrainingData) -> "LearnedQuadrature":
        """The NNLS selection, then the network on the scaled contributions (eager).

        Args:
            data: The training data (linear or nonlinear model).

        Returns:
            The fitted copy.
        """
        out = super().fit(data)
        sizes = [g.n for g in out.groups]
        starts = np.concatenate([[0], np.cumsum(sizes)])
        columns = np.concatenate(
            [x for x in self._scaled_columns(data)], axis=1
        )  # (S, P, E)
        targets = columns.sum(axis=2)
        selected = np.concatenate(
            [starts[g] + p for g, p in enumerate(out.entities)]
        ).astype(int)
        sample_mus = data.mus if data.linear else data.state_mus
        mus = scimba.vmap(_vector)(sample_mus)
        low, high = scimba.xp.min(mus, axis=0), scimba.xp.max(mus, axis=0)
        out.mu_low = low
        out.mu_high = scimba.xp.where(high > low, high, low + 1.0)
        out.offsets = _inverse_softplus(scimba.xp.concatenate(out.weights))
        n_sel = int(selected.size)
        if out.model is None:
            out.model = _default_network(
                int(mus.shape[1]), n_sel, self.hidden, self.seed
            )
        picked = columns[:, :, selected]  # (S, P, n_sel)
        out, history = projector_fit(
            out,
            {"mu": int(mus.shape[1]), "c": int(picked[0].size)},
            (
                mus,
                scimba.xp.asarray(picked.reshape(picked.shape[0], -1)),
                scimba.xp.asarray(targets),
            ),
            self.n_iter,
            self.optimizer,
            **self.options,
        )
        out.history = history
        return out

    def _flat_weights(self, mu: Any) -> Any:
        mu = _vector(mu)
        x = 2.0 * (mu - self.mu_low) / (self.mu_high - self.mu_low) - 1.0
        return _softplus(self.offsets + self.model(x))

    @staticmethod
    def training_value(obj: "LearnedQuadrature", mu: Any, columns: Any) -> Any:
        """``C_j w(mu_j)`` of one training sample (the target: ``b_j``).

        Args:
            obj: The hyper-reduction.
            mu: ``(p,)``.
            columns: ``(P n_sel,)``, the sample's scaled contributions ``C_j``.

        Returns:
            ``(P,)``.
        """
        weights = obj._flat_weights(mu)
        return columns.reshape(-1, weights.shape[0]) @ weights

    def entity_weights(self, mu: Any) -> tuple:
        """The learned weights of the sampled entities, per group.

        Args:
            mu: The parameter.

        Returns:
            One ``(n_sel,)`` array per group.
        """
        flat = self._flat_weights(mu)
        out, start = [], 0
        for picks in self.entities:
            out.append(flat[start : start + picks.size])
            start += picks.size
        return tuple(out)

    def report(self) -> dict:
        """The quadrature report and the fit.

        Returns:
            A dict.
        """
        out = super().report()
        out["hyper_reduction"] = "LearnedQuadrature"
        out["fit_loss"] = (self.history[0], min(self.history)) if self.history else None
        return out
