"""Training of the coders of a trial manifold (phase L), through the ``Projector``.

The networks of a manifold (the decoder ``phi``, the encoder ``E``, a
sampled decoder ``phi_s``, a ``GaussianEncoder``) are fitted as the learned
propagators of phase T3: data residuals of an ``AbstractPhysicalModel`` on an
approximation space, :class:`CoderSpace`, trained by the ``Projector`` (ENG by
default) with :func:`~scimba_jax.rom.learned_dynamics.project_learned`. No
loop is written here.

The losses (one variable of :class:`CoderSpace` each, inputs ``(u, z)``):

- ``"reconstruction"``: ``D(E(x)) - x`` with ``x`` what the encoder reads
  (:func:`encoder_input`: the POD coefficients ``B^T X u`` of a manifold
  with modes, the DOFs without, the sampled closure values of a
  ``SampledManifold``) and ``D`` the decoder side (:func:`decoder_output`:
  ``phi``, ``free * phi`` or ``phi_s``). With modes ``B`` ``X``-orthonormal it
  is the ``X``-norm of the decoded error. A ``GaussianEncoder`` decodes a
  draw ``m(x) + s(x) eps``, ``eps`` given in the data (``z``).
- ``"decoder"``: ``D(z) - y`` on given latent codes (a teacher's targets,
  :func:`~scimba_jax.rom.manifold.sampled.teacher_targets`).
- ``"kl"``: ``sqrt(beta / 2) [m; g(log s^2)]`` whose squared norm is ``beta``
  times the Kullback-Leibler divergence of a ``GaussianEncoder``.

Plan: ``notes/rom_time_and_manifold_plan.md`` ("L design"); reasons in
``rom/notes/training_l.md``.
"""

from __future__ import annotations

from typing import Any, Sequence

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
    default_post_processing,
    default_pre_processing,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.rom.learned_dynamics import data_projector
from scimba_jax.rom.manifold.sampled import SampledManifold
from scimba_jax.rom.manifold.stochastic import GaussianEncoder

__all__ = [
    "CODER_LOSSES",
    "CoderSpace",
    "coder_data",
    "coder_projector",
    "decoder_output",
    "encoder_input",
]

#: The losses of the coders (data residual labels).
CODER_LOSSES = ("reconstruction", "decoder", "kl")


def encoder_input(manifold: Any, u: Any) -> Any:
    """What the encoder reads of a homogeneous state ``u``.

    Args:
        manifold: A ``FeatureManifold`` or a ``SampledManifold``.
        u: ``(N,)``, ``u - lifting``.

    Returns:
        ``B^T X u`` (stored modes), ``P_s u`` (sampled) or ``u`` (no modes).
    """
    if isinstance(manifold, SampledManifold):
        return manifold.sample.restrict(u)
    if manifold.has_stored_modes:
        return manifold.basis.coefficients(u)
    return u


def decoder_output(manifold: Any, z: Any) -> Any:
    """The decoder side compared with :func:`encoder_input`.

    Args:
        manifold: A ``FeatureManifold`` or a ``SampledManifold``.
        z: ``(r,)``.

    Returns:
        ``phi(z)`` (stored modes), ``phi_s(z)`` (sampled) or ``decode(z)``.
    """
    if isinstance(manifold, SampledManifold):
        return manifold.phi_s(z)
    if manifold.has_stored_modes:
        return manifold.features(z)
    return manifold.decode(z)


def _latent(manifold: Any, x: Any, eps: Any) -> Any:
    """``E(x)``, or the draw ``m(x) + s(x) eps`` of a ``GaussianEncoder``."""
    encoder = manifold.encoder
    if isinstance(encoder, GaussianEncoder):
        return encoder.mean(x) + scimba.xp.exp(0.5 * encoder.log_variance(x)) * eps
    return encoder(x)


def _signed_root(v: Any) -> Any:
    """``sign(v) sqrt(e^v - 1 - v)``, smooth at 0 (``v sqrt(q)``, ``q`` by series)."""
    small = scimba.xp.abs(v) < 1e-3
    safe = scimba.xp.where(small, 1.0, v)
    q = scimba.xp.where(
        small,
        0.5 + v / 6.0 + v * v / 24.0,
        (scimba.xp.exp(safe) - 1.0 - safe) / (safe * safe),
    )
    return v * scimba.xp.sqrt(q)


def _states(snapshots: Any, stride: int) -> Any:
    """``(S, N)`` homogeneous states of time snapshots, snapshots or an array."""
    if hasattr(snapshots, "pooled_states"):
        return snapshots.pooled_states(stride)[0]
    if hasattr(snapshots, "values"):
        return scimba.xp.asarray(snapshots.values).T[::stride]
    return scimba.xp.asarray(snapshots)[::stride]


@scimba.jit
def _inputs(manifold: Any, states: Any) -> Any:
    return scimba.vmap(lambda u: encoder_input(manifold, u))(states)


def _check(manifold: Any, losses: Sequence[str]) -> None:
    for label in losses:
        if label not in CODER_LOSSES:
            raise ValueError(f"loss {label!r}: pick among {CODER_LOSSES}")
    if len(set(losses)) != len(losses):
        raise ValueError(f"losses={tuple(losses)}: each label once")
    if ("reconstruction" in losses or "kl" in losses) and manifold.encoder is None:
        raise ValueError(
            "the reconstruction and KL losses train an encoder: give the manifold "
            "encoder= (a network; the exact linear encoder has nothing to learn)"
        )
    if "kl" in losses and not isinstance(manifold.encoder, GaussianEncoder):
        raise ValueError("the 'kl' loss needs encoder=GaussianEncoder(...)")


class CoderSpace(AbstractApproxSpace):
    """The coders of a manifold as an approximation space: one variable per loss.

    Inputs ``(u, z)`` (``model_type="u_z"``): ``u`` the encoder's input, ``z``
    a latent code (``"decoder"``) or the noise ``eps`` of a ``GaussianEncoder``
    (``"reconstruction"``; unused otherwise). The manifold's declared leaves
    are trained (its networks; POD modes declare nothing).

    Args:
        manifold: A ``FeatureManifold`` (encoder given) or a ``SampledManifold``.
        losses: Labels among :data:`CODER_LOSSES`.
        beta: The weight of the KL term.

    Raises:
        ValueError: On an unknown loss, no encoder, ``"kl"`` without a
            ``GaussianEncoder``, or a decoder whose output is not the encoder's
            input (stored modes: ``phi`` must give the ``n`` coefficients).
    """

    losses: tuple
    beta: float

    def __init__(
        self,
        manifold: Any,
        losses: Sequence[str] = ("reconstruction",),
        beta: float = 1.0,
    ):
        _check(manifold, losses)
        self.losses = tuple(losses)
        self.beta = float(beta)
        r = int(manifold.n_reduced)
        n_in = _input_size(manifold)
        n_out = _output_size(manifold)
        if "reconstruction" in self.losses and n_in != n_out:
            raise ValueError(
                f"the decoder gives {n_out} values for {n_in} encoder inputs: "
                "with modes, phi maps z to the n coefficients of B"
            )
        sizes = {"reconstruction": n_in, "decoder": n_out, "kl": 2 * r}
        n = len(self.losses)
        super().__init__(
            {"u": n_in, "z": r},
            "u_z",
            [manifold],
            ["vec"] * n,
            [sizes[label] for label in self.losses],
            [default_pre_processing] * n,
            [default_post_processing] * n,
        )

    def compute_ndof(self) -> int:
        """The trainable reals of the manifold.

        Returns:
            The size of its declared trainable leaves.
        """
        return n_trainable(self.models[0]) if self.models else 0

    def _value(self, label: str, manifold: Any, u: Any, z: Any) -> Any:
        if label == "reconstruction":
            return decoder_output(manifold, _latent(manifold, u, z))
        if label == "decoder":
            return decoder_output(manifold, z)
        encoder = manifold.encoder
        scale = scimba.xp.sqrt(0.5 * self.beta)
        return scale * scimba.xp.concatenate(
            [encoder.mean(u), _signed_root(encoder.log_variance(u))]
        )

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """One ``ParamVecFunction`` of ``(u, z)`` per loss.

        Returns:
            The variables, in the order of ``losses``.
        """
        out = []
        for label, size in zip(self.losses, self.size_models):

            def fn(space, u, z, _label=label):
                return space._value(_label, space.models[0], u, z)

            out.append(ParamVecFunction(size, self.dims, fn, self.model_type))
        return tuple(out)

    def learned_model(self) -> Any:
        """The (trained) manifold.

        Returns:
            ``models[0]``.
        """
        return self.models[0]


def _input_size(manifold: Any) -> int:
    if isinstance(manifold, SampledManifold):
        return int(manifold.sample.n_closure)
    if manifold.has_stored_modes:
        return int(manifold.basis.n_reduced)
    return int(manifold.n)


def _output_size(manifold: Any) -> int:
    if isinstance(manifold, SampledManifold):
        return int(manifold.sample.n_closure)
    return int(manifold.n_features)


def coder_data(
    manifold: Any,
    snapshots: Any = None,
    losses: Sequence[str] = ("reconstruction",),
    *,
    stride: int = 1,
    latent: Any = None,
    targets: Any = None,
    key: Any = None,
    n_draws: int = 1,
) -> dict:
    """The data of each coder loss.

    Args:
        manifold: The manifold to train.
        snapshots: ``TimeSnapshots``, ``Snapshots`` or an ``(S, N)`` array of
            homogeneous states (``"reconstruction"``, ``"kl"``).
        losses: Labels among :data:`CODER_LOSSES`.
        stride: Keep every ``stride``-th state.
        latent: ``(S, r)`` latent codes of ``"decoder"``.
        targets: ``(S, n_out)`` decoder targets of ``"decoder"``.
        key: The key of the noise of a ``GaussianEncoder`` (``key(0)`` if None).
        n_draws: Noise draws per state (``GaussianEncoder``).

    Returns:
        ``{label: (u (S, n_in), z (S, r), target (S, size))}``.

    Raises:
        ValueError: On a missing input of a loss.
    """
    _check(manifold, losses)
    r = int(manifold.n_reduced)
    n_in = _input_size(manifold)
    out = {}
    x = None
    if "reconstruction" in losses or "kl" in losses:
        if snapshots is None:
            raise ValueError("the reconstruction and KL losses read snapshots=")
        x = _inputs(manifold, _states(snapshots, stride))
    for label in losses:
        if label == "reconstruction":
            s = int(x.shape[0])
            if isinstance(manifold.encoder, GaussianEncoder):
                key = scimba.random.key(0) if key is None else key
                eps = scimba.random.normal(key, (int(n_draws) * s, r), dtype=x.dtype)
                xs = scimba.xp.tile(x, (int(n_draws), 1))
            else:
                eps, xs = scimba.xp.zeros((s, r), dtype=x.dtype), x
            out[label] = (xs, eps, xs)
        elif label == "kl":
            s = int(x.shape[0])
            out[label] = (x, scimba.xp.zeros((s, r)), scimba.xp.zeros((s, 2 * r)))
        else:
            if latent is None or targets is None:
                raise ValueError("the 'decoder' loss reads latent= and targets=")
            z = scimba.xp.asarray(latent)
            s = int(z.shape[0])
            out[label] = (scimba.xp.zeros((s, n_in)), z, scimba.xp.asarray(targets))
    return out


def coder_projector(
    manifold: Any,
    data: dict,
    beta: float = 1.0,
    optimizer: str = "ENG",
    **kwargs: Any,
) -> Any:
    """The ``Projector`` of the coder losses in ``data`` on :class:`CoderSpace`.

    Train with :func:`~scimba_jax.rom.learned_dynamics.project_learned` (one
    ``project_scan`` on all the data) and read the losses with
    :func:`~scimba_jax.rom.learned_dynamics.learned_losses`.

    Args:
        manifold: The starting manifold (not modified).
        data: :func:`coder_data`'s dict (its keys are the losses).
        beta: The weight of the KL term.
        optimizer: A ``Projector`` optimiser name (``"ENG"`` by default).
        **kwargs: Passed to the ``Projector``.

    Returns:
        The ``Projector`` (``.space`` is the :class:`CoderSpace`).
    """
    space = CoderSpace(manifold, tuple(data), beta)
    return data_projector(space, data, optimizer, **kwargs)
