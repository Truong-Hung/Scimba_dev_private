"""Input embeddings for MLPs, built by :func:`embedding_factory` from a name."""

from abc import abstractmethod

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, ValueEquality, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class AbstractEmbedding(ScimbaPytree):
    """Abstract class for embeddings."""

    in_size: int
    out_size: int

    @abstractmethod
    def __call__(
        self, x: NDARRAY_TYPE, original_x: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """Evaluate the embedding."""


def get_axes(
    axes: tuple[int, ...] | None, in_size: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split the input axes into embedded and non-embedded ones.

    Args:
        axes: The axes to embed, or None for all of them.
        in_size: The total number of input dimensions.

    Returns:
        The embedded axes and the remaining axes.
    """
    embedded_axes = axes if axes is not None else tuple(range(in_size))

    all_idx = set(range(in_size))
    non_embedded_axes = tuple(sorted(list(all_idx - set(embedded_axes))))

    return embedded_axes, non_embedded_axes


def embedding_factory(
    key: KEY_TYPE,
    embedding_type: tuple[str, ...] | str | None,
    in_size: int,
    **kwargs,
) -> AbstractEmbedding:
    """Build an embedding from its name; a tuple of names composes them.

    Args:
        key: A JAX random key for the embedding parameters.
        embedding_type: The embedding name(s), or None for the identity.
        in_size: The input dimension.
        **kwargs: Keyword arguments including:
            * embedding_axes (tuple[int, ...]): axes to embed, None for all.
            * periods (scimba.xp.ndarray): ``(in_size,)`` periods ("periodic").
            * n_periodic_features (int): features per axis, default 1 ("periodic").
            * n_fourier_features (int): number of features ("fourier").
            * fourier_features_std (float): std of the frequencies ("fourier").
            * fourier_features_learnable (bool): train the frequencies, default
              False ("fourier").
            * domain_bounds: ``(in_size, 2)`` bounds ("neumann_square", "box").

    Returns:
        The embedding module.

    Raises:
        ValueError: unsupported embedding type or missing arguments in **kwargs.
    """
    # Handle the "Identity" / None case
    if embedding_type is None:
        return IdentityEmbedding(in_size)

    # Handle the "Composition" / Tuple case
    if isinstance(embedding_type, (list, tuple)):
        n_embeddings = len(embedding_type)
        keys = scimba.random.split(key, num=n_embeddings)
        embeddings = [
            embedding_factory(k, t, in_size, **kwargs)
            for k, t in zip(keys, embedding_type)
        ]
        return ComposedEmbedding(*embeddings)

    # Handle individual string types
    match embedding_type:
        case "fourier":
            if "n_fourier_features" not in kwargs:
                msg = "n_fourier_features must be specified for fourier embedding"
                raise ValueError(msg)

            return FourierEmbedding(
                key,
                in_size,
                kwargs["n_fourier_features"],
                kwargs.get("fourier_features_std", 1.0),
                kwargs.get("embedding_axes"),
                learnable=kwargs.get("fourier_features_learnable", False),
            )

        case "periodic":
            if "periods" not in kwargs:
                raise ValueError("periods must be specified for periodic embedding")

            return PeriodicEmbedding(
                key,
                in_size,
                kwargs["periods"],
                kwargs.get("embedding_axes"),
                kwargs.get("n_periodic_features"),
            )

        case "neumann_square":
            if "domain_bounds" not in kwargs:
                msg = "domain_bounds must be specified for neumann_square embedding"
                raise ValueError(msg)

            return NeumannEmbeddingOnSquare(
                key,
                in_size,
                kwargs["domain_bounds"],
                kwargs.get("embedding_axes"),
            )

        case "box":
            if "domain_bounds" not in kwargs:
                raise ValueError("domain_bounds must be specified for box embedding")

            return BoxEmbedding(
                key,
                in_size,
                kwargs["domain_bounds"],
                kwargs.get("embedding_axes"),
            )

        case _:
            raise ValueError(f"Unsupported embedding type: {embedding_type}")


class IdentityEmbedding(ValueEquality, AbstractEmbedding):
    """An identity embedding that returns the input unchanged.

    Args:
        in_size: the input size.
    """

    def __init__(self, in_size: int):
        self.in_size = in_size
        self.out_size = in_size

    def __call__(
        self, x: NDARRAY_TYPE, original_x: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """Return the input unchanged."""
        return x


class ComposedEmbedding(AbstractEmbedding):
    """Embeddings applied in sequence (e.g. periodic, then Fourier features).

    Args:
        *args: The embeddings to apply.
    """

    def __init__(self, *args: AbstractEmbedding):
        self.modules = tuple(args)

        self.in_size = self.modules[0].in_size

        # evaluate the model on a dummy input to determine the output size
        x = scimba.xp.zeros((self.in_size,))
        y = self(x)
        self.out_size = y.shape[-1]

    def __call__(
        self, x: NDARRAY_TYPE, original_x: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """Apply the composition of two embeddings."""
        original_x = x.copy()
        for module in self.modules:
            x = module(x, original_x)
        return x


class PeriodicEmbedding(ValueEquality, AbstractEmbedding):
    """Periodic embedding: periodic axes replaced by cosines and sines.

    Args:
        key: A JAX random key.
        in_size: The input dimension of the embedding.
        periods: The period of each periodic axis.
        axes: The periodic axes, None for all.
        n_periodic_features: Harmonics per periodic axis, default 1.
    """

    def __init__(
        self,
        key: KEY_TYPE,
        in_size: int,
        periods: NDARRAY_TYPE,
        axes: tuple[int, ...] | None = None,
        n_periodic_features: int | None = None,
    ):
        self.in_size = in_size

        self.n_features = n_periodic_features if n_periodic_features is not None else 1

        self.periodic_axes, self.non_periodic_axes = get_axes(axes, in_size)

        n_periodic = len(self.periodic_axes)
        self.out_size = 2 * n_periodic * self.n_features + (in_size - n_periodic)

        self.periods = periods

        message = "there must be as many periods as periodic axes"
        assert len(self.periods) == n_periodic, message

    def __call__(
        self, x: NDARRAY_TYPE, original_x: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """Apply the periodic embedding to the input."""
        periodic_axes = scimba.xp.array(self.periodic_axes, dtype=scimba.xp.int32)
        non_periodic_axes = scimba.xp.array(
            self.non_periodic_axes, dtype=scimba.xp.int32
        )
        periods = scimba.xp.array(self.periods)

        # 1. Extract parts using the pre-computed static indices
        x_periodic = x[..., periodic_axes]
        x_non_periodic = x[..., non_periodic_axes]

        # 2. Compute Embedding: x / periods in [0, 1], times 2 pi covers the circle
        arg = 2 * scimba.xp.pi * x_periodic / periods

        # Using both cos and sin allows the NN to learn any phase/amplitude
        cos_feat = scimba.xp.concatenate(
            [scimba.xp.cos(i * arg) for i in range(1, self.n_features + 1)], axis=-1
        )
        sin_feat = scimba.xp.concatenate(
            [scimba.xp.sin(i * arg) for i in range(1, self.n_features + 1)], axis=-1
        )

        # 3. Concatenate: [non_periodic, cos, sin]
        return scimba.xp.concatenate([x_non_periodic, cos_feat, sin_feat], axis=-1)


class FourierEmbedding(AbstractEmbedding):
    """Fourier features: the input followed by sines and cosines of random frequencies.

    Args:
        key: A JAX random key for the frequencies.
        in_size: The input dimension of the embedding.
        n_features: Number of features; the output size is ``in_size + 2 n_features``.
        std: Standard deviation of the normal law of the frequencies.
        axes: The axes fed to the features, None for all.
        learnable: Whether the optimiser moves the frequencies (default frozen).
    """

    # frequencies_sin: scimba.xp.ndarray  # shape = (in_size, n_features)
    # frequencies_cos: scimba.xp.ndarray  # shape = (in_size, n_features)

    def __init__(
        self,
        key: KEY_TYPE,
        in_size: int,
        n_features: int,
        std: float,
        axes: tuple[int, ...] | None = None,
        learnable: bool = False,
    ):
        self.in_size = in_size
        self.out_size = in_size + 2 * n_features

        self.fourier_axes, self.non_fourier_axes = get_axes(axes, in_size)

        n_fourier_axes = len(self.fourier_axes)
        msg = "At least one axis must be transformed by the Fourier embedding"
        assert n_fourier_axes > 0, msg
        msg = "There cannot be more Fourier axes than input dimensions"
        assert n_fourier_axes <= in_size, msg

        keys = scimba.random.split(key, num=2)

        self.frequencies_sin = (
            scimba.random.normal(keys[0], shape=(n_fourier_axes, n_features)) * std
        )
        self.frequencies_cos = (
            scimba.random.normal(keys[1], shape=(n_fourier_axes, n_features)) * std
        )
        # A role fixed by a constructor argument: the per-instance field form.
        trainable(self, learnable, field="frequencies_sin")
        trainable(self, learnable, field="frequencies_cos")

    def __call__(
        self, x: NDARRAY_TYPE, original_x: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """Apply the Fourier embedding to the input."""
        if original_x is None:
            original_x = x

        # Compute the sine and cosine components
        x_fourier = original_x[..., self.fourier_axes]
        sin_features = scimba.xp.sin(
            2 * scimba.xp.pi * x_fourier @ self.frequencies_sin
        )
        cos_features = scimba.xp.cos(
            2 * scimba.xp.pi * x_fourier @ self.frequencies_cos
        )

        # Concatenate the original input with the Fourier features
        return scimba.xp.concatenate([x, sin_features, cos_features], axis=-1)


class NeumannEmbeddingOnSquare(AbstractEmbedding):
    """Embedding that enforces a zero normal derivative on a box.

    Each axis is rescaled to ``[0, 1]`` and mapped by ``phi(x) = 3x^2 - 2x^3``.

    Args:
        key: A JAX random key (unused).
        in_size: The input dimension of the embedding.
        domain_bounds: ``(in_size, 2)`` lower and upper bounds of the box.
        axes: The axes to embed, None for all.
    """

    @staticmethod
    def default_phi(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``3x^2 - 2x^3``: maps [0, 1] onto itself with zero slope at both ends.

        Args:
            x: The input to the embedding, of shape (in_size,).

        Returns:
            The output of the embedding, of shape (in_size,).
        """
        return 3 * x**2 - 2 * x**3

    def __init__(
        self,
        key: KEY_TYPE,
        in_size: int,
        domain_bounds: tuple[tuple[float, float], ...],
        axes: tuple[int, ...] | None = None,
    ):
        self.in_size = in_size
        self.out_size = in_size

        self.phi = self.default_phi
        self.domain_bounds = domain_bounds

        self.neumann_axes, self.non_neumann_axes = get_axes(axes, in_size)

        assert all(0 <= ax < in_size for ax in self.neumann_axes), (
            "neumann_axes must be valid input dimensions"
        )
        msg = "domain_bounds must have one entry per neumann axis"
        assert len(domain_bounds) == len(self.neumann_axes), msg

    def __call__(
        self, x: NDARRAY_TYPE, original_x: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """Apply the Neumann embedding to the input."""
        bounds = scimba.xp.array(self.domain_bounds)
        x_min, x_max = bounds[:, 0], bounds[:, 1]

        neumann_axes = scimba.xp.array(self.neumann_axes, dtype=scimba.xp.int32)
        non_neumann_axes = scimba.xp.array(self.non_neumann_axes, dtype=scimba.xp.int32)

        x_neumann = x[..., neumann_axes]
        x_non_neumann = x[..., non_neumann_axes]

        rescaled_x = (x_neumann - x_min) / (x_max - x_min)
        rescaled_x = x_min + (x_max - x_min) * self.phi(rescaled_x)

        return scimba.xp.concatenate([x_non_neumann, rescaled_x], axis=-1)


class BoxEmbedding(ValueEquality, AbstractEmbedding):
    """Affine rescaling of a box onto ``[-1, 1]`` along the selected axes.

    ``e(x)_a = (2 x_a - (lo_a + hi_a)) / (hi_a - lo_a)`` on the embedded axes,
    the other axes unchanged and in place. For a domain far from the unit
    box (a vessel of length 12), the first ``tanh`` layer then sees inputs of
    order one at initialisation.

    Args:
        key: A JAX random key (unused).
        in_size: The input dimension of the embedding.
        domain_bounds: ``(n_axes, 2)`` lower and upper bounds, one row per
            embedded axis.
        axes: The axes to embed, None for all.

    Raises:
        ValueError: if the bounds do not match the axes or an interval is empty.
    """

    def __init__(
        self,
        key: KEY_TYPE,
        in_size: int,
        domain_bounds: tuple[tuple[float, float], ...],
        axes: tuple[int, ...] | None = None,
    ):
        self.in_size = in_size
        self.out_size = in_size
        embedded, _ = get_axes(axes, in_size)
        bounds = [(float(lo), float(hi)) for lo, hi in domain_bounds]
        if len(bounds) != len(embedded):
            raise ValueError("domain_bounds must have one row per embedded axis")
        if any(hi <= lo for lo, hi in bounds):
            raise ValueError(f"empty interval in domain_bounds {bounds}")
        centre = [0.0] * in_size
        half = [1.0] * in_size
        for axis, (lo, hi) in zip(embedded, bounds):
            centre[axis], half[axis] = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self.centre, self.half_width = tuple(centre), tuple(half)

    def __call__(
        self, x: NDARRAY_TYPE, original_x: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """Rescale the embedded axes onto ``[-1, 1]``."""
        centre = scimba.xp.asarray(self.centre, dtype=x.dtype)
        half = scimba.xp.asarray(self.half_width, dtype=x.dtype)
        return (x - centre) / half
