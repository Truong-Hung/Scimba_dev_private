"""An FNO whose decoder is a continuous series, so it carries a PDE residual.

Encoder: fields sampled on the grid, lifted by ``P``. Propagator: ``K - 1`` FNO
blocks, one transform and one spectral layer, so ``beta`` is a spectrum.
Decoder: the series at ``x``, the channel MLP, the projection ``Q``.
"""

from typing import Any, Callable, Sequence

import scimba
from scimba_jax.neural_operator.layers.channel_mlp import ChannelMLP
from scimba_jax.neural_operator.layers.continuous.spectral_synthesis import (
    ContinuousCosineAnalysis,
    ContinuousCosineSynthesis,
    ContinuousFourierAnalysis,
    ContinuousFourierSynthesis,
    ContinuousSineAnalysis,
    ContinuousSineSynthesis,
)
from scimba_jax.neural_operator.layers.grid_based.fno_block import (
    SPECTRAL_BASES,
    FNOBlock,
    truncated_mode_shape,
)
from scimba_jax.neural_operator.layers.grid_based.spectral_linear import SpectralLinear
from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.neural_operator.physic_no.grid_based.field_encoding import (
    count_encoded_fields,
    interior_rhs_callables,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

#: The continuous synthesis matching each key of ``SPECTRAL_BASES``.
CONTINUOUS_SYNTHESES = {
    "fourier": ContinuousFourierSynthesis,
    "cosine": ContinuousCosineSynthesis,
    "sine": ContinuousSineSynthesis,
}

#: The continuous analysis matching each synthesis (the paper's equation 12).
CONTINUOUS_ANALYSES = {
    "fourier": ContinuousFourierAnalysis,
    "cosine": ContinuousCosineAnalysis,
    "sine": ContinuousSineAnalysis,
}


class PhysicInformedFNO(AbstractPhysicNO):
    """An FNO read as a spectral expansion, evaluable at any point.

    Args:
        grid_data: the grid the PDE's fields are sampled on,
        in_channels: channels produced by the encoder (see
            :func:`~.field_encoding.count_encoded_fields`),
        model_size: the size of the solution (1 for a scalar),
        key: a random generator state,
        channels: the width of the latent field; defaults to 32,
        n_modes: the modes kept per axis; defaults to 8,
        n_layers: spectral weightings in total (``n_layers - 1`` full blocks,
            then the split last one); defaults to 4,
        basis: ``"fourier"`` (periodic), ``"cosine"`` (zero normal derivative)
            or ``"sine"`` (zero value on the boundary); defaults to ``"sine"``,
        model_type: the model's variables; defaults to ``"x"``,
        type_model: ``"scalar"``, ``"vect"`` or ``"field"``; defaults to
            ``"scalar"``,
        lifting: ``P``, a callable on the channel axis, or None for a
            :class:`~...layers.channel_mlp.ChannelMLP`,
        projection: ``Q``: ``"mlp"`` (two-layer ChannelMLP), ``"linear"`` (one
            layer) or a callable on the channel axis; defaults to ``"mlp"``,
        boundary: an optional final ``(x, u) -> u`` after ``Q`` (strong
            boundary condition),
        input_scale: the encoder divides the sampled fields by this (e.g.
            ``scimba.xp.std`` of the sources); defaults to 1.0,
        final_channel_mlp: keep the last block's channel MLP in the decoder;
            defaults to True,
        final_activation: apply the activation after the synthesis, as a full
            block would; defaults to True,
        activation: the nonlinearity, a name in ``scimba.nn``; defaults to
            ``"gelu"``,
        **block_kwargs: passed to every :class:`~...fno_block.FNOBlock`
            (``separable``, ``norm``, ``channel_mlp_expansion``...).

    Raises:
        ValueError: unknown basis or unknown projection.
    """

    def __init__(
        self,
        grid_data: Any,
        in_channels: int,
        model_size: int,
        key: KEY_TYPE,
        channels: int = 32,
        n_modes: int | Sequence[int] = 8,
        n_layers: int = 4,
        basis: str = "sine",
        model_type: str = "x",
        type_model: str = "scalar",
        lifting: Callable | None = None,
        projection: Any = "mlp",
        boundary: Callable | None = None,
        input_scale: float = 1.0,
        final_channel_mlp: bool = True,
        final_activation: bool = True,
        activation: str = "gelu",
        **block_kwargs,
    ):
        super().__init__(
            model_type=model_type, model_size=model_size, type_model=type_model
        )
        if basis not in SPECTRAL_BASES:
            raise ValueError(
                f"unknown spectral basis {basis!r}; "
                f"expected one of {sorted(SPECTRAL_BASES)}"
            )
        self.grid_data = grid_data
        self.dim = grid_data.dim
        self.shape = tuple(grid_data.grid_refinement)
        self.in_channels = in_channels
        self.channels = channels
        self.basis = basis
        self.n_modes = n_modes
        self.boundary = boundary
        self.input_scale = float(input_scale)
        self.final_activation = final_activation
        self.activation = getattr(scimba.nn, activation)

        forward_cls, _, complex_spectrum = SPECTRAL_BASES[basis]
        self.complex_spectrum = complex_spectrum
        self.mode_shape = truncated_mode_shape(self.dim, self.shape, n_modes, basis)

        keys = scimba.random.split(key, 5)
        self.lifting = (
            ChannelMLP(in_channels, channels, keys[0], n_layers=2)
            if lifting is None
            else lifting
        )

        # n_layers - 1 full blocks; the last one is split with the decoder.
        block_keys = scimba.random.split(keys[1], max(n_layers - 1, 1))
        self.blocks = [
            FNOBlock(
                self.dim,
                self.shape,
                channels,
                n_modes,
                block_key,
                activation=activation,
                basis=basis,
                **block_kwargs,
            )
            for block_key in (block_keys if n_layers > 1 else [])
        ]

        # ── The split last block (no skip: the decoder has only a point) ──
        self.transform = forward_cls(self.dim, n_modes=n_modes)
        self.spectral = SpectralLinear(
            self.mode_shape,
            channels,
            channels,
            keys[2],
            complex_spectrum=complex_spectrum,
        )
        self.synthesis = CONTINUOUS_SYNTHESES[basis](
            self.dim,
            self.shape,
            [tuple(b) for b in grid_data.domain.bounds],
            n_modes=n_modes,
        )
        self.channel_mlp = (
            ChannelMLP(channels, channels, keys[3], activation=activation)
            if final_channel_mlp
            else None
        )
        self.projection = self._make_projection(projection, keys[4], activation)

    def _make_projection(self, projection: Any, key: KEY_TYPE, activation: str) -> Any:
        """``Q``, from the caller's choice."""
        if callable(projection):
            return projection
        if projection == "mlp":
            return ChannelMLP(
                self.channels,
                self.model_size,
                key,
                n_layers=2,
                activation=activation,
            )
        if projection == "linear":
            return ChannelMLP(self.channels, self.model_size, key, n_layers=1)
        raise ValueError(
            f"unknown projection {projection!r}; expected 'mlp', 'linear', "
            "or a callable on the channel axis"
        )

    # ------------------------------------------------------------------
    # The three movements
    # ------------------------------------------------------------------
    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        """The PDE's fields sampled on the nodes (under ``stop_gradient``), lifted.

        The nodes are those the transform and the synthesis assume
        (``self.synthesis.nodes()``: ``a + jL/n`` for Fourier, cell centres
        for cosine, interior nodes for sine), not ``grid_data.grid``
        (``linspace``, both ends included), which is up to one cell off.

        Args:
            physical_model: the physical model.

        Returns:
            ``(*shape, channels)``.
        """
        points = self.synthesis.nodes().reshape(-1, self.dim)
        fields = [
            scimba.vmap(f)(points).reshape(*self.shape, -1)
            for f in interior_rhs_callables(physical_model)
        ]
        sampled = scimba.lax.stop_gradient(scimba.xp.concatenate(fields, axis=-1))
        return self.lifting(sampled / self.input_scale)

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The blocks, then one transform and one spectral weighting (no inverse).

        Args:
            alpha: what :meth:`encoder` returned.

        Returns:
            The real spectrum ``(*mode_shape, channels)``, or
            ``(2, *mode_shape, channels)`` when complex.
        """
        field = alpha
        for block in self.blocks:
            field = block(field)
        spectrum = self.spectral(self.transform(field))
        return self._pack(spectrum)

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The series at one point, then the channel MLP and the projection.

        Args:
            beta: what :meth:`propagator` returned,
            *args: the features; the first one is the spatial point.

        Returns:
            ``(model_size,)``.
        """
        x = args[0]
        value = self.synthesis(self._unpack(beta), x)
        if self.final_activation:
            value = self.activation(value)
        if self.channel_mlp is not None:
            value = self.activation(self.channel_mlp(value))
        value = self.projection(value)
        return value if self.boundary is None else self.boundary(x, value)

    # ------------------------------------------------------------------
    # A real beta, whatever the basis
    # ------------------------------------------------------------------
    def _pack(self, spectrum: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Real and imaginary parts stacked, so ``beta`` is always real."""
        if not self.complex_spectrum:
            return spectrum
        return scimba.xp.stack([spectrum.real, spectrum.imag], axis=0)

    def _unpack(self, beta: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The inverse of :meth:`_pack`."""
        if not self.complex_spectrum:
            return beta
        return beta[0] + 1j * beta[1]

    # ------------------------------------------------------------------
    # What AbstractPhysicNO asks for
    # ------------------------------------------------------------------
    def ndof(self) -> int:
        """The number of learned parameters.

        Returns:
            the parameter count.
        """
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_partition,
        )

        active, _ = auto_partition(self)
        return int(
            sum(
                scimba.xp.size(leaf)
                for obj in active
                for leaf in scimba.tree_util.tree_leaves(obj)
                if hasattr(leaf, "size")
            )
        )

    def alpha_shape(self) -> tuple[int, ...]:
        """The shape of the encoder's output.

        Returns:
            ``(*shape, channels)``.
        """
        return (*self.shape, self.channels)

    def beta_shape(self) -> tuple[int, ...]:
        """The shape of the propagator's output, i.e. of the spectrum.

        Returns:
            ``(*mode_shape, channels)``, with a leading 2 when the spectrum is
            complex.
        """
        tail = (*self.mode_shape, self.channels)
        return (2, *tail) if self.complex_spectrum else tail

    @classmethod
    def count_encoded_fields(
        cls, physical_model: AbstractPhysicalModel, grid_data: Any
    ) -> int:
        """How many channels the default encoder will produce.

        Args:
            physical_model: a representative model of the family,
            grid_data: the grid.

        Returns:
            the channel count, to be passed as ``in_channels``.
        """
        point = grid_data.grid.reshape(-1, grid_data.dim)[0]
        return count_encoded_fields(physical_model, point)


__all__ = [
    "PhysicInformedFNO",
    "GeoFNO",
    "ResidualDeformation",
    "CONTINUOUS_SYNTHESES",
]


class ResidualDeformation(ScimbaPytree):
    """``T(x) = a x + b + s f(x)``: Geo-FNO's deformation, starting near an affine map.

    Only the forward map is used (never inverted).

    Args:
        inner: ``f``, any callable mapping a point to a correction,
        factor: the affine scale (``0.5 / R`` for a disk of radius ``R``),
        offset: the affine shift (``0.5`` for that disk),
        scale: how much of ``f`` is added; defaults to 1.0.
    """

    def __init__(
        self,
        inner: Any,
        factor: float = 1.0,
        offset: float = 0.0,
        scale: float = 1.0,
    ):
        self.inner = inner
        self.factor = float(factor)
        self.offset = float(offset)
        self.scale = float(scale)

    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Physical to latent."""
        return (
            self.factor * x + self.offset + self.scale * scimba.xp.ravel(self.inner(x))
        )


class GeoFNO(PhysicInformedFNO):
    """A physics-informed FNO on a curved domain, through a deformation ``T``.

    Geo-FNO (Li, Huang, Liu, Anandkumar, 2022): everything spectral happens in
    the latent square; the decoder evaluates the series at ``T(x)``.

    Args:
        grid_data: the latent grid (the square ``T`` maps the domain onto),
        in_channels: see :class:`PhysicInformedFNO`,
        model_size: idem,
        key: idem,
        deformation: the map from physical to latent coordinates (e.g. an
            ``InvertibleFunction``, an ``InvertibleNet`` or a
            :class:`ResidualDeformation`),
        sample_points: ``(n, dim)``, the physical points where the fields are
            read,
        sample_area: the physical area of each sample point, a scalar or
            ``(n,)``; ``None`` means ``1/n``,
        learn_deformation: ``False`` freezes the deformation
            (``trainable(..., False)``); ``True`` lets its own declarations
            decide. Defaults to True,
        **kwargs: see :class:`PhysicInformedFNO`.

    Raises:
        ValueError: no deformation given.
    """

    def __init__(
        self,
        grid_data: Any,
        in_channels: int,
        model_size: int,
        key: KEY_TYPE,
        deformation: Any = None,
        sample_points: NDARRAY_TYPE | None = None,
        sample_area: Any = None,
        learn_deformation: bool = True,
        **kwargs,
    ):
        from scimba_jax.utils.scimba_pytree import trainable

        super().__init__(grid_data, in_channels, model_size, key, **kwargs)
        if deformation is None:
            raise ValueError(
                "GeoFNO needs a deformation: an InvertibleFunction if the map "
                "is known analytically, an InvertibleNet if it is to be "
                "learned. Without one, use PhysicInformedFNO."
            )
        self.deformation = (
            deformation if learn_deformation else trainable(deformation, False)
        )
        # The data's own sampling, independent of the deformation.
        if sample_points is None:
            raise ValueError(
                "GeoFNO needs sample_points: the physical points where the "
                "PDE's fields are read. They are the data's sampling, not the "
                "latent grid."
            )
        self.sample_points = scimba.xp.asarray(sample_points, dtype=float)
        # The physical area each point stands for (default: even unit tiling).
        self.sample_area = (
            1.0 / self.sample_points.shape[0]
            if sample_area is None
            else scimba.xp.asarray(sample_area, dtype=float)
        )
        self.analysis = CONTINUOUS_ANALYSES[self.basis](
            self.dim,
            self.shape,
            [tuple(b) for b in grid_data.domain.bounds],
            n_modes=self.n_modes,
        )

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        """The PDE's fields read at the physical points, then projected.

        ``c_k = sum_j w_j u(x_j) conj(psi_k(T(x_j)))``, ``w_j = n |det J_T(x_j)| a_j``
        (the paper's equation 12).

        Args:
            physical_model: the physical model.

        Returns:
            ``(*shape, channels)``.
        """
        points = self.sample_points
        fields = [
            scimba.vmap(f)(points) for f in interior_rhs_callables(physical_model)
        ]
        return self.encode_values(scimba.xp.concatenate(fields, axis=-1))

    def encode_values(self, values: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The same encoding, from values already sampled at ``sample_points``.

        Args:
            values: ``(n_points, in_channels)``, the fields at
                ``sample_points``.

        Returns:
            ``(*shape, channels)``.
        """
        points = self.sample_points
        # The PDE's data is an input: nothing flows back.
        values = scimba.lax.stop_gradient(values)

        latent = scimba.vmap(self.deformation)(points)
        jacobian = scimba.vmap(scimba.jacfwd(self.deformation))(points)
        weights = (
            self.sample_points.shape[0]
            * scimba.xp.abs(scimba.xp.linalg.det(jacobian))
            * self.sample_area
        )

        coefficients = self.analysis(values / self.input_scale, latent, weights)
        nodes = self.synthesis.nodes().reshape(-1, self.dim)
        on_grid = scimba.vmap(lambda p: self.synthesis(coefficients, p))(nodes)
        return self.lifting(on_grid.reshape(*self.shape, -1))

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The series at ``T(x)``, the channel MLP and the projection.

        Args:
            beta: what :meth:`propagator` returned,
            *args: the features; the first one is the physical point.

        Returns:
            ``(model_size,)``.
        """
        x = args[0]
        latent = self.deformation(x)
        value = self.synthesis(self._unpack(beta), latent)
        if self.final_activation:
            value = self.activation(value)
        if self.channel_mlp is not None:
            value = self.activation(self.channel_mlp(value))
        value = self.projection(value)
        return value if self.boundary is None else self.boundary(x, value)
