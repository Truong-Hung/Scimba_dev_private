r"""Continuous spectral syntheses: ``u(x) = sum_k c_k psi_k(x)`` at any point.

Evaluated at the nodes (see each layer's :meth:`nodes`), each synthesis returns
exactly the matching discrete inverse transform; it is differentiable in ``x``.
"""

from typing import Sequence

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def _contract_modes(coefficients: NDARRAY_TYPE, factors: list) -> NDARRAY_TYPE:
    # Tensor-product basis: contract one mode axis at a time.
    result = coefficients
    for factor in factors:
        result = scimba.xp.tensordot(factor, result, axes=([0], [0]))
    return result


class _AbstractSynthesis(ScimbaPytree):
    """Skeleton shared by the three syntheses.

    Args:
        dim: number of spatial axes,
        shape: number of nodes per axis,
        bounds: bounds ``(a, b)`` per axis,
        n_modes: modes carried by the coefficients, or None for the full
            spectrum.

    Raises:
        ValueError: ``shape`` or ``bounds`` does not describe ``dim`` axes.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        bounds: Sequence[tuple[float, float]],
        n_modes: int | Sequence[int] | None = None,
    ):
        if len(shape) != dim or len(bounds) != dim:
            raise ValueError(f"shape et bounds doivent decrire {dim} axes")
        self.dim = dim
        self.shape = tuple(int(n) for n in shape)
        self.lower = scimba.xp.asarray([float(a) for a, _ in bounds])
        self.length = scimba.xp.asarray([float(b - a) for a, b in bounds])
        if n_modes is None:
            self.n_modes = None
        elif isinstance(n_modes, int):
            self.n_modes = (n_modes,) * dim
        else:
            self.n_modes = tuple(int(m) for m in n_modes)


class ContinuousFourierSynthesis(_AbstractSynthesis):
    r"""The Fourier series at any point, from the half spectrum of ``FourierTransform``.

    Returns the real field; nodes ``a + j L / n``, ``j = 0..n-1``.

    Args:
        dim: number of spatial axes,
        shape: number of nodes per axis,
        bounds: bounds ``(a, b)`` per axis,
        n_modes: modes carried by the coefficients, or None.
    """

    def nodes(self) -> NDARRAY_TYPE:
        """The nodes this synthesis assumes.

        Returns:
            The grid, ``(*shape, dim)``.
        """
        axes = [
            self.lower[axis]
            + scimba.xp.arange(self.shape[axis]) * self.length[axis] / self.shape[axis]
            for axis in range(self.dim)
        ]
        return scimba.xp.stack(scimba.xp.meshgrid(*axes, indexing="ij"), axis=-1)

    def _frequencies(self, axis: int) -> NDARRAY_TYPE:
        # The last axis carries the half spectrum; others put negatives last.
        size = self.shape[axis]
        kept = None if self.n_modes is None else self.n_modes[axis]
        if axis == self.dim - 1:
            return scimba.xp.arange(kept if kept is not None else size // 2 + 1)
        if kept is None:
            return scimba.xp.fft.fftfreq(size) * size
        return scimba.xp.concatenate(
            [scimba.xp.arange(kept), scimba.xp.arange(-(kept - 1), 0)]
        )

    def _basis_factors(self, x: NDARRAY_TYPE) -> list:
        # The basis without the folding weight (the analysis conjugates it).
        return [
            scimba.xp.exp(
                2j
                * scimba.xp.pi
                * self._frequencies(axis)
                * (x[axis] - self.lower[axis])
                / self.length[axis]
            )
            for axis in range(self.dim)
        ]

    def _folding_weight(self) -> NDARRAY_TYPE:
        # Frequencies whose conjugate twin was omitted count twice.
        frequency = self._frequencies(self.dim - 1)
        return scimba.xp.where(
            (frequency == 0) | (2 * frequency == self.shape[-1]), 1.0, 2.0
        )

    def __call__(self, coefficients: NDARRAY_TYPE, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate the series at a point."""
        factors = self._basis_factors(x)
        factors[-1] = factors[-1] * self._folding_weight()
        total = _contract_modes(coefficients, factors)
        return scimba.xp.real(total) / scimba.xp.prod(scimba.xp.asarray(self.shape))


class ContinuousCosineSynthesis(_AbstractSynthesis):
    r"""The cosine series (orthonormal DCT-II) at any point.

    Args:
        dim: number of spatial axes,
        shape: number of nodes per axis,
        bounds: bounds ``(a, b)`` per axis,
        n_modes: modes carried by the coefficients, or None.
    """

    def nodes(self) -> NDARRAY_TYPE:
        """The nodes this synthesis assumes: the cell centres.

        Returns:
            The grid, ``(*shape, dim)``.
        """
        axes = [
            self.lower[axis]
            + (scimba.xp.arange(self.shape[axis]) + 0.5)
            * self.length[axis]
            / self.shape[axis]
            for axis in range(self.dim)
        ]
        return scimba.xp.stack(scimba.xp.meshgrid(*axes, indexing="ij"), axis=-1)

    def _basis_factors(self, x: NDARRAY_TYPE) -> list:
        # Orthonormal DCT-II basis, extended to the continuum.
        factors = []
        for axis in range(self.dim):
            size = self.shape[axis]
            kept = size if self.n_modes is None else self.n_modes[axis]
            order = scimba.xp.arange(kept)
            normalisation = scimba.xp.where(
                order == 0, scimba.xp.sqrt(1.0 / size), scimba.xp.sqrt(2.0 / size)
            )
            argument = (
                scimba.xp.pi * order * (x[axis] - self.lower[axis]) / self.length[axis]
            )
            factors.append(normalisation * scimba.xp.cos(argument))
        return factors

    def __call__(self, coefficients: NDARRAY_TYPE, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate the series at a point."""
        return _contract_modes(coefficients, self._basis_factors(x))


class ContinuousSineSynthesis(_AbstractSynthesis):
    r"""The sine series (orthonormal DST-I) at any point.

    Args:
        dim: number of spatial axes,
        shape: number of nodes per axis,
        bounds: bounds ``(a, b)`` per axis,
        n_modes: modes carried by the coefficients, or None.
    """

    def nodes(self) -> NDARRAY_TYPE:
        """The nodes this synthesis assumes: the interior nodes.

        Returns:
            The grid, ``(*shape, dim)``.
        """
        axes = [
            self.lower[axis]
            + (scimba.xp.arange(self.shape[axis]) + 1.0)
            * self.length[axis]
            / (self.shape[axis] + 1)
            for axis in range(self.dim)
        ]
        return scimba.xp.stack(scimba.xp.meshgrid(*axes, indexing="ij"), axis=-1)

    def _basis_factors(self, x: NDARRAY_TYPE) -> list:
        # Orthonormal DST-I basis, extended to the continuum.
        factors = []
        for axis in range(self.dim):
            size = self.shape[axis]
            kept = size if self.n_modes is None else self.n_modes[axis]
            order = scimba.xp.arange(1, kept + 1)
            argument = (
                scimba.xp.pi * order * (x[axis] - self.lower[axis]) / self.length[axis]
            )
            factors.append(scimba.xp.sqrt(2.0 / (size + 1)) * scimba.xp.sin(argument))
        return factors

    def __call__(self, coefficients: NDARRAY_TYPE, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate the series at a point."""
        return _contract_modes(coefficients, self._basis_factors(x))


def _analyse(
    basis: _AbstractSynthesis,
    values: NDARRAY_TYPE,
    points: NDARRAY_TYPE,
    weights: NDARRAY_TYPE | None,
) -> NDARRAY_TYPE:
    """Project scattered values on the basis by quadrature."""
    factors = scimba.vmap(basis._basis_factors)(points)
    if weights is None:
        weights = scimba.xp.ones(points.shape[0], dtype=values.dtype)
    letters = "abcdef"[: basis.dim]
    subscripts = (
        "i," + ",".join(f"i{letter}" for letter in letters) + f",iz->{letters}z"
    )
    return scimba.xp.einsum(
        subscripts, weights, *[scimba.xp.conj(factor) for factor in factors], values
    )


class ContinuousFourierAnalysis(ScimbaPytree):
    """Projection on the Fourier basis, from arbitrary points.

    Args:
        dim: number of spatial axes,
        shape: number of nodes per axis,
        bounds: bounds ``(a, b)`` per axis,
        n_modes: number of modes to compute, or None.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        bounds: Sequence[tuple[float, float]],
        n_modes: int | Sequence[int] | None = None,
    ):
        self.basis = ContinuousFourierSynthesis(dim, shape, bounds, n_modes)

    def nodes(self) -> NDARRAY_TYPE:
        """The nodes of the Fourier convention.

        Returns:
            The grid, ``(*shape, dim)``.
        """
        return self.basis.nodes()

    def __call__(
        self,
        values: NDARRAY_TYPE,
        points: NDARRAY_TYPE,
        weights: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Compute the coefficients."""
        return _analyse(self.basis, values, points, weights)


class ContinuousCosineAnalysis(ScimbaPytree):
    """Projection on the cosine basis, from arbitrary points.

    Args:
        dim: number of spatial axes,
        shape: number of nodes per axis,
        bounds: bounds ``(a, b)`` per axis,
        n_modes: number of modes to compute, or None.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        bounds: Sequence[tuple[float, float]],
        n_modes: int | Sequence[int] | None = None,
    ):
        self.basis = ContinuousCosineSynthesis(dim, shape, bounds, n_modes)

    def nodes(self) -> NDARRAY_TYPE:
        """The nodes of the DCT-II convention: the cell centres.

        Returns:
            The grid, ``(*shape, dim)``.
        """
        return self.basis.nodes()

    def __call__(
        self,
        values: NDARRAY_TYPE,
        points: NDARRAY_TYPE,
        weights: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Compute the coefficients."""
        return _analyse(self.basis, values, points, weights)


class ContinuousSineAnalysis(ScimbaPytree):
    """Projection on the sine basis, from arbitrary points.

    Args:
        dim: number of spatial axes,
        shape: number of nodes per axis,
        bounds: bounds ``(a, b)`` per axis,
        n_modes: number of modes to compute, or None.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        bounds: Sequence[tuple[float, float]],
        n_modes: int | Sequence[int] | None = None,
    ):
        self.basis = ContinuousSineSynthesis(dim, shape, bounds, n_modes)

    def nodes(self) -> NDARRAY_TYPE:
        """The nodes of the DST-I convention: the interior nodes.

        Returns:
            The grid, ``(*shape, dim)``.
        """
        return self.basis.nodes()

    def __call__(
        self,
        values: NDARRAY_TYPE,
        points: NDARRAY_TYPE,
        weights: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Compute the coefficients."""
        return _analyse(self.basis, values, points, weights)
