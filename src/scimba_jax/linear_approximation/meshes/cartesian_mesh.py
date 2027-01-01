"""One-call constructor for the axis-aligned :class:`Mesh`.

Identity mapping on ``[0, 1]^dim``, or an affine mapping onto ``bounds``.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

_IDENTITY_MAPPING = InvertibleFunction(lambda x: x, lambda y: y)


@functools.lru_cache(maxsize=None)
def _affine_mapping(bounds: tuple[tuple[float, float], ...]) -> InvertibleFunction:
    """The ``[0, 1]^dim -> bounds`` affine map, memoized by ``bounds``."""
    # Concrete even on a first call inside a trace: the memo outlives it.
    with scimba.ensure_compile_time_eval():
        lo = scimba.xp.array([b[0] for b in bounds])
        hi = scimba.xp.array([b[1] for b in bounds])

    def forward(xi: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return lo + (hi - lo) * xi

    def backward(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return (x - lo) / (hi - lo)

    return InvertibleFunction(forward, backward)


def cartesian_mesh(
    n_cells: Sequence[int],
    quad_order: int = 2,
    bounds: Sequence[tuple[float, float]] | None = None,
    is_identity_mapping: bool | None = None,
    storage: bool | str | None = None,
) -> Mesh:
    """A Cartesian :class:`Mesh`, identity- or affine-mapped, in one call.

    Args:
        n_cells: Number of cells along each axis; ``len(n_cells)`` is ``dim``.
        quad_order: Order of the ``UnitSquareTensorized`` quadrature.
        bounds: ``[(lo, hi), ...]`` per axis, or ``None`` for ``[0, 1]^dim``
            with the identity mapping.
        is_identity_mapping: Passed to :class:`Mesh`; ``None`` means ``True``
            without ``bounds`` and ``False`` with them.
        storage: Passed to :class:`Mesh` (face geometry stored, default True).

    Returns:
        The constructed mesh.
    """
    dim = len(n_cells)
    if bounds is None:
        mapping_fn = _IDENTITY_MAPPING
        default_is_identity_mapping = True
    else:
        bounds_t = tuple((float(lo), float(hi)) for lo, hi in bounds)
        mapping_fn = _affine_mapping(bounds_t)
        default_is_identity_mapping = False

    if is_identity_mapping is None:
        is_identity_mapping = default_is_identity_mapping

    return Mesh(
        dim=dim,
        n_cells=list(n_cells),
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=Mapping(mappings=[mapping_fn]),
        is_identity_mapping=is_identity_mapping,
        storage=storage,
    )


@functools.lru_cache(maxsize=None)
def _rectilinear_mapping(axes: tuple[tuple[float, ...], ...]) -> InvertibleFunction:
    """The ``[0, 1]^dim -> box`` map, affine per axis piece, memoized by ``axes``."""

    def ramps(s, nodes, inverse):
        n = len(nodes) - 1
        out = 0.0 * s
        for i in range(n):
            width = nodes[i + 1] - nodes[i]
            if inverse:
                out = out + scimba.xp.clip((s - nodes[i]) / width, 0.0, 1.0) / n
            else:
                out = out + width * scimba.xp.clip(s * n - i, 0.0, 1.0)
        return out if inverse else out + nodes[0]

    def forward(xi: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.stack(
            [ramps(xi[..., a], nodes, False) for a, nodes in enumerate(axes)], axis=-1
        )

    def backward(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.stack(
            [ramps(x[..., a], nodes, True) for a, nodes in enumerate(axes)], axis=-1
        )

    return InvertibleFunction(forward, backward)


def rectilinear_mesh(
    axes: Sequence[Sequence[float]],
    quad_order: int = 2,
    storage: bool | str | None = None,
) -> Mesh:
    """A non-uniform tensor (rectilinear) :class:`Mesh` from its node coordinates.

    Every cell is an axis-aligned box ``prod_a [axes[a][i_a], axes[a][i_a + 1]]``;
    the logical grid stays uniform and the mapping is piecewise affine.

    Args:
        axes: Increasing node coordinates along each axis; ``len(axes)`` is
            ``dim``, ``len(axes[a]) - 1`` the number of cells along axis ``a``.
        quad_order: Order of the ``UnitSquareTensorized`` quadrature.
        storage: Passed to :class:`Mesh`.

    Returns:
        The mesh.

    Raises:
        ValueError: If an axis has fewer than two nodes or is not increasing.
    """
    axes_t = tuple(tuple(float(v) for v in nodes) for nodes in axes)
    for nodes in axes_t:
        if len(nodes) < 2 or any(b <= a for a, b in zip(nodes, nodes[1:])):
            raise ValueError(
                f"rectilinear_mesh needs increasing node coordinates, got {nodes}."
            )
    dim = len(axes_t)
    return Mesh(
        dim=dim,
        n_cells=[len(nodes) - 1 for nodes in axes_t],
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=Mapping(mappings=[_rectilinear_mapping(axes_t)]),
        is_identity_mapping=False,
        storage=storage,
    )
