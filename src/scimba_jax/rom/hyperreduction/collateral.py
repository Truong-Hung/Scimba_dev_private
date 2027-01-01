"""Collateral (EIM / DEIM) bases: interpolation of a nonlinear term at a few DOFs.

A collateral basis approximates a nonlinear quantity (a coefficient field, a
source, a residual) from its values at ``m`` magic indices ``P``:
``I(v) = Xi B^{-1} v[P]`` with ``B = Xi[P, :]``. It is built like a POD (same
blocks, inner products, static sizes and ``vmap``) and adds the DEIM indices,
so :class:`CollateralBasis` is a :class:`~scimba_jax.rom.basis.POD`.
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.rom.basis import POD, ReducedBasis, _pool, _unpool
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.structure import BlockLayout


class CollateralReducedBasis(ReducedBasis):
    """A collateral (EIM/DEIM) basis: modes, magic indices and ``B = Xi[P, :]``.

    ``interpolate(sample(u))`` is the unique element of the span that matches
    ``u`` at the indices ``P``. With ``k`` shared components, ``P`` indexes
    the scalar modes and every component is sampled there.

    Args:
        modes: ``(n, m)``.
        inner_product: The product of the underlying POD.
        indices: ``(m,)`` magic indices ``P``.
        singular_values: The POD singular values.
        space: The space, or None.
        kind: The block kind.
        components: ``k``.
    """

    def __init__(
        self,
        modes: scimba.xp.ndarray,
        inner_product: InnerProduct,
        indices: scimba.xp.ndarray,
        singular_values: Any = None,
        space: Any = None,
        kind: str = "scalar",
        components: int = 1,
    ):
        super().__init__(
            modes,
            inner_product,
            singular_values,
            space=space,
            kind=kind,
            components=components,
        )
        self.indices = indices
        self.lu, self.pivots = scimba.scipy.linalg.lu_factor(self.matrix())

    def matrix(self) -> scimba.xp.ndarray:
        """``B = Xi[P, :]``.

        Returns:
            ``(m, m)``.
        """
        return scimba.xp.take(self.modes, self.indices, axis=0)

    def sample(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``u[P]`` (every component at the nodes ``P``).

        Args:
            u: ``(N,)`` or ``(N, B)``.

        Returns:
            ``(m,)`` or ``(m, B)`` for one component; ``(m, k)`` or
            ``(m, k B)`` (pooled columns) otherwise.
        """
        return scimba.xp.take(_pool(u, self.components), self.indices, axis=0)

    def interpolation_coefficients(self, samples: scimba.xp.ndarray) -> Any:
        """``B^{-1} samples``.

        Args:
            samples: ``(m,)`` or ``(m, k)``, values at the magic indices.

        Returns:
            Same shape.
        """
        return scimba.scipy.linalg.lu_solve((self.lu, self.pivots), samples)

    def interpolate(self, samples: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Xi B^{-1} samples``, back on the full DOFs.

        Args:
            samples: As returned by :meth:`sample`.

        Returns:
            ``(N,)`` or ``(N, B)``.
        """
        k = self.components
        pooled = self.modes @ self.interpolation_coefficients(samples)
        batched = samples.ndim == 2 and (k == 1 or samples.shape[1] != k)
        return _unpool(pooled, k, batched)

    def truncate(self, r: int) -> "CollateralReducedBasis":
        """The first ``r`` modes and indices (DEIM is nested); ``B`` refactorised.

        Args:
            r: Number of modes kept.

        Returns:
            A new basis.

        Raises:
            ValueError: If ``r`` exceeds the number of modes.
        """
        if isinstance(r, (tuple, list)):
            (r,) = r
        if not 1 <= r <= self.r:
            raise ValueError(f"truncate({r}) on a basis of {self.r} modes")
        return CollateralReducedBasis(
            self.modes[:, :r],
            self.inner_product,
            self.indices[:r],
            self.singular_values,
            self.space,
            self.kind,
            self.components,
        )


class CollateralBasis(POD):
    """POD of coefficient snapshots plus DEIM magic indices, block by block.

    The inner product defaults to the Euclidean one when no space is given
    (the snapshots are values at points, often with no space). Returns a
    :class:`CollateralReducedBasis` per block.

    Args:
        r: Number of modes (per block), or None (then ``tol``).
        tol: Relative discarded energy of the POD (per block).
        inner_product: ``X`` of the POD; Euclidean if None and no space.
        space: The space(s), if the snapshots are DOFs of one.
        structure: See :class:`AbstractBasisBuilder`.
        method: As :class:`POD`.
        weights: As :class:`POD`.
    """

    _EUCLIDEAN_DEFAULT = True
    _MASKABLE = False

    def _make_basis(
        self, modes: Any, ip: InnerProduct, s: Any, space: Any, layout: BlockLayout
    ) -> CollateralReducedBasis:
        return CollateralReducedBasis(
            modes,
            ip,
            _deim_indices(modes),
            singular_values=s,
            space=space,
            kind=layout.kind,
            components=layout.components,
        )


@scimba.jit
def _deim_indices(modes: Any) -> Any:
    """The DEIM magic indices of the columns of ``modes`` (nested greedy).

    One program: run eagerly, the greedy compiled every step for its new
    sizes (about 40 compilations for 8 modes).
    """
    n, r = modes.shape
    picks = []
    taken = scimba.xp.zeros(n, dtype=bool)
    for k in range(r):
        if k == 0:
            rest = modes[:, 0]
        else:
            p = scimba.xp.stack(picks)
            head = scimba.xp.take(modes[:, :k], p, axis=0)
            c = scimba.xp.linalg.solve(head, scimba.xp.take(modes[:, k], p))
            rest = modes[:, k] - modes[:, :k] @ c
        j = scimba.xp.argmax(scimba.xp.where(taken, -1.0, scimba.xp.abs(rest)))
        picks.append(j)
        taken = taken | (scimba.xp.arange(n) == j)
    return scimba.xp.stack(picks)
