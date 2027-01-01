"""A field sampled patch by patch: the macro-cells of a macro-mesh as patches.

Every macro-cell is the image of the reference square ``D' = [0, 1]^2`` by its
mapping, and every patch is sampled at the images of the same reference nodes
(tensor Gauss-Legendre). This is the uniform partition that the continuum
patched attention needs: two patch functions live on the same ``D'`` and their
``L^2(D')`` inner product is a quadrature on the reference nodes.
"""

from __future__ import annotations

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def reference_nodes(n_per_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor Gauss-Legendre nodes and weights on ``[0, 1]^2``.

    Args:
        n_per_dim: nodes per direction.

    Returns:
        ``(nodes, weights)``: ``(n_per_dim**2, 2)`` and ``(n_per_dim**2,)``,
        weights summing to one.
    """
    t, w = np.polynomial.legendre.leggauss(n_per_dim)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    u, v = np.meshgrid(t, t, indexing="ij")
    wu, wv = np.meshgrid(w, w, indexing="ij")
    return np.stack([u.ravel(), v.ravel()], axis=1), (wu * wv).ravel()


@scimba.jit
def _map_nodes(mapping, nodes):
    """Physical nodes and Jacobian determinants of one macro-cell."""
    points = scimba.vmap(mapping.forward)(nodes)
    jacobians = scimba.vmap(scimba.jacfwd(mapping.forward))(nodes)
    return points, scimba.xp.abs(scimba.xp.linalg.det(jacobians))


class MacroPatchData(ScimbaPytree):
    """Points and weights of a domain split into mapped patches.

    Args:
        points: physical nodes, ``(P, n, dim)``.
        weights: physical quadrature weights ``w_q |det J_p(xi_q)|``,
            ``(P, n)``, zero on padded patches.
        reference_weights: quadrature weights of the reference patch,
            ``(n,)``, summing to one.
        patch_mask: real patches, ``(P,)``; default all.
        reference_nodes: the reference nodes in ``[0, 1]^2``, ``(n, 2)``;
            needed by the continuous patched attention.
    """

    def __init__(
        self,
        points: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
        reference_weights: NDARRAY_TYPE,
        patch_mask: NDARRAY_TYPE | None = None,
        reference_nodes: NDARRAY_TYPE | None = None,
    ):
        self.points = scimba.xp.asarray(points)
        self.weights = scimba.xp.asarray(weights)
        self.reference_weights = scimba.xp.asarray(reference_weights)
        self.patch_mask = (
            scimba.xp.ones((self.points.shape[0],), dtype=bool)
            if patch_mask is None
            else scimba.xp.asarray(patch_mask)
        )
        self.reference_nodes = (
            None if reference_nodes is None else scimba.xp.asarray(reference_nodes)
        )

    @classmethod
    def from_macro_mesh(cls, macro, n_per_dim: int) -> "MacroPatchData":
        """Sample every macro-cell of a 2D macro-mesh at the same reference nodes.

        Args:
            macro: a :class:`~scimba_jax.mapping.macro_mesh.MacroMesh`.
            n_per_dim: Gauss-Legendre nodes per direction in each cell.

        Returns:
            The patch data, one patch per macro-cell.
        """
        nodes, weights = reference_nodes(n_per_dim)
        nodes = scimba.xp.asarray(nodes)
        points, dets = [], []
        for cell in range(macro.n_cells):
            x, det = _map_nodes(macro.cell_mapping(cell), nodes)
            points.append(x)
            dets.append(det)
        points = scimba.xp.stack(points)
        dets = scimba.xp.stack(dets)
        reference = scimba.xp.asarray(weights)
        return cls(points, dets * reference[None, :], reference, reference_nodes=nodes)

    @property
    def n_patches(self) -> int:
        """The number of patches ``P``."""
        return int(self.points.shape[0])

    @property
    def n_nodes(self) -> int:
        """The number of nodes per patch ``n``."""
        return int(self.points.shape[1])

    @property
    def dim(self) -> int:
        """The ambient dimension."""
        return int(self.points.shape[2])

    def flat_points(self) -> NDARRAY_TYPE:
        """All the nodes as one cloud, ``(P * n, dim)``."""
        return self.points.reshape(-1, self.dim)

    def flat_weights(self) -> NDARRAY_TYPE:
        """Their quadrature weights, ``(P * n,)``."""
        return self.weights.reshape(-1)

    def integrate(self, values: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Integrate patch values ``(P, n, ...)`` over the domain."""
        w = self.weights.reshape(self.weights.shape + (1,) * (values.ndim - 2))
        return scimba.xp.sum(w * values, axis=(0, 1))


__all__ = ["MacroPatchData", "reference_nodes"]
