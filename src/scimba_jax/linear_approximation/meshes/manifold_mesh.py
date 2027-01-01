"""Meshes of a surface: cells of one dimension, coordinates of another.

The volume element is the Gram determinant ``sqrt(det(J^T J))``. On a surface (2-D
cells), the faces (edges of the cells) are built from the connectivity: which cells
share an edge and how each walks it, what an edge element (Nedelec, RT) is glued by.
Their geometry is the quadrature along the edge curve and the left cell's co-normal
(in its tangent plane), which a DG flux reads.
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.mesh import taylor_inverse
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
    _reference_normal,
)
from scimba_jax.linear_approximation.quad.abstractquad import UnitSquareQuad

_NEWTON_STEPS = 12  # Gauss-Newton iterations of the inverse map


class ManifoldMesh(UnstructuredMesh):
    """Cells of dimension ``intrinsic_dim`` whose nodes live in ambient space.

    Args:
        nodes: Node coordinates, ``(n_nodes, ambient_dim)``.
        cells: Connectivity ``(n_cells, (order+1)**intrinsic_dim)``, tensor
            order, as for :class:`UnstructuredMesh`.
        ref_quad: Reference-cell quadrature, of dimension ``intrinsic_dim``.
        intrinsic_dim: Dimension of the cells (2 for a surface); defaults to
            the ambient dimension.
        order: Geometric degree.

    Attributes:
        dim: The intrinsic dimension (what the bases and quadrature mean).
        ambient_dim: Where the coordinates live.

    Raises:
        ValueError: If ``intrinsic_dim`` exceeds the ambient dimension.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        cells: np.ndarray,
        ref_quad: UnitSquareQuad,
        intrinsic_dim: int | None = None,
        order: int = 1,
    ):
        nodes = np.asarray(nodes, dtype=float)
        ambient = int(nodes.shape[1])
        intrinsic = ambient if intrinsic_dim is None else int(intrinsic_dim)
        if intrinsic > ambient:
            raise ValueError(
                f"intrinsic dimension {intrinsic} exceeds the ambient {ambient}: "
                "a surface cannot have more directions than the space holding it."
            )
        super().__init__(
            nodes=nodes,
            cells=cells,
            ref_quad=ref_quad,
            order=order,
            storage=False,
            # Faces of a surface (2-D cells): the edges, as topology. A product of
            # manifolds builds none, and so has no point locator either.
            build_faces=intrinsic == 2,
            intrinsic_dim=intrinsic,
            # surfaces keep their measured walk with four candidates (NOTES,
            # "Point location on a surface"); the buckets are untested there
            locator="greedy",
        )

    def _local_weights_points(self, cell_idx: int, ref_rule: tuple | None = None):
        """Quadrature of a cell, with ``sqrt(det(J^T J))`` as its area element."""
        forward = self._cell_forward(cell_idx)

        reference_points, reference_weights = (
            (self.ref_quad.volumic_points, self.ref_quad.volumic_weights)
            if ref_rule is None
            else ref_rule
        )
        points = scimba.vmap(forward)(reference_points)
        jacobians = scimba.vmap(scimba.jacfwd(forward))(reference_points)
        gram = scimba.xp.einsum("qai,qaj->qij", jacobians, jacobians)
        stretch = scimba.xp.sqrt(scimba.xp.abs(scimba.xp.linalg.det(gram)))
        return stretch * reference_weights, points

    def _left_edge_jacobians(self, face_idx: int):
        """Points, ``(ambient, intrinsic)`` Jacobians and reference edge of a face."""
        left = scimba.xp.asarray(self.faces_left)[face_idx]
        edge = scimba.xp.asarray(self.faces_left_edge)[face_idx]
        forward = self._cell_forward(left)
        reference = self._face_reference_points(
            edge, self._face_tangential_points(edge)
        )
        points = scimba.vmap(forward)(reference)
        jacobians = scimba.vmap(scimba.jacfwd(forward))(reference)
        return points, jacobians, edge

    def _local_weights_points_interface(self, face_idx: int):
        """Quadrature of one edge of a surface, seen from its left cell."""
        if self.dim != 2:
            raise NotImplementedError("edge quadrature is written for 2-D cells")
        points, jacobians, edge = self._left_edge_jacobians(face_idx)
        normal_ref = _reference_normal(edge, self.dim)
        along = 1.0 - scimba.xp.abs(normal_ref)  # the other reference axis
        length = scimba.xp.linalg.norm(
            scimba.xp.einsum("qai,i->qa", jacobians, along), axis=-1
        )
        weights_1d = self._face_weights(edge)
        return length * weights_1d, points

    def _local_unit_normals_interface(self, face_idx: int):
        """Outward unit co-normals of the left cell, at the edge quadrature points."""
        if self.dim != 2:
            raise NotImplementedError("edge co-normals are written for 2-D cells")
        _, jacobians, edge = self._left_edge_jacobians(face_idx)
        normal_ref = _reference_normal(edge, self.dim)
        gram = scimba.xp.einsum("qai,qaj->qij", jacobians, jacobians)
        dual = scimba.vmap(lambda g: scimba.xp.linalg.solve(g, normal_ref))(gram)
        conormal = scimba.xp.einsum("qai,qi->qa", jacobians, dual)
        return conormal / scimba.xp.linalg.norm(conormal, axis=-1, keepdims=True)

    def _cell_to_unit_hypercube(
        self, cell_idx: int, points: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Surface point back to the unit square, by Gauss-Newton."""
        forward = self._cell_forward(cell_idx)

        def one(target):
            def step(x_hat, _):
                jac = scimba.jacfwd(forward)(x_hat)
                gram = jac.T @ jac
                delta = scimba.xp.linalg.solve(gram, jac.T @ (target - forward(x_hat)))
                return scimba.xp.clip(x_hat + delta, -0.5, 1.5), None

            x_hat, _ = scimba.lax.scan(
                step, scimba.xp.full((self.dim,), 0.5), None, length=_NEWTON_STEPS
            )
            return x_hat

        if points.ndim == 1:
            return one(points)
        return scimba.vmap(one)(points)

    def cell_extent(self, cell_idx: int) -> scimba.xp.ndarray:
        """Physical size along each reference direction, at the cell centre.

        Column norms of the ``(ambient, intrinsic)`` Jacobian.

        Args:
            cell_idx: Cell index.

        Returns:
            ``(intrinsic_dim,)`` sizes.
        """
        forward = self._cell_forward(cell_idx)

        jac = scimba.jacfwd(forward)(scimba.xp.full((self.dim,), 0.5))
        return scimba.xp.linalg.norm(jac, axis=0)

    def local_inverse_expansion(
        self,
        cell_idx: int,
        x_hat: scimba.xp.ndarray,
        points: scimba.xp.ndarray,
        geom: tuple | None = None,
    ):
        """First-order inverse about ``x_hat``, by pseudo-inverse.

        ``(J^T J)^-1 J^T (y - F(x_hat))``: the orthogonal projection onto the
        tangent plane, so derivatives are tangential gradients.

        Args:
            cell_idx: Cell index; may be traced.
            x_hat: Unit-cell point the expansion is centred on, ``(dim,)``.
            points: Physical points, ``(..., ambient_dim)``.
            geom: ``(origin, jac)``, ``jac`` of shape ``(ambient, intrinsic)``;
                kept for signature compatibility.

        Returns:
            Unit-cell coordinates, ``(..., dim)``.
        """
        return taylor_inverse(self, cell_idx, x_hat, points, geom)

    def local_inverse_mapping(self, cell_idx: int, points: scimba.xp.ndarray) -> None:
        """Refused: an ambient point need not lie on the surface.

        Evaluate from unit-cell points (``basis_values`` with ``x_hat``).

        Args:
            cell_idx: Cell index.
            points: Points to locate.

        Raises:
            NotImplementedError: Always; a manifold cell has no inverse map.
        """
        raise NotImplementedError(
            "a manifold cell has no inverse map: an ambient point need not lie "
            "on the surface. Evaluate from unit-cell points instead -- pass "
            "`x_hat` to `basis_values`, which is what the schemes already do."
        )

    def locate_pointwise(
        self, point: scimba.xp.ndarray, candidates: int = 4, **kwargs: Any
    ):
        """One point, branch-free, inverting the four best-ranked cells.

        Args:
            point: Ambient point, ``(dim,)``.
            candidates: How many of the best-ranked cells to invert.
            **kwargs: Passed to the locator.

        Returns:
            The cell index and unit-cell coordinates of the point.
        """
        return super().locate_pointwise(point, candidates=candidates, **kwargs)

    def find_cell_index(self, points: scimba.xp.ndarray) -> None:
        """Refused, for the same reason as `local_inverse_mapping`.

        Args:
            points: Points to locate.

        Raises:
            NotImplementedError: Always; locating an ambient point on a surface
                mesh is not supported.
        """
        raise NotImplementedError(
            "locating an ambient point in a surface mesh needs a projection "
            "onto the surface, which is not written."
        )


def cubed_sphere(
    n: int = 2,
    order: int = 2,
    radius: float = 1.0,
    ref_quad: Any = None,
    tol: float = 1e-9,
) -> Any:
    """The sphere as six mapped squares (equiangular cubed sphere).

    Each cube face maps by ``(a, b) -> normalise(tan a, tan b, 1)`` on
    ``[-pi/4, pi/4]^2``.

    Args:
        n: Cells per face edge, so ``6 n^2`` cells in all.
        order: Geometric degree of a cell; area error ``O(h^(order+1))``.
        radius: Sphere radius.
        ref_quad: Reference quadrature; a tensorised Gauss rule by default.
        tol: Distance, relative to ``radius``, under which two nodes are welded.

    Returns:
        The `ManifoldMesh`: 2-D cells, 3-D coordinates.
    """
    if ref_quad is None:
        from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized

        ref_quad = UnitSquareTensorized(dim=2, order=max(order + 2, 3))

    # The six faces, as (right, up, outward) frames of the cube.
    frames = [
        ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
        ([0, 0, 1], [0, 1, 0], [-1, 0, 0]),
        ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
        ([1, 0, 0], [0, 0, 1], [0, -1, 0]),
        ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
        ([0, 1, 0], [1, 0, 0], [0, 0, -1]),
    ]

    side = order + 1
    # Parameter of every node along one face edge: n cells of `order + 1` nodes.
    within = np.linspace(0.0, 1.0, side)
    edges = np.linspace(-0.25 * np.pi, 0.25 * np.pi, n + 1)
    node_angles = np.stack(
        [edges[i] + within * (edges[i + 1] - edges[i]) for i in range(n)]
    )  # (n, side)

    all_nodes, all_cells = [], []
    running = 0
    for right, up, outward in frames:
        basis = np.array([right, up, outward], dtype=float)
        for i in range(n):
            for j in range(n):
                a = node_angles[i][:, None]  # (side, 1), the `right` axis
                b = node_angles[j][None, :]  # (1, side), the `up` axis
                direction = np.stack(
                    np.broadcast_arrays(
                        np.tan(a) * np.ones_like(b),
                        np.ones_like(a) * np.tan(b),
                        np.ones((side, side)),
                    ),
                    axis=-1,
                )  # (side, side, 3) in the face's own frame
                on_cube = direction @ basis
                on_sphere = (
                    radius * on_cube / np.linalg.norm(on_cube, axis=-1, keepdims=True)
                )
                # Tensor node order: first axis slowest, as everywhere else.
                all_nodes.append(on_sphere.reshape(-1, 3))
                all_cells.append(np.arange(side * side) + running)
                running += side * side

    nodes = np.concatenate(all_nodes)
    cells = np.stack(all_cells)

    # Weld the shared nodes, generated once per cell and per cube face.
    keys = np.round(nodes / (tol * radius)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return ManifoldMesh(
        nodes=nodes[first],
        cells=np.asarray(inverse).ravel()[cells],
        ref_quad=ref_quad,
        intrinsic_dim=2,
        order=order,
    )
