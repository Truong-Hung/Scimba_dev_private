"""Meshes built as the product of two factor meshes.

The product is a mesh of the least structured kind of its factors (``Mesh``,
``BlockStructuredMesh`` or ``UnstructuredMesh``); the basis is unchanged. The
quadrature uses the larger of the two orders in every direction.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, NoReturn

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.meshes.manifold_mesh import ManifoldMesh
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import (
    ProductQuad,
    UnitSquareTensorized,
)
from scimba_jax.mapping.mapping import (
    InvertibleFunction,
    Mapping,
    mapped_points,
)
from scimba_jax.utils.model_type import check_model_type
from scimba_jax.utils.scimba_pytree import KeyEquality


class _ProductMap(InvertibleFunction):
    """The two factors' maps, applied each to its own slice of one point.

    Args:
        mapping_a: The first factor's mapping.
        dim_a: The first factor's dimension.
        mapping_b: The second factor's mapping.
    """

    def __init__(self, mapping_a: Mapping, dim_a: int, mapping_b: Mapping):
        self.mapping_a = mapping_a
        self.dim_a = int(dim_a)
        self.mapping_b = mapping_b

    def _per_factor(self, z: scimba.xp.ndarray, method: str) -> scimba.xp.ndarray:
        """``method`` of each factor's mapping on its part of one point."""
        parts = (z[None, : self.dim_a], z[None, self.dim_a :])
        maps = (self.mapping_a, self.mapping_b)
        return scimba.xp.concatenate(
            [getattr(m, method)(p)[0] for m, p in zip(maps, parts)]
        )

    def __call__(self, z: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Map one product-space point (``Mapping`` vmaps over points)."""
        return self._per_factor(z, "local_mapping")

    def backward(self, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Invert the product map at one point, per factor.

        Args:
            y: One point of the product physical space.

        Returns:
            Its preimage on the product reference space.
        """
        return self._per_factor(y, "local_inverse_mapping")


def _product_mapping(mesh_a: Mesh, mesh_b: Mesh, mapping: Mapping | None = None):
    """The product geometry, optionally composed with one more map."""
    product = _ProductMap(mesh_a.mapping, mesh_a.dim, mesh_b.mapping)
    return Mapping(mappings=[product] if mapping is None else [product, mapping])


def _product_rule(quad_a: Any, quad_b: Any) -> Any:
    """The product's reference rule."""
    per_axis = any(
        isinstance(q, ProductQuad) or getattr(q, "rule", None) == "uniform"
        for q in (quad_a, quad_b)
    )
    if per_axis:
        return ProductQuad(quad_a, quad_b)
    return UnitSquareTensorized(
        dim=quad_a.dim + quad_b.dim, order=max(quad_a.order, quad_b.order)
    )


def _structured_product(
    mesh_a: Mesh,
    mesh_b: Mesh,
    mapping: Mapping | None = None,
    storage: bool | str | None = None,
):
    """Structured x structured: an ordinary `Mesh` whose cell counts concatenate."""
    counts = tuple(int(n) for n in np.atleast_1d(mesh_a.n_cells)) + tuple(
        int(n) for n in np.atleast_1d(mesh_b.n_cells)
    )
    dim = mesh_a.dim + mesh_b.dim
    identity = (
        mapping is None and mesh_a.is_identity_mapping and mesh_b.is_identity_mapping
    )
    return Mesh(
        dim=dim,
        n_cells=counts,
        ref_quad=_product_rule(mesh_a.ref_quad, mesh_b.ref_quad),
        mapping=_product_mapping(mesh_a, mesh_b, mapping),
        # Only for Cartesian factors and no extra map (else face weights lose |J|).
        is_identity_mapping=identity,
        storage=storage,
    )


def tensor_node_order(order: int, dim_a: int, dim_b: int) -> np.ndarray:
    """How the product's cell nodes are ordered, as a permutation.

    Both factors and the product list nodes in tensor order, first index
    slowest.

    Args:
        order: Polynomial degree of the cells.
        dim_a: Dimension of the first factor.
        dim_b: Dimension of the second factor.

    Returns:
        ``(n_nodes,)``: ``product_nodes[k]`` built from ``(a_index, b_index)``.
    """
    per_axis = order + 1
    tuples = list(itertools.product(range(per_axis), repeat=dim_a + dim_b))
    position = {t: k for k, t in enumerate(tuples)}
    pairs = itertools.product(
        itertools.product(range(per_axis), repeat=dim_a),
        itertools.product(range(per_axis), repeat=dim_b),
    )
    return np.array([position[a + b] for a, b in pairs], dtype=int)


def _structured_nodes_and_cells(
    mesh: Mesh, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """A structured mesh's nodes and connectivity, as an unstructured one has."""
    counts = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
    per_axis = tuple(n * order + 1 for n in counts)
    grid = np.stack(
        np.meshgrid(*[np.arange(n) for n in per_axis], indexing="ij"), axis=-1
    ).reshape(-1, mesh.dim)
    reference = grid / np.array([n - 1 for n in per_axis], dtype=float)
    nodes = np.asarray(mapped_points(mesh.mapping, scimba.xp.asarray(reference)))

    corners = np.stack(
        np.meshgrid(*[np.arange(n) for n in counts], indexing="ij"), axis=-1
    ).reshape(-1, mesh.dim)
    offsets = lagrange.multi_indices(order, mesh.dim)
    strides = np.array(
        [int(np.prod(per_axis[k + 1 :])) for k in range(mesh.dim)], dtype=int
    )
    cells = ((corners[:, None, :] * order + offsets[None, :, :]) * strides).sum(-1)
    return nodes, cells


def _stored_nodes_and_cells(mesh: Mesh, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and connectivity of either kind of factor."""
    if isinstance(mesh, UnstructuredMesh):
        if int(mesh.order) != order:
            raise ValueError(
                f"the two factors carry degree {mesh.order} and {order} cells. "
                "A product cell has (order+1)^(dA+dB) nodes, which only means "
                "something when both factors use the same degree."
            )
        return np.asarray(mesh.nodes), np.asarray(mesh.cells)
    return _structured_nodes_and_cells(mesh, order)


def _periodic_pairs(
    nodes: np.ndarray, directions: tuple[int, ...], tol: float = 1e-10
) -> np.ndarray:
    """Which node of the far end is which node of the near end, per axis."""
    relabel = np.arange(nodes.shape[0])
    for axis in directions:
        column = nodes[:, axis]
        at_low = np.where(np.abs(column - column.min()) < tol)[0]
        at_high = np.where(np.abs(column - column.max()) < tol)[0]
        if scimba.xp.size(at_low) != scimba.xp.size(at_high):
            raise ValueError(
                f"axis {axis} has {scimba.xp.size(at_low)} nodes at one end and "
                f"{scimba.xp.size(at_high)} at the other, so it cannot be periodic."
            )
        others = [d for d in range(nodes.shape[1]) if d != axis]
        order_low = np.lexsort(nodes[at_low][:, others].T)
        order_high = np.lexsort(nodes[at_high][:, others].T)
        if not np.allclose(
            nodes[at_low[order_low]][:, others],
            nodes[at_high[order_high]][:, others],
            atol=tol,
        ):
            raise ValueError(
                f"the two ends of axis {axis} do not carry the same section, "
                "so gluing them would connect unrelated nodes."
            )
        relabel[at_high[order_high]] = relabel[at_low[order_low]]
    return relabel


def _wrap_periodic(
    nodes: np.ndarray, cells: np.ndarray, relabel: np.ndarray, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """Glue paired nodes, once the geometry says they are the same place."""
    gap = (
        float(np.max(np.abs(nodes - nodes[relabel]))) if scimba.xp.size(nodes) else 0.0
    )
    if gap > tol:
        raise ValueError(
            f"the identified nodes are up to {gap:.3g} apart, so this geometry "
            "is not periodic along the requested directions -- gluing it would "
            "fold the last layer of cells back on itself. A cylinder becomes "
            "periodic by being mapped onto a torus, not by being declared so."
        )
    kept, inverse = np.unique(relabel, return_inverse=True)
    return nodes[kept], np.asarray(inverse).ravel()[cells]


def _unstructured_product(
    mesh_a: Mesh,
    mesh_b: Mesh,
    order: int,
    ref_quad: Any,
    mapping: Any = None,
    periodic_directions: tuple[int, ...] = (),
    storage: bool | str | None = None,
) -> Mesh:
    """A product with at least one unstructured factor: an unstructured mesh."""
    nodes_a, cells_a = _stored_nodes_and_cells(mesh_a, order)
    nodes_b, cells_b = _stored_nodes_and_cells(mesh_b, order)

    # Node (i, j) is node i of A with node j of B, A slowest.
    count_b = nodes_b.shape[0]
    nodes = np.concatenate(
        [
            np.repeat(nodes_a, count_b, axis=0),
            np.tile(nodes_b, (nodes_a.shape[0], 1)),
        ],
        axis=1,
    )
    pairs = (cells_a[:, None, :, None] * count_b + cells_b[None, :, None, :]).reshape(
        cells_a.shape[0] * cells_b.shape[0], -1
    )
    cells = pairs[:, tensor_node_order(order, mesh_a.dim, mesh_b.dim).argsort()]

    # Paired on the product coordinates, glued after the mapping.
    relabel = _periodic_pairs(nodes, periodic_directions)
    if mapping is not None:
        nodes = np.asarray(mapping(scimba.xp.asarray(nodes)))
    if periodic_directions:
        nodes, cells = _wrap_periodic(nodes, cells, relabel)

    # A product with a surface factor is a surface (ambient != intrinsic dim).
    intrinsic = mesh_a.dim + mesh_b.dim
    if nodes.shape[1] != intrinsic:
        return ManifoldMesh(
            nodes=nodes,
            cells=cells,
            ref_quad=ref_quad,
            intrinsic_dim=intrinsic,
            order=order,
        )
    # The faces come out of the connectivity, in any dimension: the product's
    # cells are in tensor node order, which is all `_build_faces` needs.
    return UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=ref_quad, order=order, storage=storage
    )


def name_variables(mesh: Mesh, names: tuple[str, ...], sizes: tuple[int, ...]) -> Mesh:
    """Record the names of the product's coordinates, as a ``model_type``.

    ``names`` is underscore-joined (``"x_omega"``, ``"t_x"``) and checked as
    for the PINNs.

    Args:
        mesh: The product mesh, modified in place.
        names: One per factor, in order.
        sizes: How many coordinates each contributes.

    Returns:
        The mesh, so it chains.
    """
    check_model_type("_".join(names), name="names")
    mesh.model_type = "_".join(names)
    bounds, start = {}, 0
    for name, size in zip(names, sizes):
        bounds[name] = (start, start + size)
        start += size
    mesh.variable_bounds = bounds
    return mesh


def by_variables(mesh: Mesh, f: Callable) -> Callable:
    """Adapt ``f(x, omega)`` into the ``f(points)`` a projector calls.

    The order is the ``model_type``'s. The slice bounds are read once here, as
    plain integers.

    Args:
        mesh: A mesh passed through `name_variables`.
        f: Callable of one argument per name, each ``(..., size)``.

    Returns:
        A callable of the concatenated points.

    Raises:
        ValueError: If the mesh has no names.
    """
    if not getattr(mesh, "model_type", None):
        raise ValueError(
            "this mesh has no named variables; call `name_variables(mesh, "
            "('x', 'omega'), (2, 3))` first, or write the function of the "
            "concatenated points."
        )
    bounds = [mesh.variable_bounds[name] for name in mesh.model_type.split("_")]

    def of_points(points):
        return f(*(points[..., low:high] for low, high in bounds))

    return of_points


def tensor_mesh(
    mesh_a: Mesh,
    mesh_b: Mesh,
    mapping: Mapping | None = None,
    storage: bool | str | None = None,
    periodic_directions: tuple[int, ...] = (),
    names: tuple[str, ...] | None = None,
) -> Mesh:
    """The product of two meshes, as a mesh of the least structured kind.

    Args:
        mesh_a: First factor.
        mesh_b: Second factor.
        mapping: An extra `InvertibleFunction` on the product space, applied
            after the factors' maps (e.g. a curved tokamak).
        storage: Passed to the product's class, structured or not: None (the
            default) leaves the schemes to request what they read; ``True``,
            ``"faces"``... has it computed now.
        periodic_directions: Axes of the product (``0 .. dim_a - 1`` for the
            first factor) whose two ends are glued.
        names: Names of each factor's coordinates (``("x", "omega")``); see
            `name_variables` and `by_variables`.

    Returns:
        A mesh of dimension ``mesh_a.dim + mesh_b.dim``.

    Raises:
        NotImplementedError: For a pair of kinds not yet written, or for
            periodicity on a structured product.
    """

    def named(product):
        # Read by `TensorBasis` to pull a point back to the factors'
        # coordinates; host-side, like the names (not in the pytree).
        product.extra_mapping = mapping
        if names is None:
            return product
        # A factor contributes its ambient coordinates.
        sizes = (
            getattr(mesh_a, "ambient_dim", mesh_a.dim),
            getattr(mesh_b, "ambient_dim", mesh_b.dim),
        )
        return name_variables(product, tuple(names), sizes)

    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        BlockStructuredMesh,
    )

    if isinstance(mesh_a, BlockStructuredMesh) and isinstance(mesh_b, Mesh):
        if mapping is not None or periodic_directions or names is not None:
            raise NotImplementedError(
                "a block-structured section times a factor takes no extra map, "
                "periodicity or names: periodicity in the factor is its own "
                "extraction (basis.continuity.periodic_extraction)."
            )
        return ProductBlockMesh(mesh_a, mesh_b, storage)
    if isinstance(mesh_a, Mesh) and isinstance(mesh_b, Mesh):
        if periodic_directions:
            raise NotImplementedError(
                "a structured product has no node list to glue: its faces come "
                "from `n_cells`, so periodicity belongs to `Mesh` itself."
            )
        return named(_structured_product(mesh_a, mesh_b, mapping, storage))
    if isinstance(mesh_a, UnstructuredMesh) or isinstance(mesh_b, UnstructuredMesh):
        order = max(int(getattr(mesh_a, "order", 1)), int(getattr(mesh_b, "order", 1)))
        return named(
            _unstructured_product(
                mesh_a,
                mesh_b,
                order,
                _product_rule(mesh_a.ref_quad, mesh_b.ref_quad),
                mapping,
                tuple(periodic_directions),
                storage,
            )
        )
    raise NotImplementedError(
        f"the product of a {type(mesh_a).__name__} and a "
        f"{type(mesh_b).__name__} is not written yet. The rule is that the "
        "product takes the LEAST structured of the two kinds."
    )


class ProductBlockMesh(KeyEquality):
    """A block-structured section times a structured factor: one product per patch.

    Patch ``p`` is ``tensor_mesh(section.meshes[p], factor)``, a structured
    ``Mesh`` whose cells are ``K_a n_b + K_b``. The macro-mesh (adjacency,
    interfaces) is the section's: the factor is not cut into patches, so
    the product's interfaces are the section's interfaces times the factor,
    and a conforming container glues them by the section's extraction times
    the factor's (``ExtractionOperator.kron``). Strong gluing only: there
    are no interface traces (a weakly glued container refuses it).

    Args:
        section: The section's ``BlockStructuredMesh``.
        factor: The factor's structured ``Mesh`` (an angle).
        storage: Passed to every product patch.

    Attributes:
        section: The section.
        factor: The factor.
        macro: The section's macro-mesh.
        meshes: One product ``Mesh`` per patch.
    """

    def __init__(self, section: Any, factor: Mesh, storage: bool | str | None = None):
        self.section = section
        self.factor = factor
        self.macro = section.macro
        self.storage = storage
        self.inverse_expansion_order = section.inverse_expansion_order
        self.meshes = [tensor_mesh(m, factor, storage=storage) for m in section.meshes]
        for mesh in self.meshes:
            # As the section's patches: their faces lie on the reference boundary.
            mesh.wants_unit_cell_points = True
            mesh.inverse_expansion_order = self.inverse_expansion_order

    @property
    def dim(self) -> int:
        """Section dimension plus the factor's."""
        return int(self.macro.dim) + int(self.factor.dim)

    @property
    def n_interface_faces(self) -> int:
        """No interface face: the product is glued strongly only."""
        return 0

    def interface_traces(self, geometry: bool = True) -> NoReturn:
        """Refused: a product block mesh has no interface traces.

        Args:
            geometry: Unused.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "a product block mesh has no interface traces: glue its patches "
            "strongly (ConformingBlockStructuredFEscheme with the section's "
            "extraction times the factor's)."
        )

    def locate(self, points: Any, **kwargs: Any) -> tuple:
        """Patch, product cell and unit-cell point of each point.

        The section locates the section coordinates, the factor the rest.

        Args:
            points: ``(n, dim)`` physical points (section coordinates first).
            **kwargs: Passed to the section's locator.

        Returns:
            ``(patches, cells, x_hat, ok)``.
        """
        points = scimba.xp.atleast_2d(points)
        dim_a = int(self.macro.dim)
        patches, cells_a, x_hat_a, ok = self.section.locate(points[:, :dim_a], **kwargs)
        cells_b, x_hat_b, ok_b = self.factor.locate(points[:, dim_a:])
        n_b = int(np.prod(np.atleast_1d(self.factor.n_cells)))
        cells = cells_a * n_b + cells_b
        x_hat = scimba.xp.concatenate([x_hat_a, x_hat_b], axis=1)
        return patches, cells, x_hat, scimba.xp.logical_and(ok, ok_b)

    def _eq_key(self) -> tuple:
        """Value key: section, factor cells, rule and corners, storage."""
        key = getattr(self, "_identity_key", None)
        if key is None:
            corners = np.asarray(
                mapped_points(
                    self.factor.mapping,
                    scimba.xp.asarray(np.eye(int(self.factor.dim) + 1)[:, 1:]),
                )
            )
            key = (
                self.section,
                tuple(int(n) for n in np.atleast_1d(self.factor.n_cells)),
                self.factor.ref_quad,
                corners.tobytes(),
                self.storage,
            )
            self._identity_key = key
        return key
