"""Meshes moved by a displacement field or by the flow of a velocity field.

:func:`moved_mesh` gives the configuration ``x -> x + s u(x)`` as a mesh of
the same class and topology, and :func:`flowed_mesh` the image of the mesh
by ``n`` steps of a one-step flow (``Rk4Flow`` by default) of a velocity:

- ``Mesh``: the same grid, its mapping composed with
  :class:`~scimba_jax.mapping.displacement_map.DisplacedMap` (or
  :class:`~scimba_jax.mapping.displacement_map.FlowMap`): exact, and the
  space built on it keeps its DOF numbering;
- ``BlockStructuredMesh``: each patch mesh moved as above, by its own field;
- ``UnstructuredMesh``: new nodes, the field sampled on the reference
  lattice of degree ``max(geometric degree, field degree)`` of every cell
  (exact for a Lagrange field: the moved cell map is that polynomial).

The field is variables carrying ``dofsl`` (a continuous FE space: Lagrange,
B-splines) or a callable ``x -> (dim,)``.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
    cell_corners,
    number_lattice_nodes,
)
from scimba_jax.mapping.displacement_map import (
    DisplacedMap,
    FlowMap,
    default_flow,
    field_at_point,
)
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.utils.scimba_pytree import array_digest

__all__ = ["flowed_mesh", "moved_mesh"]


def _check_continuous(field: Any) -> None:
    """Refuse a broken (DG) field: it would tear the mesh."""
    if type(field).__name__ == "VariablesDG":
        raise ValueError(
            "a mesh is moved by a continuous field: a DG displacement is broken "
            "across faces and would tear the mesh."
        )


def _field_degree(field: Any, dim: int) -> int:
    """The polynomial degree per direction of a nodal field's cell basis, or 0."""
    basis = getattr(field, "trial_basis", None)
    if basis is None:
        return 0
    return round(int(basis.nb_basis) ** (1.0 / dim)) - 1


def _lattice(order: int, dim: int) -> np.ndarray:
    """``(order+1)^dim`` equispaced unit-cell points, first axis slowest."""
    t = np.arange(order + 1) / order
    return np.array(list(itertools.product(t, repeat=dim)), dtype=float)


def _sample(mesh: Any, field: Any, y: np.ndarray) -> tuple:
    """Positions ``x`` and field values at the unit-cell points ``y`` of every cell."""
    cells = scimba.xp.arange(mesh.n_cells_total)
    y = scimba.xp.asarray(y)
    on_mesh = getattr(field, "mesh", None) is mesh

    def one_cell(field, c):
        x = scimba.vmap(lambda p: mesh._cell_forward(c)(p))(y)
        if on_mesh:
            values = scimba.vmap(
                lambda p: type(field).evaluate_at_unit_point_pure(
                    field, field.dofsl, c, p
                )
            )(y)
        else:
            values = scimba.vmap(lambda p: field_at_point(field, p))(x)
        return x, values

    if hasattr(field, "tree_flatten"):
        run = scimba.jit(scimba.vmap(one_cell, in_axes=(None, 0)))
        x, values = run(field, cells)
    else:  # a plain callable: closed over
        x, values = scimba.jit(scimba.vmap(lambda c: one_cell(field, c)))(cells)
    return np.asarray(x), np.asarray(values)


def _remap_boundary_groups(source: Any, target: Any) -> None:
    """Name the target's boundary faces after the source's, by (cell, local face)."""
    dim = int(source.dim)
    external = np.asarray(target.external_faces_idx)
    face_of = np.full(target.n_cells_total * 2 * dim, -1, dtype=np.intp)
    face_of[
        np.asarray(target.faces_left)[external] * 2 * dim
        + np.asarray(target.faces_left_edge)[external]
    ] = external
    for name, faces in source.boundary_groups.items():
        faces = np.asarray(faces)
        cells = np.asarray(source.faces_left)[faces]
        local = np.asarray(source.faces_left_edge)[faces]
        target.label_boundary(name, face_of[cells * 2 * dim + local])


def _moved_unstructured(mesh: UnstructuredMesh, motion: Any, order: int | None):
    """New nodes: ``motion(y)``, the moved positions on each cell's lattice ``y``."""
    p, dim = int(mesh.order), int(mesh.dim)
    q = int(order) if order is not None else p
    flat = motion(_lattice(q, dim))
    if q == p:
        cells = np.asarray(mesh.cells)
        nodes = np.array(mesh.nodes, dtype=float, copy=True)
        nodes[cells.reshape(-1)] = flat.reshape(-1, flat.shape[-1])
        gap = float(np.max(np.linalg.norm(flat - nodes[cells], axis=-1), initial=0.0))
    else:
        corners = cell_corners(mesh.cells, p, dim)
        cells, _, owner = number_lattice_nodes(corners, dim, q)
        nodes = flat[owner[:, 0], owner[:, 1]]
        gap = float(np.max(np.linalg.norm(flat - nodes[cells], axis=-1), initial=0.0))
    size = float(np.max(np.ptp(nodes, axis=0)))
    if gap > 1e-8 * size:
        raise ValueError(
            f"the moved cells disagree by {gap:.1e} on shared nodes: the "
            "displacement is not continuous across the cells."
        )
    moved = type(mesh)(
        nodes,
        cells,
        mesh.ref_quad,
        order=q,
        exact_hessian=mesh.exact_hessian,
        storage=mesh.storage,
        build_faces=mesh.faces_are_built,
        intrinsic_dim=dim,
        locator=mesh.locator_strategy,
    )
    for name, group in mesh.cell_groups.items():
        moved.label_cells(name, group)
    if mesh.boundary_groups and mesh.faces_are_built:
        if q == p:
            moved.boundary_groups = dict(mesh.boundary_groups)
        else:
            _remap_boundary_groups(mesh, moved)
    return moved


def _structured_like(mesh: Mesh, mapping: Mapping) -> Mesh:
    """A ``Mesh`` of the same grid under another mapping, its regions kept."""
    moved = Mesh(
        dim=mesh.dim,
        n_cells=tuple(int(n) for n in mesh.n_cells),
        ref_quad=mesh.ref_quad,
        mapping=mapping,
        is_identity_mapping=False,
        storage=mesh.storage,
    )
    moved.wants_unit_cell_points = mesh.wants_unit_cell_points
    moved.inverse_expansion_order = mesh.inverse_expansion_order
    for name, group in mesh.cell_groups.items():
        moved.label_cells(name, group)
    return moved


def _moved_block(block: BlockStructuredMesh, patch_meshes: list, key: Any):
    """The container with other patch meshes, the topology kept."""
    moved = copy.copy(block)
    moved.meshes = patch_meshes
    for mesh in patch_meshes:
        mesh.wants_unit_cell_points = True
        mesh.inverse_expansion_order = block.inverse_expansion_order
        mesh.fill_face_expansion()
    moved._geometry_key = key
    moved._identity_key = None
    return moved


def _digest(field: Any) -> str:
    """A value key of a field's arrays (its DOFs), or of the callable itself."""
    leaves = scimba.tree_util.tree_leaves(field)
    if not leaves:
        return repr(id(field))
    return array_digest([np.asarray(leaf) for leaf in leaves])


def moved_mesh(
    mesh: Any, field: Any, scale: float = 1.0, order: int | None = None
) -> Any:
    """The mesh moved by ``x -> x + scale * u(x)``, same class and topology.

    Args:
        mesh: A ``Mesh``, ``BlockStructuredMesh`` or ``UnstructuredMesh``.
        field: The displacement: variables with ``dofsl`` (continuous, a
            broken field is refused) or a callable ``x -> (dim,)``; on a block
            mesh, one per patch (a list) or one callable for all.
        scale: Factor on the displacement.
        order: Geometric degree of a moved ``UnstructuredMesh``; by default
            the larger of the mesh's and the field's.

    Returns:
        The moved mesh.

    Raises:
        TypeError: For another mesh class.
    """
    if isinstance(mesh, BlockStructuredMesh):
        fields = (
            field if isinstance(field, (list, tuple)) else [field] * len(mesh.meshes)
        )
        for f in fields:
            _check_continuous(f)
        patches = [
            _structured_like(m, Mapping([DisplacedMap(m, f, scale)]))
            for m, f in zip(mesh.meshes, fields)
        ]
        return _moved_block(mesh, patches, ("moved", scale, *map(_digest, fields)))
    _check_continuous(field)
    if isinstance(mesh, Mesh):
        return _structured_like(mesh, Mapping([DisplacedMap(mesh, field, scale)]))
    if isinstance(mesh, UnstructuredMesh):
        dim = int(mesh.dim)
        q = max(int(mesh.order), _field_degree(field, dim)) if order is None else order

        def motion(y):
            x, values = _sample(mesh, field, y)
            return x + scale * values

        return _moved_unstructured(mesh, motion, q)
    raise TypeError(f"moved_mesh does not know {type(mesh).__name__}.")


def flowed_mesh(
    mesh: Any, velocity: Any, dt: float, n_steps: int = 1, flow: Any = None
) -> Any:
    """The image of the mesh by ``n_steps`` steps of a flow of ``velocity``.

    Args:
        mesh: A ``Mesh``, ``BlockStructuredMesh`` or ``UnstructuredMesh``.
        velocity: Variables with ``dofsl`` (located evaluation) or a callable
            ``x -> (dim,)``.
        dt: Time step.
        n_steps: Number of steps.
        flow: A one-step flow of the points (any ``_OneStepFlow``); by default
            ``Rk4Flow`` of ``velocity`` with step ``dt``.

    Returns:
        The moved mesh: nodes carried by the flow on an ``UnstructuredMesh``,
        the flow composed with the mapping on structured meshes.

    Raises:
        TypeError: For another mesh class.
    """
    _check_continuous(velocity)
    ambient = int(getattr(mesh, "ambient_dim", None) or getattr(mesh, "dim", 0))
    if isinstance(mesh, BlockStructuredMesh):
        ambient = int(mesh.macro.dim)
    motion = FlowMap(flow or default_flow(ambient, velocity, dt), n_steps)
    if isinstance(mesh, BlockStructuredMesh):
        patches = [
            _structured_like(m, Mapping(list(m.mapping.mappings) + [motion]))
            for m in mesh.meshes
        ]
        return _moved_block(mesh, patches, ("flowed", dt, n_steps, _digest(velocity)))
    if isinstance(mesh, Mesh):
        return _structured_like(mesh, Mapping(list(mesh.mapping.mappings) + [motion]))
    if isinstance(mesh, UnstructuredMesh):
        carry = scimba.jit(scimba.vmap(lambda m, x: m(x), in_axes=(None, 0)))

        def moved_points(y):
            x, _ = _sample(mesh, lambda z: z, y)
            shape = x.shape
            out = carry(motion, scimba.xp.asarray(x.reshape(-1, shape[-1])))
            return np.asarray(out).reshape(shape)

        return _moved_unstructured(mesh, moved_points, int(mesh.order))
    raise TypeError(f"flowed_mesh does not know {type(mesh).__name__}.")
