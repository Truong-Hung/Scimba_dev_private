"""Quadrilateral and hexahedral Gmsh meshes of a few shapes, with named groups.

Each builder makes a Gmsh model, meshes it at the requested geometric degree
and reads it back through :func:`gmsh_io.from_gmsh_model` (the file parser),
optionally saving the ``.msh``. Needs the optional ``gmsh`` package (extra
``mesh``). Physical groups name the sides (``"outer"``, ``"hole"``, ...) and
the domain, so a boundary condition refers to a side by name.

Two kinds: recombined unstructured quads (and their extrusion into hexahedra),
and transfinite O-grids, whose ``n = 1`` gives one element per block, the
macro-mesh of a ``BlockStructuredMesh`` (:meth:`GmshMesh.macro_mesh`).
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from typing import Any

from scimba_jax.linear_approximation.meshes.gmsh_io import (
    GmshMesh,
    from_gmsh_model,
    read_gmsh_simplices,
)
from scimba_jax.mapping.macro_mesh import (
    _apply_quad_mesh_options,
    _gmsh_chatter_as_warnings,
    _gmsh_session,
)


def _finish(
    gmsh: Any,
    dim: int,
    order: int,
    path: str | None,
    label: str,
    optimize: bool = False,
    subdivide: bool | str = False,
) -> GmshMesh:
    """Mesh, raise the degree, optionally save, read back.

    ``subdivide``: ``True`` splits the simplices with Gmsh (new boundary nodes
    on the curved surfaces), ``"affine"`` with :func:`split_simplices` (new
    nodes at the midpoints and centroids; at order 2 through the maps of
    Gmsh's quadratic tetrahedra, :func:`curve_split`).
    """
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
    if subdivide == "affine":
        if order not in (1, 2) or (order == 2 and dim != 3):
            raise ValueError("a split of simplices takes order 1, or 2 in 3D.")
        with _gmsh_chatter_as_warnings(label):
            gmsh.model.mesh.generate(dim)
            if order == 2:
                # quadratic tetrahedra on the curved surface, kept valid
                gmsh.model.mesh.setOrder(2)
                gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)
                gmsh.model.mesh.optimize("HighOrder")
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        with tempfile.TemporaryDirectory() as folder:
            simplex_path = os.path.join(folder, "simplices.msh")
            gmsh.write(simplex_path)
            if path is not None:
                shutil.copyfile(simplex_path, os.fspath(path))
            return read_gmsh_simplices(simplex_path)
    with _gmsh_chatter_as_warnings(label):
        gmsh.model.mesh.generate(dim)
        simplices = _simplices(gmsh, dim) if subdivide else None
        if subdivide:
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)
            gmsh.model.mesh.refine()
    if order > 1:
        gmsh.model.mesh.setOrder(order)
        if optimize:
            # Curved boundary quads can come out distorted; keep det J > 0.
            gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)
            gmsh.model.mesh.optimize("HighOrder")
    mesh = from_gmsh_model()
    mesh.simplices = simplices
    if path is not None:
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(os.fspath(path))
    return mesh


def _simplices(gmsh: Any, dim: int) -> Any:
    """The vertex coordinates ``(n, dim + 1, dim)`` of the simplices just meshed."""
    import numpy as np

    kind = 4 if dim == 3 else 2  # 4-node tetrahedra, 3-node triangles
    _, tags = gmsh.model.mesh.getElementsByType(kind)
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    where = np.empty(int(node_tags.max()) + 1, dtype=np.int64)
    where[node_tags] = np.arange(node_tags.shape[0])
    points = np.asarray(coords).reshape(-1, 3)[:, :dim]
    return points[where[np.asarray(tags).reshape(-1, dim + 1)]]


def _name(gmsh: Any, dim: int, tags: list[int], name: str) -> None:
    gmsh.model.addPhysicalGroup(dim, list(tags), name=name)


def gmsh_quad_disk(
    radius: float = 1.0,
    mesh_size: float = 0.3,
    order: int = 1,
    hole: float | None = None,
    path: str | None = None,
) -> GmshMesh:
    """A disk (or an annulus) of recombined unstructured quads.

    Groups: ``"outer"`` (the circle), ``"inner"`` (the hole's circle) and
    ``"domain"``.

    Args:
        radius: Disk radius.
        mesh_size: Target cell size.
        order: Geometric degree (2: curved cells on the circles).
        hole: Radius of a concentric hole (an annulus), or None.
        path: Save the ``.msh`` there too.

    Returns:
        The mesh.
    """
    with _gmsh_session("quad_disk", "gmsh_quad_disk") as gmsh:
        occ = gmsh.model.occ
        disk = occ.addDisk(0.0, 0.0, 0.0, radius, radius)
        if hole is not None:
            inner = occ.addDisk(0.0, 0.0, 0.0, hole, hole)
            disk = occ.cut([(2, disk)], [(2, inner)])[0][0][1]
        occ.synchronize()
        curves = [
            abs(t) for _, t in gmsh.model.getBoundary([(2, disk)], oriented=False)
        ]
        # The outer circle is the longer one.
        split = math.pi * (radius + (hole or 0.0))
        outer = [c for c in curves if occ.getMass(1, c) > split]
        _name(gmsh, 1, outer, "outer")
        if hole is not None:
            _name(gmsh, 1, [c for c in curves if c not in outer], "inner")
        _name(gmsh, 2, [disk], "domain")
        _apply_quad_mesh_options(mesh_size)
        return _finish(gmsh, 2, order, path, f"quad disk, h={mesh_size:g}", True)


def gmsh_quad_square_with_hole(
    half_side: float = 1.0,
    hole: float = 0.4,
    mesh_size: float = 0.3,
    order: int = 1,
    path: str | None = None,
) -> GmshMesh:
    """The square ``[-a, a]^2`` minus a centred disk, recombined quads.

    Groups: ``"west"``, ``"east"``, ``"south"``, ``"north"``, ``"hole"`` and
    ``"domain"``.

    Args:
        half_side: Half the side ``a`` of the square.
        hole: Radius of the hole.
        mesh_size: Target cell size.
        order: Geometric degree.
        path: Save the ``.msh`` there too.

    Returns:
        The mesh.
    """
    a = half_side
    with _gmsh_session("square_with_hole", "gmsh_quad_square_with_hole") as gmsh:
        occ = gmsh.model.occ
        square = occ.addRectangle(-a, -a, 0.0, 2 * a, 2 * a)
        disk = occ.addDisk(0.0, 0.0, 0.0, hole, hole)
        surface = occ.cut([(2, square)], [(2, disk)])[0][0][1]
        occ.synchronize()
        sides = {"west": [], "east": [], "south": [], "north": [], "hole": []}
        for _, curve in gmsh.model.getBoundary([(2, surface)], oriented=False):
            x, y, _ = occ.getCenterOfMass(1, abs(curve))
            key = (
                "west"
                if x < -0.999 * a
                else "east"
                if x > 0.999 * a
                else "south"
                if y < -0.999 * a
                else "north"
                if y > 0.999 * a
                else "hole"
            )
            sides[key].append(abs(curve))
        for name, tags in sides.items():
            _name(gmsh, 1, tags, name)
        _name(gmsh, 2, [surface], "domain")
        _apply_quad_mesh_options(mesh_size)
        return _finish(gmsh, 2, order, path, f"square with hole, h={mesh_size:g}", True)


def gmsh_hex_cylinder(
    radius: float = 1.0,
    height: float = 1.0,
    mesh_size: float = 0.4,
    n_layers: int = 2,
    order: int = 1,
    path: str | None = None,
) -> GmshMesh:
    """A cylinder of hexahedra: recombined quads on the disk, extruded in layers.

    Groups: ``"bottom"``, ``"top"``, ``"side"`` and ``"domain"``.

    Args:
        radius: Cylinder radius.
        height: Cylinder height (axis ``z``, from 0).
        mesh_size: Target cell size on the disk.
        n_layers: Number of hexahedra along the axis.
        order: Geometric degree.
        path: Save the ``.msh`` there too.

    Returns:
        The mesh.
    """
    with _gmsh_session("hex_cylinder", "gmsh_hex_cylinder") as gmsh:
        occ = gmsh.model.occ
        disk = occ.addDisk(0.0, 0.0, 0.0, radius, radius)
        out = occ.extrude(
            [(2, disk)], 0.0, 0.0, height, numElements=[n_layers], recombine=True
        )
        occ.synchronize()
        top = [t for d, t in out if d == 2]
        volume = [t for d, t in out if d == 3]
        _name(gmsh, 2, [disk], "bottom")
        _name(gmsh, 2, top[:1], "top")
        _name(gmsh, 2, top[1:], "side")
        _name(gmsh, 3, volume, "domain")
        _apply_quad_mesh_options(mesh_size)
        return _finish(gmsh, 3, order, path, f"hex cylinder, h={mesh_size:g}")


def _octet_truss_segments() -> list[tuple[Any, Any, bool]]:
    """The 36 struts of the unit octet-truss cell: end points, on a cube face?."""
    import itertools

    import numpy as np

    centres = [
        np.array(p, dtype=float)
        for p in [
            (0.5, 0.5, 0),
            (0.5, 0.5, 1),
            (0.5, 0, 0.5),
            (0.5, 1, 0.5),
            (0, 0.5, 0.5),
            (1, 0.5, 0.5),
        ]
    ]
    corners = [np.array(p, dtype=float) for p in itertools.product([0, 1], repeat=3)]
    nodes = centres + corners
    target = math.sqrt(0.5)

    def is_corner(p):
        return bool(np.isin(p, (0.0, 1.0)).all())

    # A strut with a corner end lies in a face of the cube (half diagonal).
    return [
        (a, b, is_corner(a) or is_corner(b))
        for a, b in itertools.combinations(nodes, 2)
        if abs(float(np.linalg.norm(a - b)) - target) < 1e-9
    ]


def gmsh_hex_octet_truss(
    strut_radius: float = 0.1,
    cell_size: float = 1.0,
    mesh_size: float = 0.1,
    order: int = 1,
    path: str | None = None,
    face_strut_radius: float | None = None,
) -> GmshMesh:
    """A periodic octet-truss cell meshed with hexahedra only.

    The struts (cylinders of radius ``strut_radius`` along the 36 octet edges,
    :func:`_octet_truss_segments`) are fused and cut to the cube of side
    ``cell_size``; the void is not meshed. Opposite faces carry matching
    meshes (Gmsh periodic surfaces, so each node of a face has its translate
    on the opposite face), and the tetrahedral mesh is split into hexahedra
    (one tetrahedron into four). Groups: ``"domain"`` (the struts) and the six
    faces ``"xmin"``, ``"xmax"``, ``"ymin"``, ``"ymax"``, ``"zmin"``,
    ``"zmax"``. The tetrahedra are kept as ``mesh.simplices``.

    Args:
        strut_radius: Radius of the 12 struts inside the cell (the edges of
            the octahedron of face centres), absolute.
        cell_size: Side of the cubic cell, from the origin.
        mesh_size: Target edge length of the tetrahedra (the hexahedra have
            half of it).
        order: Geometric degree.
        path: Save the ``.msh`` there too.
        face_strut_radius: Radius of the 24 half diagonals lying in the faces
            of the cube (each shared by two cells); ``None`` for
            ``strut_radius``.

    Returns:
        The mesh.

    Raises:
        ValueError: If a face of the cube has no periodic twin.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    if face_strut_radius is None:
        face_strut_radius = strut_radius
    with _gmsh_session("hex_octet_truss", "gmsh_hex_octet_truss") as gmsh:
        occ = gmsh.model.occ
        scale = float(cell_size)
        cylinders = []
        for a, b, on_face in _octet_truss_segments():
            axis = (b - a) * scale
            length = float(np.linalg.norm(axis))
            unit = axis / length
            # The cylinder's seam (OCC: local x axis) goes to the coordinate
            # axis the strut is perpendicular to, so opposite faces match.
            seam = np.eye(3)[int(np.argmin(np.abs(unit)))]
            frame = np.stack([seam, np.cross(unit, seam), unit], axis=1)
            half = 0.5 * length + 0.3 * scale  # past the ends: flat cut by the cube
            tag = occ.addCylinder(
                0.0,
                0.0,
                -half,
                0.0,
                0.0,
                2.0 * half,
                face_strut_radius if on_face else strut_radius,
            )
            turn = Rotation.from_matrix(frame).as_rotvec()
            if np.linalg.norm(turn) > 1e-12:
                occ.rotate(
                    [(3, tag)],
                    0.0,
                    0.0,
                    0.0,
                    *(turn / np.linalg.norm(turn)),
                    float(np.linalg.norm(turn)),
                )
            occ.translate([(3, tag)], *(0.5 * (a + b) * scale))
            cylinders.append((3, tag))
        box = occ.addBox(0.0, 0.0, 0.0, scale, scale, scale)
        fused, _ = occ.fuse(cylinders[:1], cylinders[1:])
        occ.intersect(fused, [(3, box)])
        occ.synchronize()
        volumes = [t for _, t in gmsh.model.getEntities(3)]
        _name(gmsh, 3, volumes, "domain")
        tol = 1e-5 * scale
        surfaces = [t for _, t in gmsh.model.getEntities(2)]
        boxes = {t: np.array(gmsh.model.getBoundingBox(2, t)) for t in surfaces}
        for axis, letter in enumerate("xyz"):
            ends = {}
            for end, coordinate in (("min", 0.0), ("max", scale)):
                ends[end] = [
                    t
                    for t, bb in boxes.items()
                    if abs(bb[axis] - coordinate) < tol
                    and abs(bb[3 + axis] - coordinate) < tol
                ]
                _name(gmsh, 2, ends[end], f"{letter}{end}")
            shift = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            shift[(3, 7, 11)[axis]] = scale
            centres = {
                t: np.array(occ.getCenterOfMass(2, t))
                for t in ends["min"] + ends["max"]
            }
            for t in ends["max"]:
                target = centres[t].copy()
                target[axis] = 0.0
                twins = [
                    m for m in ends["min"] if np.linalg.norm(centres[m] - target) < tol
                ]
                if len(twins) != 1:
                    raise ValueError(
                        f"no periodic twin for face {t} along axis {letter}"
                    )
                gmsh.model.mesh.setPeriodic(2, [t], twins, shift)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        return _finish(
            gmsh,
            3,
            order,
            path,
            f"octet truss, h={mesh_size:g}",
            subdivide=True,
        )


def gmsh_hex_from_surface(
    vertices: Any,
    triangles: Any,
    mesh_size: float,
    feature_angle: float = 40.0,
    path: str | None = None,
    order: int = 1,
) -> GmshMesh:
    """The volume inside a closed triangulated surface, meshed with hexahedra.

    The triangles become a discrete Gmsh surface, split into patches at the
    edges sharper than ``feature_angle`` and reparametrised
    (``classifySurfaces`` + ``createGeometry``), so the surface is remeshed at
    ``mesh_size`` (coarser or finer than the input) on the input shape. The
    volume is meshed with tetrahedra, split into hexahedra by
    :func:`~.gmsh_io.split_simplices` (one tetrahedron into four, the new
    nodes at the midpoints and centroids, so no cell folds; order 1;
    ``mesh.simplices`` keeps the tetrahedra). Groups: ``"surface"`` (the
    whole boundary) and ``"domain"``.

    ``order=2``: Gmsh makes the tetrahedra quadratic (edge nodes on the
    reparametrised surface, then its high-order optimisation, which keeps the
    elements valid) and the split follows their maps
    (:func:`~.gmsh_io.curve_split`): hexahedra of degree 2 whose boundary
    faces are curved on the surface.

    Args:
        vertices: ``(n_vertices, 3)`` coordinates.
        triangles: ``(n_triangles, 3)`` vertex indices (from 0) of a closed,
            manifold, non self-intersecting surface.
        mesh_size: Target edge length of the tetrahedra (the hexahedra have
            half of it).
        feature_angle: Angle (degrees) between the normals of two triangles
            above which their common edge is kept as a sharp edge.
        path: Save the tetrahedral ``.msh`` there too.
        order: Geometric degree of the hexahedra, 1 (straight) or 2 (curved).

    Returns:
        The mesh.

    Raises:
        ValueError: If ``triangles`` is not ``(n, 3)`` or some edge is not
            shared by exactly two triangles (a surface with holes, or a
            non-manifold one).
    """
    import numpy as np

    points = np.asarray(vertices, dtype=float)
    faces = np.asarray(triangles, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or points.shape[-1] != 3:
        raise ValueError(
            "gmsh_hex_from_surface needs (n, 3) vertices and (n, 3) triangles."
        )
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if (counts != 2).any():
        raise ValueError(
            f"the surface is not closed and manifold: {int((counts != 2).sum())} "
            "edges are not shared by exactly two triangles."
        )
    with _gmsh_session("hex_from_surface", "gmsh_hex_from_surface") as gmsh:
        model = gmsh.model
        surface = model.addDiscreteEntity(2)
        model.mesh.addNodes(
            2, surface, np.arange(1, points.shape[0] + 1), points.reshape(-1)
        )
        model.mesh.addElementsByType(surface, 2, [], (faces + 1).reshape(-1))
        model.mesh.removeDuplicateNodes()
        with _gmsh_chatter_as_warnings("surface classification"):
            model.mesh.classifySurfaces(
                math.radians(feature_angle), True, True, math.pi
            )
            model.mesh.createGeometry()
        patches = [t for _, t in model.getEntities(2)]
        loop = model.geo.addSurfaceLoop(patches)
        volume = model.geo.addVolume([loop])
        model.geo.synchronize()
        _name(gmsh, 2, patches, "surface")
        _name(gmsh, 3, [volume], "domain")
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        return _finish(
            gmsh,
            3,
            order,
            path,
            f"surface fill, h={mesh_size:g}",
            subdivide="affine",
        )


class _Edges:
    """Geo-kernel curves keyed by their end points, oriented on request."""

    def __init__(self, geo: Any):
        self.geo = geo
        self.tags: dict[tuple[int, int], int] = {}

    def line(self, a: int, b: int) -> None:
        self.tags[(a, b)] = self.geo.addLine(a, b)

    def arc(self, a: int, centre: int, b: int) -> None:
        self.tags[(a, b)] = self.geo.addCircleArc(a, centre, b)

    def __call__(self, a: int, b: int) -> int:
        return self.tags[(a, b)] if (a, b) in self.tags else -self.tags[(b, a)]

    def loop(self, corners: list[int]) -> int:
        n = len(corners)
        return self.geo.addCurveLoop(
            [self(corners[i], corners[(i + 1) % n]) for i in range(n)]
        )


def gmsh_ogrid_disk(
    radius: float = 1.0,
    inner: float = 0.5,
    n: int = 2,
    order: int = 2,
    hole: bool = False,
    path: str | None = None,
) -> GmshMesh:
    """The transfinite O-grid disk (a square and four petals), or its annulus.

    ``hole=True`` removes the central block and makes the inner square a
    circle of radius ``inner`` (an annulus of four blocks). ``n = 1``: one
    element per block, the macro-mesh of a block-structured mesh. Groups:
    ``"outer"``, ``"inner"`` (annulus) and ``"domain"``.

    Args:
        radius: Outer radius.
        inner: Half-side of the central square, or the hole's radius.
        n: Cells per block edge.
        order: Geometric degree.
        hole: Annulus instead of disk.
        path: Save the ``.msh`` there too.

    Returns:
        The mesh.
    """
    with _gmsh_session("ogrid_disk", "gmsh_ogrid_disk") as gmsh:
        geo = gmsh.model.geo
        centre = geo.addPoint(0.0, 0.0, 0.0)
        angles = [math.pi / 4 + k * math.pi / 2 for k in range(4)]
        scale = inner if hole else inner * math.sqrt(2.0)
        core = [
            geo.addPoint(scale * math.cos(t), scale * math.sin(t), 0.0) for t in angles
        ]
        rim = [
            geo.addPoint(radius * math.cos(t), radius * math.sin(t), 0.0)
            for t in angles
        ]
        edges = _Edges(geo)
        for k in range(4):
            if hole:
                edges.arc(core[k], centre, core[(k + 1) % 4])
            else:
                edges.line(core[k], core[(k + 1) % 4])
            edges.arc(rim[k], centre, rim[(k + 1) % 4])
            edges.line(core[k], rim[k])
        blocks = [] if hole else [core]
        blocks += [
            [core[k], core[(k + 1) % 4], rim[(k + 1) % 4], rim[k]] for k in range(4)
        ]
        surfaces = []
        for corners in blocks:
            surface = geo.addPlaneSurface([edges.loop(corners)])
            surfaces.append((surface, corners))
        for tag in edges.tags.values():
            geo.mesh.setTransfiniteCurve(tag, n + 1)
        for surface, corners in surfaces:
            geo.mesh.setTransfiniteSurface(surface, "Left", corners)
            geo.mesh.setRecombine(2, surface)
        geo.synchronize()
        _name(
            gmsh, 1, [abs(edges(rim[k], rim[(k + 1) % 4])) for k in range(4)], "outer"
        )
        if hole:
            inner_arcs = [abs(edges(core[k], core[(k + 1) % 4])) for k in range(4)]
            _name(gmsh, 1, inner_arcs, "inner")
        _name(gmsh, 2, [s for s, _ in surfaces], "domain")
        return _finish(gmsh, 2, order, path, f"O-grid disk, n={n}")


def gmsh_ogrid_ball(
    radius: float = 1.0,
    inner: float = 0.5,
    n: int = 2,
    order: int = 2,
    path: str | None = None,
) -> GmshMesh:
    """The transfinite O-grid ball: a central cube and six shell blocks.

    The sphere patches are bounded by great-circle arcs and lie on the sphere.
    ``n = 1``: one element per block. Groups: ``"sphere"`` and ``"domain"``.

    Args:
        radius: Ball radius.
        inner: Half-side of the central cube.
        n: Cells per block edge.
        order: Geometric degree (2: curved cells on the sphere).
        path: Save the ``.msh`` there too.

    Returns:
        The mesh.
    """
    with _gmsh_session("ogrid_ball", "gmsh_ogrid_ball") as gmsh:
        geo = gmsh.model.geo
        centre = geo.addPoint(0.0, 0.0, 0.0)
        signs = [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        shell = radius / math.sqrt(3.0)
        cube = {s: geo.addPoint(*(inner * c for c in s)) for s in signs}
        rim = {s: geo.addPoint(*(shell * c for c in s)) for s in signs}
        edges = _Edges(geo)
        for s in signs:
            edges.line(cube[s], rim[s])
            for axis in range(3):
                if s[axis] < 0:
                    t = tuple(-c if a == axis else c for a, c in enumerate(s))
                    edges.line(cube[s], cube[t])
                    edges.arc(rim[s], centre, rim[t])

        def face(points: dict, axis: int, sign: int) -> list[int]:
            """The four corners of a cube face, in cyclic order."""
            u, v = [a for a in range(3) if a != axis]
            cycle = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            out = []
            for cu, cv in cycle:
                s = [0, 0, 0]
                s[axis], s[u], s[v] = sign, cu, cv
                out.append(points[tuple(s)])
            return out

        def side(axis: int, sign: int, k: int) -> int:
            """The radial surface on edge ``k`` of a cube face (shared, built once)."""
            a, b = face(cube, axis, sign)[k], face(cube, axis, sign)[(k + 1) % 4]
            key = tuple(sorted((a, b)))
            if key not in radial:
                ra, rb = face(rim, axis, sign)[k], face(rim, axis, sign)[(k + 1) % 4]
                radial[key] = geo.addSurfaceFilling([edges.loop([a, b, rb, ra])])
            return radial[key]

        radial: dict[tuple[int, int], int] = {}
        inner_faces, outer_faces, volumes = {}, [], []
        for axis in range(3):
            for sign in (-1, 1):
                inner_faces[(axis, sign)] = geo.addPlaneSurface(
                    [edges.loop(face(cube, axis, sign))]
                )
        core = geo.addVolume([geo.addSurfaceLoop(list(inner_faces.values()))])
        volumes.append(core)
        for axis in range(3):
            for sign in (-1, 1):
                patch = geo.addSurfaceFilling(
                    [edges.loop(face(rim, axis, sign))], sphereCenterTag=centre
                )
                outer_faces.append(patch)
                walls = [side(axis, sign, k) for k in range(4)]
                loop = geo.addSurfaceLoop([inner_faces[(axis, sign)], patch, *walls])
                volumes.append(geo.addVolume([loop]))
        for tag in edges.tags.values():
            geo.mesh.setTransfiniteCurve(tag, n + 1)
        for surface in [*inner_faces.values(), *outer_faces, *radial.values()]:
            geo.mesh.setTransfiniteSurface(surface)
            geo.mesh.setRecombine(2, surface)
        for volume in volumes:
            geo.mesh.setTransfiniteVolume(volume)
        geo.synchronize()
        _name(gmsh, 2, outer_faces, "sphere")
        _name(gmsh, 3, volumes, "domain")
        return _finish(gmsh, 3, order, path, f"O-grid ball, n={n}")


def mesh_geo_file(
    path: str | os.PathLike,
    order: int = 1,
    one_element_per_block: bool = False,
    save: str | None = None,
    optimize: bool = False,
) -> GmshMesh:
    """Mesh a Gmsh ``.geo`` (or any file Gmsh opens) and read the result.

    The model must produce quads or hexahedra (``Recombine``, transfinite or
    extruded with ``Recombine``) and, if it has physical groups, one for the
    domain.

    Args:
        path: The geometry file.
        order: Geometric degree.
        one_element_per_block: Override every curve's node count to 2, so a
            model of transfinite blocks gives one element per block (the
            macro-mesh of a block-structured mesh, :meth:`GmshMesh.macro_mesh`).
        save: Save the ``.msh`` there too.
        optimize: Gmsh's high-order optimisation after raising the degree
            (moves the curved nodes of distorted cells; leave it off for
            transfinite blocks).

    Returns:
        The mesh.
    """
    with _gmsh_session("geo_file", "mesh_geo_file") as gmsh:
        gmsh.open(os.fspath(path))
        if one_element_per_block:
            for _, curve in gmsh.model.getEntities(1):
                gmsh.model.mesh.setTransfiniteCurve(curve, 2)
        dim = gmsh.model.getDimension()
        return _finish(gmsh, dim, order, save, os.path.basename(path), optimize)


def gmsh_available() -> bool:
    """Whether the optional ``gmsh`` package is importable.

    Returns:
        True when the builders of this module can run.
    """
    try:
        import gmsh  # noqa: F401
    except ImportError:
        return False
    return True
