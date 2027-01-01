# meshes: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### block_structured_mesh.py: `_segment_faces_and_caps`
- A segment end inside a side is a C^0 line of that patch (cap 0 at that
  break of the side's tangential axis). A capped break inside a segment is
  capped on the other side too, until nothing changes. The two sides of a
  segment must carry the same breaks up to the affine change of parameter.

### cartesian_mesh.py: `_rectilinear_mapping`
- The ``[0, 1]^dim -> box`` map, piecewise affine per axis, memoized by ``axes``.

- Logical cell ``i`` of axis ``a`` goes to ``[axes[a][i], axes[a][i + 1]]``,
  as a sum of clipped ramps.

### cell_maps.py: `_morton`
- For ``r = 2^k`` the index interleaves the bits of ``(i, j)``, ``i``'s bit
  first at each level, so that sub-cell ``(i, j)`` of the level ``2r`` is
  child ``2 b_i + b_j`` of the level-``r`` sub-cell ``(i // 2, j // 2)``:
  the ``4 c + a`` convention of ``refine_lagrange_cells``. Row-major for
  another ``r``.

### cell_maps.py: `_children`
- ``k = fine / coarse``; the children are listed in the order of the
  nested transfers (``k a_0 + a_1``, ``a_0`` along the first axis).

### cell_maps.py: `_bernstein_positive`
- ``flat[k]``: corner ``k`` (order ``(0, 0), (0, 1), (1, 0), (1, 1)``) may be
  zero (not below ``-tol``); the sub-square at it keeps the allowance.

### gmsh_io.py: `_match_rows`
- Rows are sorted corner ids; one numbering (``dedupe_rows``) for all of them.

### gmsh_shapes.py: `_finish`
- ``subdivide`` turns the tetrahedra of a 3D mesh into hexahedra (each one
  into four) after the tetrahedral mesh is generated; the tetrahedra are
  kept as ``mesh.simplices``.

### gmsh_shapes.py: `_octet_truss_segments`
- Nodes are the 8 corners and the 6 face centres of the unit cube; a strut
  joins two nodes ``1/sqrt(2)`` apart (the 12 edges of the octahedron of
  face centres, and the 24 corner-to-face-centre half diagonals).

### manifold_mesh.py: `ManifoldMesh._left_edge_jacobians`
- Seen from the left cell, at the face quadrature points.

### manifold_mesh.py: `ManifoldMesh._local_weights_points_interface`
- The length element is ``|J t_ref|``, ``t_ref`` the reference direction
  along the edge. Both cells parametrise the same curve (shared nodes),
  so both sides give the same weights.

### manifold_mesh.py: `ManifoldMesh._local_unit_normals_interface`
- ``J (J^T J)^-1 n_ref``: in the cell's tangent plane, orthogonal to the
  edge, pointing out of the cell.

### manifold_mesh.py: `ManifoldMesh._cell_to_unit_hypercube`
- ``x_hat <- x_hat + (J^T J)^-1 J^T (y - F(x_hat))``, from the cell centre.
  A point off the surface lands on its orthogonal projection; the result is
  clamped to a slack around the unit square, as for a volume cell.

### mesh.py: `_stored_volume_weights_and_centroids`
- Read by ``_local_weights_points``, ``cell_measures`` and ``cell_centroid``.

### mesh.py: `_host_volume_geometry`
- For a mesh of one patch map with concrete ``jets`` (a field map, padded to
  a few shapes, or a reparametrised one chained on it): ``F`` and ``J_F``
  at every volume point, the weights ``|det J_F| w`` and the centroids, the
  values :func:`_volume_geometry_batched` and
  :func:`_stored_volume_weights_and_centroids` give. ``None`` when the map
  has no such ``jets``.

### mesh.py: `_face_midx_and_type`
- One program per mesh shape and batch, inlined inside a trace.

### mesh.py: `Mesh._nd_local_unit_normals_interface`
- ``J^-T e_a`` is the gradient of the logical coordinate ``xi_a``, so it
  points towards the right cell whatever the sign of ``det J``; no
  orientation correction applies (same convention as
  ``UnstructuredMesh``). On a boundary face, :meth:`outward_sign_of_face`
  turns it outward.

### point_location.py: `_rough_preimage`
- No line search, clamped to ``[-0.5, 1.5]``, the singular step of a pole
  regularised (``unstructured_mesh._safe_newton_step``). Used to rank a few
  candidate cells.

### point_location.py: `CellLocator._bucket_chunk`
- Per point: the merits of a bucket's ``k`` cells and, for each inverted
  candidate, the cell's nodes through the Newton steps (the rough ones,
  then the full ones on two candidates).

### point_location.py: `BlockCellLocator._invert`
- ``(cell, x_hat, gap)`` of ``point`` through the patch ``slot`` of ``group``.

- ``gap`` is the distance between the point and the image of the
  preimage.

### point_location.py: `BlockCellLocator._invert_chosen`
- The active points of a group are gathered (``nonzero``, in order) and
  inverted ``max(gather, chunk_size())`` at a time, a ``while_loop`` over the
  blocks of a group (each round of the loop has a fixed cost; 2026-11-26 in
  ``block_structured_and_point_location.md``).

### quad_fill.py: `_pairing`
- A pair's middle node becomes the midpoint of a coarse fill edge; it must
  not be a reflex corner of the fill (a right turn of more than
  ``max_turn`` degrees, the fill on the left), and the pair's chord must
  not cross an obstacle (the polygon's sides, the inner boundary's edges).

### quad_fill.py: `_whole_paths`
- A quadrilateral crossed by a path keeps its entry and exit edges whole
  and is cut in two (:func:`_subdivided`); the path ends on a free
  boundary edge (a polygon side, never an inner edge).

### quad_fill.py: `_subdivided`
- Each half of a coarse inner line is one inner edge (a curved face of the
  fill). An edge in ``whole`` (an odd inner edge and its path) is not cut; a
  quadrilateral with two opposite whole edges is cut in two through the
  midpoints of the other two, with two adjacent ones in three around its
  centre.

### quad_fill.py: `_smoothed`
- Each interior node goes to the mean of its edge neighbours; the move is
  kept if the worst corner quality of the cells around it does not drop.
  Boundary nodes (inner nodes, polygon) never move.

### quad_fill.py: `_flipped_ears`
- A quadrilateral ear is
  cut into two triangles from that vertex; a triangle ear and its
  neighbour are cut again from it (an edge flip, or a triangle and a
  quadrilateral out of the pentagon), when it helps.

### tensor_mesh.py: `_product_rule`
- One rule for every axis at the larger order, unless a factor is periodic
  (``rule="uniform"``) or already a product: then each factor keeps its own
  axes (``ProductQuad``).

### unstructured_mesh.py: `_safe_newton_step`
- Where the plain solve is not finite, ``(J^T J + lambda I)^-1 J^T r`` with
  ``lambda`` 1e-12 of ``tr(J^T J)``.

### unstructured_mesh.py: `UnstructuredMesh._face_tangential_points`
- Quadrature parameters on a face of type ``face_id``, ``(n_gauss, dim - 1)``.

- Read on that face type's own rule: a per-axis rule (``ProductQuad``)
  differs from one face type to the next.
