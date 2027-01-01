# plots: design notes

Docstrings say what the code does; this file says why.

## Evaluation for the PINN plots (`_utils/eval_utilities.py`)
- The residual drawn is `residual - rhs`, point by point. A right-hand side of
  one value per point comes back `(n,)` from its vmap and the residual
  `(n, size)`: subtracted as is they broadcast to `(n, n)`, 262144^2 values
  on the default 512^2 grid, and the residual is read off one column of the
  broadcast (wrong as soon as the right-hand side is not constant). Measured
  2026-10-26 on `bi_material_electrostatic_2d.py` (`lambda *args: 0.0` on
  the boundaries): above 8 GB on JAX and on torch, the 12.8 GB peak reported
  on torch; 1.3 GB with `_minus_rhs`, which gives the right-hand side the
  residual's rank.

## Galerkin plots (`plots_galerkin.py`)
- The companion of `plots_nd.py`, which draws approximation spaces on the PINN
  side. Everything takes a scheme and goes through
  `scheme.local_variables(cell, dofs)`, the accessor the assembly uses, so FEM
  and DG are drawn by the same code and a discontinuous solution is sampled
  per cell rather than through a continuous interpolant it does not have.
- Two sampling strategies. `evaluate_on_points` locates arbitrary points in
  their cell (a fixed plotting grid, a slice), batched in one vectorised pass.
  `sample_solution` walks a reference grid cell by cell with no search (each
  cell knows its map and its DOFs; the same reason `find_cell_index` stays off
  the assembly path).
- `sample_solution` returns the triangles: left to triangulate the point cloud,
  matplotlib takes its convex hull and connects points across a re-entrant or
  non-convex boundary. Triangulating within each cell cannot cross a boundary,
  because no cell does.
- FEM gathers DOFs through a connectivity table, DG stores one block per cell:
  the two paths differ in that line only.
- On the Cartesian `Mesh`, `_unit_hypercube_to_cell` gives the logical cell
  (`[0,1]^d` tiled) and the mapping still has to be applied: without it, a
  mapped mesh was sampled at the wrong points and drawn on the unit square. An
  unstructured mesh returns physical points directly.
- `jax.jit(jax.vmap(one_cell))` and not a bare vmap: eagerly, XLA compiles and
  dispatches every primitive as its own executable, each holding a live buffer
  sized by the whole `n_cells_total x n_side**2` batch instead of one fused,
  buffer-reusing program.
- Plots sample strictly inside the domain: on a DG solution a face point has
  two valid values, and `find_cell_index` would break the tie arbitrarily.
- Slices: a colour map shows that a solution looks plausible, slices show what
  the conditions did. Under a homogeneous Neumann condition on south and north
  the solution does not vary with `y`, so every slice collapses onto one curve,
  which fails visibly if the natural condition were dropped.
- `flow_fields`: the vorticity is the curl of the expansion, by two
  forward-mode products over the whole batch (`d/dx` and `d/dy` of every point
  at once, each output depending on its own point), so the batch is located
  once per product, as `_classical_evaluate_pure` wants. The variables are jit
  arguments: captured, their mesh and DOFs would be compile-time constants.
- Flow plot levels are clipped by percentiles: the corners of a lid-driven
  cavity carry singular vorticity and pressure, and scaled to them the rest of
  the field is one flat colour.
