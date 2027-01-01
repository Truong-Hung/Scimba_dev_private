# neural_operator/layers/pointcloud_based: design notes

Docstrings say what the point-cloud layers compute; this file says why.

## `NonlocalKernelLayer` (`nonlocal_kernel_layer.py`)
- `g_j = sum_i K_theta(y_j, x_i) f_i`: `x_points` is the fixed support cloud
  where `f` lives, `y_points` the fixed query cloud where `g` is produced
  (same or different), `K_theta` an MLP `R^{2 dim + m} -> R^{out * in}`. The
  `m` extra inputs come from an optional `feature_fn(x, y)` given with its
  size (a pairwise distance, a relative direction, an edge attribute). The
  whole feature array is transformed in one call.
- Both clouds are fixed and static (frozen, no gradient): stored as
  `numpy.ndarray`, following the `ScimbaPytree` rule that only `jnp.ndarray`
  leaves become differentiable children, and rewrapped with `jnp.asarray`
  where a traced index or slice is needed (same pattern as
  `KernelBasis.centers`).
- Two forms, selected by `use_scan` (same convention as
  `CollocationVariables._classical_evaluate_{vmap,scan}_pure`, including the
  "pure staticmethod taking the pytree explicitly" style):
  - `use_scan=False` (default): every `(y_j, x_i)` pair is flattened onto one
    leading batch axis of size `nb_point_y * nb_point_x`, and `kernel_net` is
    called with a single `vmap` over it, which XLA lowers to one dense matmul
    per `Linear` layer (`X @ W`) instead of the batched matmuls a nested
    `vmap(vmap(...))` may lower to. Same FLOPs as the former nested-vmap path,
    laid out for one big GEMM (mirrors the ENG's `gram_assembly="gemm"`).
  - `use_scan=True`: outer `vmap` over the query points, inner `lax.scan`
    over the support points, accumulating sequentially: less memory, for a
    large point cloud.
- Planned (a `todoo` block in the file): a nonlocal SVD kernel layer for a
  fixed cloud (low rank as a particular case), and the kernel and SVD kernel
  layers for a varying cloud.

## `CloudKernelLayer` (`cloud_kernel_layer.py`)
- The graph neural operator of Li, Kovachki, Azizzadenesheli, Liu,
  Bhattacharya, Stuart and Anandkumar, *Neural Operator: Graph Kernel Network
  for Partial Differential Equations* (arXiv 2003.03485), as GINO
  (arXiv 2309.00583) uses it, here between a cloud and itself rather than a
  cloud and a grid: `v(x_i) = int_{B_r(x_i)} kappa(x_i, y) v(y) dy`.
- This is the layer that reads the cloud's neighbour table, and the reason
  that table became a padded rectangle: neighbourhoods have different sizes
  (three neighbours here, twelve there), a packed list has a
  geometry-dependent length, and `jit` keys on it. Padded to
  `(n_points, max_neighbors)` with `-1`, the shape is chosen rather than
  discovered and a batch of geometries traces once (see `PointCloudData`).
- Two paddings, handled in different places: the `-1` slots of a short
  neighbour row are masked here (clipped to a valid index so the gather stays
  in bounds, then weighed zero; dropping them would make the shape depend on
  the geometry, the one thing that must not happen). The padded points of a
  short cloud are not masked: their integration weight is zero, so they drop
  out of the sum. Nothing in this file needs to know how many points are real.
- Not `NonlocalKernelLayer`, which sums every pair at `O(N^2)`: the
  neighbourhood makes the cost `O(N * max_neighbors)` and the operator local by
  construction. Cousin of `cloud_grid_kernel_layer.py` (same integral between
  a cloud and a grid, both directions); the same two cases are offered for the
  same reason.
- `radius` cannot exceed the radius the table was built with (those
  neighbours were never recorded); `None` means that largest radius. A smaller
  value is free: it masks the existing table, so several radii can be read
  from one build.
- `embedding="fourier"` is the paper's choice.
- `pointwise` (the `W v(x)` of the paper's block `sigma(W v(x) + C(v))`) is off
  by default so the class is the integral alone and composes predictably;
  turning it on makes it a GNO block rather than a GNO layer.
- `use_absolute_coordinates` is off by default: a kernel of `x_i - x_j` alone
  is translation invariant, which is what lets an unseen geometry be handled.
- `CloudKernelLayer` owns one fixed geometry: the relative positions (the only
  geometric quantity the kernel needs) are built once, so a forward pass is
  the network and the sum. The tables are plain `jnp` leaves no field declares
  trainable, so the door rule freezes them. Declare the cloud's
  `max_neighbors` and `capacity` if several geometries must share one
  executable.
- `VaryingCloudKernelLayer` takes the cloud with the call. Both paddings must
  be declared on the clouds: `max_neighbors` (one table width) and `capacity`
  (one height for different point counts). With both, a stack of clouds is a
  batched pytree and `vmap` goes through; without either the shapes differ and
  it fails loudly at the stack, the good failure. More expensive, knowingly:
  relative positions are rebuilt at every pass and differentiated through.

## Cloud-grid kernel layers (`cloud_grid_kernel_layer.py`)
- The GNO half of GINO (Li, Kovachki, Choy, Li, Kossaifi, Otta, Nabian,
  Stadler, Hundt, Azizzadenesheli and Anandkumar, arXiv 2309.00583): the
  piece that carries a field from a geometry to a latent grid and back. The
  kernel integral of eq. (6), truncated to a ball,
  `v(x) = int_{B_r(x)} kappa(x, y) v(y) dy`, discretised as the Riemann sum of
  eq. (7) with `mu` the quadrature weights of the support.
- Two directions, the same formula read twice: `"to_grid"` (the paper's
  encoder, `v_0(x_grid) ~= sum_i kappa(x_grid, y_i) mu(y_i)`, the cloud is the
  support, a grid node the query) and `"to_cloud"` (the decoder, the grid is
  the support, the cloud is where the answer is wanted).
- `in_channels=0` is meaningful and is the paper's encoder: the geometry alone
  is the input, the kernel carries all the information, there is no `v(y)` to
  multiply. The kernel `K(x, y)` is an `(out, in)` matrix per pair (the general
  GNO kernel), a vector when `in_channels=0`.
- `embedding="fourier"` is what the paper uses ("Fourier features in the
  kernel") and is worth trying first: a plain MLP of the relative position is
  spectrally biased towards the smooth part of the kernel.
- `use_absolute_coordinates` is off by default, the meaningful default: a
  kernel of `x - y` alone is translation invariant, which is what lets an
  unseen geometry be handled at all.

### Why the ball becomes a fixed-size stencil
- This is the reason the layer traces at all. "The cloud points within `r` of
  a grid node" is a set whose size depends on the geometry, and a
  variable-length gather is what `jit` and `vmap` refuse (the same wall
  `linear_approximation/phi_fem/masked_poisson` hits with active cells). The
  way out reads the neighbourhood from the regular side: a ball of radius `r`
  meets at most `prod(2 ceil(r / dx_d) + 1)` grid nodes, fixed by the grid
  alone. Every cloud point carries a stencil of that size; candidates outside
  the ball or off the grid get weight zero; nothing is ever selected.
- Why `ceil(r / dx)` is enough (not obvious): the cloud point sits at most
  half a cell from its home node, so a grid node inside the ball is at most
  `floor(r / dx + 1/2)` cells away, and `ceil(t) >= floor(t + 1/2)` for every
  `t >= 0`. A half-width read as "r / dx cells" without that check would
  silently drop the outermost neighbours on some geometries and none on
  others; `test_the_stencil_reproduces_the_ball` pins it.
- Candidates off the grid are clipped so the gather stays in bounds, then
  given weight zero. They are not dropped, and must not be: a clipped index
  lands on a real boundary node that would otherwise be counted twice.
- Both directions are written per cloud point (a gather for `"to_cloud"`, a
  scatter-add for `"to_grid"`), which lets the cloud become a batched input in
  `VaryingCloudGridKernelLayer`. Reading "the cloud points near this node"
  would be a variable-length gather; writing from the cloud is fixed-size.
- The stencil tables (`offsets`, `strides`) are `jnp`, not numpy: they are
  read by traced arithmetic (the same choice `PointCloudData` makes for its
  integer neighbour tables); in `aux_data` they would be baked into the HLO as
  constants.
- The stencil's size is fixed at construction (it is a shape). The grid's
  bounds stay dynamic leaves, so two grids of the same refinement and
  different bounds share one executable; a changed radius or refinement needs
  a new layer.
- In `"to_cloud"`, `mu` is the grid's cell volume: the paper's uniform `1/S`
  up to the domain's volume, which the kernel absorbs.
- Kernel values are computed with every pair flattened onto one leading axis,
  so each `Linear` lowers to a single dense matmul: the layout
  `NonlocalKernelLayer._all_pairs_gemm` uses, for the same reason.
- Not `NonlocalKernelLayer`, which sums every pair (`O(N_x N_y)`, the
  untruncated operator, right when the interaction really is global). Here the
  truncation is the point: cost `O(N_cloud * S)` with `S` the stencil size,
  independent of the number of grid nodes.

### Two cases
- `CloudGridKernelLayer` holds the cloud and the grid; the geometry is known at
  construction, so the stencil (indices, relative positions, weights) is
  computed once and stored: no rounding, clipping or distance at the forward
  pass, only the kernel network and the sum. One geometry for the life of the
  layer (a fixed mesh, a fixed set of sensors). The tables are plain `jnp`
  leaves: pytree children (one executable across different clouds of the same
  size, no compile-time constants in the HLO), and no field declares them
  trainable, so the optimiser never sees them (the door rule at work, no
  marker written).
- Its memory cost: the relative positions alone are
  `n_cloud x n_neighbors x dim` floats; on a 3D grid with a radius reaching two
  cells, `n_neighbors` is 125. The trade against recomputing them every step is
  the difference between the two classes.
- The cloud's neighbour graph is never used (the stencil comes from the grid),
  so a cloud built with any radii will do. Keeping the cloud on the layer is
  free only because its neighbour table is padded to a declared width. Packed
  end to end, as it used to be, its length was the edge count (500 for one
  50-point cloud, 468 for the next), `jit` keys on leaf shapes, so every
  geometry got its own executable (measured: a cache of 2 for two clouds). With
  `max_neighbors` declared the shapes match and one program serves all; left to
  `None` the table fits itself and the recompilation comes back. The layer
  reads neither, but a caller may.
- `VaryingCloudGridKernelLayer` holds only the grid; the cloud comes with the
  call, what a dataset of different geometries needs (GINO's setting: one
  operator, many shapes). Strictly more expensive, knowingly: the stencil is
  rebuilt at every pass (a rounding, a clip, a distance and the relative
  positions on each of the `n_cloud * n_neighbors` pairs), differentiated
  through and kept for the backward pass under training. Same kernel, formula
  and results on a fixed cloud; only the bill differs.
- How to batch it (the obvious way does not work): a whole `PointCloudData`
  cannot be stacked, its CSR neighbour arrays (`neighbors`, `senders`,
  `distances`) having a geometry-dependent length (391 edges for one cloud,
  405 for the next), so `tree_map(jnp.stack, ...)` raises before `vmap`.
  Nothing here reads that graph: only positions and quadrature weights, of
  fixed shape at a given cloud size. Pass the bare positions (and `weights=`)
  and batch those, which is why the argument accepts an array. With bare
  positions and no weights, `1 / n_cloud` is used, right only for a uniformly
  sampled cloud.

## Attention layers (`attention_layer.py`)
- Three layers, all written as integral operators over the support:
  `CloudAttention` (continuum self and cross attention, Calvello, Kovachki,
  Levine and Stuart, arXiv 2406.06486, definitions 5 and 11),
  `PatchAttention` (continuum patched attention, definitions 14 and 18) and
  `PhysicsAttention` (Transolver, Wu, Luo, Wang, Wang and Long, arXiv
  2402.02366, eqs. 1 to 4).
- `mode` is the one switch between a network and an operator, the same one
  for the three layers and for `InstanceNorm`: `"no"` sums with the
  support's quadrature weights, `"nn"` with one per real point (`measure` in
  `layers/normalization.py`). Padded points have weight zero in both modes and
  drop out of every sum; nothing else masks them.
- The softmax of the continuum attention, `int e^{s(x, y)} V v(y) dy / int
  e^{s(x, s)} ds`, is computed as an ordinary softmax with `log mu_j` added to
  the logits. Same cost, same numerics (the max is still subtracted), and a
  zero weight becomes a logit of `-1e30`, whose exponential is exactly zero.
  `"no"` with uniform weights is then the `"nn"` layer exactly (the constant
  cancels): measured 9e-17.
- That bias is what lets the continuum attention use the backends' fused
  attention: `CloudAttention` calls `scimba.nn.dot_product_attention(q, k, v,
  bias=log mu)`. On torch it is `scaled_dot_product_attention` (measured on
  CPU, batch 16, 784 points, 4 heads, forward and backward under vmap: 34 ms
  against 69 ms for `einsum`); the fused kernels never store the
  `heads x N x N` logits, which is what limits the full transformer at large
  `N`. On JAX in float64 it is the `einsum` formula: `jax.nn`'s version
  computes in float32 (8e-8 off). Not used by `PatchAttention` (a `P x P`
  matrix, 49 x 49 here) nor by Transolver's tokens (`M x M`): nothing to gain.
- Under `vmap` (one sample per call, the scimba convention) torch has no
  batching rule for the CPU fused kernel and loops over the batch (it warns);
  on MPS the kernel has no derivative under vmap, so the torch backend uses
  `einsum` there. Not measured on CUDA (no NVIDIA GPU on the machine used):
  the batching rule and the memory at large `N` are to check there.
- Why `"nn"` is not enough on an unstructured mesh: its sum is a quadrature
  of the counting measure, so the attention integrates against the point
  density. Splitting one point in two (half its weight each) is the test that
  separates the modes: `"no"` does not move (5e-17), `"nn"` moves by 4e-2
  (`test_attention_layers.py`).
- `PatchAttention` needs patches that are images of one reference patch `D'`
  (the paper asks for a uniform partition `D_j ~ D'`). The macro-cells of a
  `MacroMesh` are exactly that, each the image of `[0, 1]^2`; sampling every
  cell at the same reference nodes (`MacroPatchData`) makes the `L^2(D')`
  inner product of two patch functions a quadrature on those nodes. Pulled
  back to `D'`, not integrated on the physical cells: the inner product of
  two patches of different sizes is otherwise not defined.
- Scaling of the patch scores: `"no"` divides the `L^2(D')` inner product
  (reference weights normalised to sum to one) by `sqrt(d_K)`, independent of
  the number of nodes; `"nn"` divides the dot product of the flattened patches
  by `sqrt(n d_K)`, the ViT convention. Measured on affine fields: read on
  2x2 nodes and extended, the `"no"` output is the 3x3 output to 2e-16, the
  `"nn"` output is off by 8e-3.
- Patched cross attention requires the context on the same reference nodes
  (`E' ~ D'`, definition 17); the output on patch `j` is `sum_k p_jk V v(k)`
  read at the same nodes.
- `PhysicsAttention`: in `"no"` the slice token is a weighted average with
  the weights normalised to a probability measure and a guard of `1e-12`
  (underflow only). The paper's code adds `1e-5` to slice masses near
  `N / M`; with weights rescaled by the point count, that guard alone broke
  the split-point test at 7e-8. `"nn"` keeps `1e-5`, as the paper. The
  deslice is pointwise and needs no weight; `query=` deslices at other points
  with their own slice weights.
- Projections are `Linear` layers acting on the last axis; `Q, K, V` have no
  bias (as in both papers' code), `W_MultiHead` has one.
- `chunk_size` (`CloudAttention`, `TransformerNeuralOperator`): the attention
  by blocks of queries and keys with an online softmax (running maximum and
  running sum, Rabe and Staats, arXiv 2112.05682), each key block under
  `scimba.checkpoint`. Plain `scan`/`map`, so it runs on both backends, in
  any precision, under `vmap`, with the `log mu` bias of the `"no"` mode.
  Measured on JAX, CPU, float64, 4 heads of 8, forward and backward
  (`memory_analysis` of the compiled step; time of one step):

  | N | full | chunk 512 |
  |---|---|---|
  | 2 000 | 489 MiB, 52 ms | 30 MiB, 42 ms |
  | 5 000 | 3 055 MiB, 271 ms | 47 MiB, 261 ms |
  | 10 000 | 12 213 MiB, 1013 ms | 101 MiB, 1137 ms |
  | 20 000 | 48 839 MiB (not run) | 302 MiB, 4144 ms |

  Same time, memory linear in `N`. On torch `scimba.checkpoint` stores
  everything (no saving in the backward pass); the fused attention used
  without `chunk_size` already avoids the `N^2` logits there.
