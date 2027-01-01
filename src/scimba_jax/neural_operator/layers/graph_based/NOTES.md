# neural_operator/layers/graph_based: design notes

Docstrings say what the graph layers compute; this file says why.

## The graph layer (`graph_layer.py`)
- After the course's "Spatial GNN" slides: one layer written once and read
  four ways. A node collects a message from each neighbour, combines them and
  updates: `m_i = combine phi(h_i, h_j, e_ij)`, `h'_i = gamma(h_i, m_i)`, with
  `phi` from `messages.py` and `gamma` from `updates.py`. What the layer
  decides is the neighbourhood `N(i)` and the combination, which is exactly the
  line between a graph neural network and a graph neural operator:
  - `neighborhood="graph"`: `N(i)` is the mesh's edges (or their
    `n_layers`-hop closure), combined by mean (`w_ij / d_i`, the slides'
    weighted average) or sum. A message only travels along an edge the mesh
    has, so the result exists at the nodes and nowhere else: the GNN, which
    changes with the mesh's resolution.
  - `neighborhood="ball"`: `N(i)` is the physical ball `B(x_i, r)` in the
    metric the `MeshData` was built with (Euclidean or geodesic), combined as
    a Riemann sum with the mesh's own quadrature weights `mu_j` (cell measures
    or lumped nodal masses, the "dual volumes"):
    `m_i ~= sum_{d(x_i, x_j) <= r} mu_j phi(...) ~= int_{B(x_i, r)} phi dy`.
    That makes it an operator: the sum converges to an integral that does not
    know the mesh, and it can be read at any point (`GraphLayer.at`), not only
    at a node. A ball is always the quadrature sum (`combine` is for graphs).
- The ball is read, never searched: a ball layer reads the table `MeshData`
  precomputed (`ball_radii=`); no `cKDTree` or Dijkstra in a forward pass, so
  `VaryingGraphLayer` traces and jits as long as the graph it gets carries the
  radius. With `n_layers > 1` on a graph neighbourhood the hop closure is
  still built eagerly at every call.
- `GraphLayer` holds its `MeshData` (pairs, relative positions and weights
  gathered once); `VaryingGraphLayer` takes the graph with the call (one set
  of weights, many meshes). Its `pairs=` argument is what a network stacking
  several layers on one graph passes, so the gather happens once per forward.
- The slides' named layers are the same class with a chosen message and
  update: `MessagePassingLayer`, `GraphSAGELayer`, `MoNetLayer`,
  `GraphKernelLayer` (the neural-operator member: a matrix-valued kernel MLP
  integrated over `B(x_i, r)` with the quadrature weights, readable anywhere
  through `GraphLayer.at`), and `MeshGraphNetLayer`, which also carries and
  updates edge features.

### `gather_pairs`
- For a ball, the self pair is included: the `y = x` term of the integral,
  which the ball search leaves out and a quadrature must not.
- Every neighbourhood `MeshData` stores (edges, balls, hop graphs) is sorted by
  sender, and the aggregation relies on it (a sorted segment sum, no sort
  here). The self pair of a ball is merged in place arithmetically: sender `s`
  owns the block of its ball pairs followed by `(s, s)`; ball pair `p` of
  sender `s` is preceded by `p` ball pairs and `s` self pairs; the self pair of
  `s` by every ball pair of senders `<= s` and by `s` self pairs.

### Reading a ball layer at a point (`_at`)
- The same Riemann sum with `x` as the query: nodes within `r` of `x` (in the
  graph's ball metric) are the support, weighted by their quadrature weights.
  Where the message or update reads the feature at `x`, it is `f_x` if given,
  else the value at the nearest node. Only a ball layer is defined off the
  nodes.

### MeshGraphNets (`MeshGraphNetLayer`)
- Pfaff et al., *Learning Mesh-Based Simulation with Graph Networks* (ICLR
  2021). The edge feature is carried and updated, as the slides' definition of
  a GNN as a map `(A, f, e) -> (A, f, e)` asks: `e'_ij = e_ij +
  MLP_e([e_ij, h_i, h_j])`, `m_i = sum_j e'_ij`, `h'_i = h_i + MLP_v([h_i,
  m_i])`. The first block has no edge feature yet and encodes it from the
  pair's geometry, `e_ij = MLP_enc([x_j - x_i, rho_ij])`. `GRAPH` is the
  paper's neighbourhood.

## Messages (`messages.py`)
- A message is `phi` alone: which pairs are summed (edges or a ball) and how
  (mean, sum, quadrature) is the layer's business. It sees the same things
  whatever the neighbourhood: `h_i`, `h_j` (or `None` when `in_channels` is 0,
  the geometry alone being the input), `delta = x_j - x_i`, `rho` in the
  neighbourhood's own metric (Euclidean or geodesic, whichever the ball was
  built with), and an optional caller-supplied edge attribute.
- The four families of the course's "Spatial GNN" slides: `MLPMessage`
  (generic message passing / MeshGraphNets), `SAGEMessage` (GraphSAGE, the
  neighbour alone, linearly), `LocalCoordinatesMessage` (the local-coordinates
  family) and `KernelMessage` (the graph kernel network, the neural-operator
  message).
- Pseudo-coordinates in any dimension: the slides write `u = (rho, theta)`
  with the polar angle, which exists only in 2D. Here
  `u = (rho, delta / |delta|)`: in 2D that is `(rho, cos theta, sin theta)`
  (the same information), in 3D the unit direction, so the bumps live on
  `R^{1 + dim}` whatever the dimension.
- `transform_nodes`: a linear map of `h_j` costs `in * out` wherever it is
  evaluated, and there are many more pairs than nodes (four times on a mesh's
  edges, twenty on a ball). Whatever `phi` does to `h_j` before the geometry
  enters is done there, once per node, and the layer gathers the result.
- `reads_source`: a layer evaluated at a point that is not a node needs the
  feature there, which only some messages read.

### `LocalCoordinatesMessage`
- Each neighbour is read through `n_kernels` Gaussian bumps
  `g_q(u) = exp(-(u - mu_q)^T diag(1/sigma_q^2) (u - mu_q))`, each with its
  own `W_q`. The three members differ only in what is learned:
  - `"geodesic"` (geodesic CNN): `mu_q` on a fixed polar grid (`n_rings`
    distances in `(0, radius]` times `n_directions` unit directions) and a
    fixed width; only `W_q` trained;
  - `"anisotropic"` (anisotropic CNN): same fixed centres, each bump's widths
    along the `1 + dim` pseudo-coordinates trained, so a bump can stretch
    along the distance or a direction;
  - `"monet"` (Monti et al. 2017): centres and widths trained, from the same
    polar grid.
- The door rule: the fields `mu` and `log_sigma` declare themselves trainable
  on the class; the constructor closes the door on what the chosen kind keeps
  fixed.

### `KernelMessage`
- With `in_channels = 0` the kernel is a vector and the geometry alone is the
  input, as in GINO's encoder. `embedding="fourier"` is worth trying first, as
  in GINO. `use_distance` gives the kernel `rho`, which makes a geodesic
  ball's kernel see the geodesic distance rather than the straight-line one
  hidden in `delta`.

## Updates (`updates.py`)
- The second half of a message-passing layer: once every node holds `m_i`,
  the update decides what the node becomes.
- `IdentityUpdate`: the layer is its aggregation (the kernel-integral / GNO
  reading, where the message carries everything).
- `ActivationUpdate`: GCN (Kipf and Welling 2017) and MoNet, a nonlinearity on
  the normalised aggregation.
- `SAGEUpdate`: GraphSAGE (Hamilton et al. 2017), the node's own feature added
  back through a linear map.
- `GINUpdate`: GIN (Xu et al. 2019), `eps` learned: the injective update that
  makes message passing as expressive as the Weisfeiler-Lehman test, meant
  for summed messages.
- `GRUUpdate`: the gated update of Gilmer et al.'s MPNN and Gated Graph
  Networks; the gate `z` decides, feature by feature, how much of `h` the
  message replaces.
- `MLPUpdate`: the generic message-passing update. `ResidualUpdate`:
  Interaction Networks and MeshGraphNets' node block, which needs
  `out_channels == in_channels`.
- `reads_source`: at a point that is not a node, the layer needs the feature
  there, which only some updates read.

## Pooling (`pooling.py`)
- A `HierarchicMeshData` knows every fine cell's coarse parent (exact,
  nested), so a coarse cell's children form a neighbourhood as legitimate as a
  mesh's edges or a ball, and changing level is a message on that bipartite
  graph. Which fine cells a coarse cell reads is the GNN / GNO line, drawn as
  in `graph_layer.py`:
  - by parenthood (graph mode): `"mean"` averages the children
    (`restrict_mean`), `"measure"` weights them by cell measures (the L2
    projection of a piecewise-constant field onto the coarse cells),
    `"learned"` sends `phi = MLP([h_c, x_c - x_P])` through the
    measure-weighted average;
  - by distance (operator mode): the fine cells within `B(x_P, r)`;
    `"ball"` is the measure-weighted average over that ball, `"ball_learned"`
    puts `phi` in the integrand. The ball is read from the hierarchy's
    precomputed `cross_ball`, never searched here.
- Unpooling reads the same relations upward: `"copy"` (the parent's value,
  `prolong`) and `"learned"` (`psi = MLP([h_P, x_c - x_P])`, a kernel from the
  parent read at the child, readable at any point of the fine domain through
  `GraphUnpooling.at`) follow parenthood; `"ball"` and `"ball_learned"`
  average the coarse cells within `r` of the fine centre, measure-weighted,
  with the pooling's table read the other way.
- `GraphUnpooling.at`: each point takes the coarse cell it belongs to, given
  as `parent` when known (the fine cells' own parents), the nearest coarse
  centre otherwise, and reads the parent's kernel at its own position.
- Both hold their weights only; the hierarchy is stored or passed with the
  call, so one set of weights serves a hierarchy of any depth or resolution
  (the same split as `graph_layer.py`).

## Networks (`networks.py`)
- One block is one layer of the "Spatial GNN" slides and nothing else: a
  nonlocal step (the message aggregated over a neighbourhood) then a local
  pointwise step (the update), residual. What makes the network a GNN or a
  GNO is the neighbourhood alone, the `mode`: `"gnn"` uses the mesh's edges,
  messages averaged (the result lives on the nodes and changes with the mesh);
  `"gno"` uses the ball `B(x_i, r)` integrated with the quadrature weights
  (the same physical radius on any mesh, which lets a network trained on one
  level answer on a finer one).
- The local step is where the graph-learning literature puts most of its
  names (GCN's `sigma(m)`, GraphSAGE's `sigma(W h + m)`, GIN's
  `MLP((1 + eps) h + m)`, the MPNN's GRU, MeshGraphNets' residual MLP); they
  are all `update_kind`. With `"gin"` in `"gnn"` mode, messages are summed, as
  GIN's injectivity requires. Message kinds: `"kernel"` (matrix-valued kernel
  of the relative position), `"monet"` (Gaussian bumps on pseudo-coordinates),
  `"mp"` (an MLP of both features and the geometry), `"sage"` (`W h_j`).
- Both networks hold weights only, built on `VaryingGraphLayer`: the graph (a
  `MeshData`, or a `HierarchicMeshData` for the U-Net) is stored or passed
  with the call. Every block on one graph reads the same neighbourhood, so it
  is gathered once per forward.
- `GraphUNet`: input on the finest level. Going down, each level applies
  `blocks_per_level` residual layers then pools onto its parent; the coarsest
  level applies the same number; going up, each level unpools its coarser
  neighbour, concatenates the skip kept on the way down, fuses the two with a
  channel MLP and applies its layers; then project. Pooling follows the mode:
  by parenthood (`"mean"`, `"measure"`, `"learned"` / `"copy"`, `"learned"`)
  in `"gnn"`, by a spatial ball (`"ball"`, `"ball_learned"`) in `"gno"`, where
  the hierarchy must carry the finer level's radius in `cross_radii`.
  Transition `k` joins levels `k` and `k + 1` and its pooling ball is the finer
  level's radius, read around the coarse centres.
- `radius_growth`: level `l` integrates over `radius * growth ** (finest - l)`,
  so the network's physical receptive field is the same whichever pair of
  nested levels it reads.

### `GraphOperator`
- Pins a `GraphNetwork` or `GraphUNet` to one graph so it goes into
  `NOProjector` unchanged, and makes the resolution test a one-liner: the same
  network pinned to a finer graph is another operator with the same weights.
- Jit it as an argument, never as a closure. `jax.jit(jax.vmap(op))` bakes the
  graph into the executable as constants (point cloud, measures, the ball's
  index tables, a million pairs on a fine level), which XLA then tries to
  constant-fold at compile time: measured, a compile that never ends on the
  JET level-3 ball. `jax.jit(lambda op, u: jax.vmap(op)(u))(op, u)` makes the
  graph an operand: the same executable serves every graph of the same size,
  and it compiles in a second. The projector's own step does it this way.

## Normalisation in the blocks (`networks.py`, 2026-10-13)
- `norm=` on `GraphNetwork` and `GraphUNet`: `None` (default, unchanged
  behaviour), `"layer"` (over the channels at each node) or `"instance"`
  (over the graph, per channel). Pre-norm: `h + layer(N(h))`, so the residual
  path stays the identity.
- `"instance"` integrates with `mesh_data.integration_weights()` (the cell
  measures) in `"gno"` and gives one weight per real node in `"gnn"`, the same
  network/operator split as the rest of the mode. Padded nodes have measure
  zero and drop out in both; tested with padded graphs.
