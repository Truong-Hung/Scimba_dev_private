# Convolutional and graph feature manifolds, phase M3 (2026-11-19)

Plan: `notes/rom_time_and_manifold_plan.md` ("M3 status"). Same class as M2,
`FeatureManifold(phi, modes=None)`, with other `phi`. Files:
`neural_operator/layers/grid_based/convolution.py` (`TransposedConvolution`),
`manifold/conv_autoencoder.py` (`grid_layout`, `ConvDecoder`, `ConvEncoder`, `conv_autoencoder`),
`manifold/graph_autoencoder.py` (`NodalHierarchy`, `nodal_hierarchy`, `GraphDecoder`,
`GraphEncoder`, `graph_autoencoder`), `manifold/networks.py` (`masked_rows` / `NetworkFeatures.at`
accept a network with an `at(z, index)` method). Tests `tests/test_jax/rom/test_feature_manifold_conv_graph.py`,
helper `tests/test_jax/helpers/rom_grid_cases.py` (2D bump on nested Q1 grids). Networks untrained.

## Convolutional

- DOFs <-> grid: `grid_layout(space)` checks that the DOFs are the tensor node grid
  (`(*grid_shape, nb_variables)`, variables = channels) and the reshape is `GridStateField`'s.
- `ConvDecoder`: dense stem -> coarse grid -> `levels` transposed convolutions (kernel 4, stride 2) -> crop
  to the node grid (`Cropping`). The coarse grid is the smallest whose up-samplings cover the grid.
  `ConvEncoder`: strided `Convolution` (SAME) -> dense readout.
- The transposed convolution is the scatter form (`out[i s + j] += in[i] W[j]`, no padding): every
  output point reads a fixed, static set of inputs, so a receptive field is pure index arithmetic
  with no boundary case (inputs that do not exist contribute nothing).
- `ConvDecoder.at(z, index)`: walks back from the sampled output points through the tables of
  `source_table`, then forward on those points only (rows of the stem for the coarse points reached,
  `K = prod(kernel)` taps per point at each level). Tables are NumPy at trace time (index is static), like
  the MLP's masked rows. Cost: independent of `N`.
- Storage is NOT independent of `N`: the stem weight is `(prod(coarse) * width, r)`, so the parameters
  grow like `N / stride^levels`. Only the online COMPUTE is independent of `N`.

## Graph

- Levels: nested degree-1 `VariablesFE`, one nodal `MeshData(entity="nodes")` each. Pooling/unpooling are the
  multigrid transfers (`transfer_between_spaces`): `prolong` (decoder), `restrict_primal` = injection
  (encoder). The cell hierarchy of `GraphPooling` / `GraphUNet` (parent maps of cells) is NOT used: copying
  a cell value is not the interpolation nodal values need. `nodal_hierarchy` refuses a space whose DOFs
  are not the graph nodes (degree > 1) and checks, on the coordinates, that the DOF order is the node
  order (`prolong(coarse cloud) == fine cloud`), on Cartesian and nested unstructured hierarchies.
- Blocks: `build_layer` residual layers per level (`gnn`, message `mp`, update `mlp` by default).
- `decode_at` is a FULL decode and a gather: a message-passing layer reads the whole graph and has no restricted
  evaluation. `report()["online_cost"]` says `O(N)`. A k-hop evaluation (index sets from the graph
  and the transfer supports, layers on subgraphs) is open.

## Open

- Trained accuracy (phase L); degree > 1 spaces; k-hop `decode_at` for the GNN; a conv decoder for
  non-tensor DOF layouts; the proxy-span choice of the sample inherited from M2.
