# Neural-operator memory

## Scope

`src/scimba_jax/neural_operator/` contains neural-operator layers and data
representations for grids, meshes, and point clouds.

## Invariants

- Connectivity is built eagerly on the host; do not materialise dense `N x N`
  adjacency or distance matrices inside JAX traces.
- Mesh cell graphs connect cells through shared faces. Nodal graphs connect
  geometric edges, not all nodes of a high-order cell as a clique.
- On a conforming block interface, coincident nodal coordinates are merged.
  A non-conforming interface needs interpolation/mortar weights and is not an
  ordinary unweighted graph edge.
- Mesh quadrature uses cell measures or lumped nodal dual volumes. Point clouds
  carry both sampling density and explicit integration weights when available.
- Hierarchies are stored coarse to fine with a fine-to-coarse parent map and
  reverse CSR children. Pooling/unpooling must not redo a geometric search.

## Tests to start from

- `tests/test_jax/neural_operator/test_data_for_no.py`

## Maintainer input requested

- Intended public import paths for neural-operator layers and data objects.
- Which pooling operation should preserve integral, mean, or another quantity.
- The intended treatment of non-conforming interfaces for learned graph layers.
