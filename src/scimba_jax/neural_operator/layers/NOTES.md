# neural_operator/layers: design notes

Docstrings say what the layers compute; this file says why they are built that
way. Subfolders with more material have their own `NOTES.md`.

## Organisation
- Layers are sorted by support type, like the data in `data_for_no`: a layer
  depends first on how the points are organised (cartesian grid, graph, point
  cloud), which decides what it can compute (an FFT needs a grid, message
  passing needs edges).
- The two operator families (`physic_no`, `discrete_no`) draw on the same
  layers: what distinguishes them is the output stage, not the trunk.
- Layers act on one sample, channels last: `(n_1, ..., n_dim, channels)`.

## `ChannelMLP` (`channel_mlp.py`)
- A small MLP applied identically at every point: mixes channels, never
  couples two positions. NeuralOperator implements it with kernel-size-1
  convolutions; here it is scimba's `MLP` `vmap`-ped over positions, which is
  equivalent and avoids rewriting a network (positions are flattened during
  the pass since the MLP acts on one vector).
- Its role in an FNO (paper 2512.01421, sec. 3.4.3): the spectral convolution
  works only on the retained low modes; the `ChannelMLP` acts in physical
  space and is bounded by no frequency, so it can represent slow and fast
  variations and restore the fine detail lost by the spectral truncation.
- `expansion=0.5` is the paper's value.
- `ModulatedChannelMLP`: same role, but each layer is a `ModulatedLinear`,
  `M(mu) = W . phi(mu)`. Each layer carries its own `phi` (as
  `ModulatedConvolution` does), so two layers can react differently to the
  same parameter. Sharing one `phi` would be cheaper but would force all layers
  to follow the same mixing. `ModulatedLinear` already acts pointwise on the
  last axis, so nothing is flattened.

## `ModulatedLinear` (`modulated_linear.py`)
- The layer matrix depends on the PDE parameter:
  `v(x) = M(mu)^T u(x)`, `M(mu) = W . phi(mu)`, `phi: R^p -> R^q` a small MLP,
  `W` of shape `(in, out, q)`; contracting the last axis gives the
  `(in, out)` matrix that acts on the channels. `q` is the number of base
  matrices the layer can mix and `phi(mu)` gives the mixing coefficients; at
  `q = 1` it is an ordinary layer up to a scalar factor.
- The effective matrix is a sum of `q` terms: the initial standard deviation
  scales as `1/sqrt(in_channels * q)`, otherwise it grows with `q`.
- Pointwise, so valid on a grid, a graph or a cloud: that is why it lives at
  the root of `layers/` rather than in one of the three families.

## Skip connections (`skip_connections.py`)
- In an FNO they are not decorative. The spectral convolution keeps a
  truncated set of low modes: anything fine (steep gradients, localised
  detail) is attenuated or lost. Skip connections act in physical space
  without filtering and carry the full band the spectral part drops; the
  interaction of the two lets the network hold smooth global structures and
  local corrections.
- Three variants by increasing flexibility (paper 2512.01421, sec. 3.4.4):
  identity (no parameter), linear (`C_in * C_out` parameters), soft-gating
  (`2 * C`: `w` and `b`).
- Soft-gating is initialised to the identity: the gate opens fully and the
  network learns to close it if useful.

## Normalisations (`normalization.py`)
- `LayerNorm` is eq. (16) of arXiv 2406.06486: over the channels at each
  point, so it is the same in a network and in an operator (no integral).
- `InstanceNorm` normalises each channel over the domain with
  `m = int v / int 1` and `s^2 = int (v - m)^2 / int 1`; this one has an
  integral, hence a `mode` (`measure`): quadrature weights (`"no"`) or one per
  real point (`"nn"`). Both ignore padded points (weight zero).
- `measure(weights, mode)` is the single place where a mode becomes weights;
  the attention layers and the graph blocks read it from there.
- With `affine=False` the scale and shift are `None`, not frozen arrays: an
  unused parameter would be a null direction of the Gram matrix in ENG.
