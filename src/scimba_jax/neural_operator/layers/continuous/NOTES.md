# neural_operator/layers/continuous: design notes

Docstrings say what the layers compute; this file says why.

## Continuous spectral syntheses (`spectral_synthesis.py`)
- `u(x) = sum_k c_k psi_k(x)`: the same sum as the discrete inverse, evaluated
  at an arbitrary `x` instead of the nodes. Two consequences justify a
  separate folder:
  - the output is a function, not an array: these layers have no support, so
    they fit none of the `grid` / `graph` / `pointcloud` families, which sort
    by support type;
  - it is differentiable in `x` by autodiff, so it can carry a PDE residual.
    That is what a PhysicNO decoder needs, and what distinguishes a
    physics-informed FNO (ending on this sum) from a discrete FNO (ending on an
    inverse FFT).
- The validating contract: evaluated at the nodes, each synthesis must return
  exactly what the matching discrete inverse returns, otherwise one would not
  evaluate what was trained. The tests check it to machine precision, with and
  without truncation.
- The three transforms do not share nodes, and confusing them shifts the field
  by half a cell with no error raised. On `[a, a+L]`:
  - Fourier: `a + j L / n`, `j = 0..n-1` (right end excluded, it is the same
    point as the left one);
  - cosine: `a + (j + 1/2) L / n`, the cell centres;
  - sine: `a + (j + 1) L / (n + 1)`, the interior nodes (the field vanishes on
    the boundary).
  Each layer's `nodes()` returns them, so they can be checked rather than
  assumed.
- Fourier synthesis rebuilds the real field from the half spectrum of
  `FourierTransform`: frequencies whose conjugate twin was omitted count
  twice; zero and Nyquist, which have no twin, count once. The basis factors
  are returned without this folding weight: that is what the analysis
  conjugates, and what the synthesis weights afterwards.
- The tensor-product basis is contracted one mode axis at a time and is never
  materialised in full.
- The analysis (`_analyse`, `c_k = sum_i w_i u_i conj(psi_k(x_i))`) is the
  direct half of the continuous layers: it encodes a function known at
  arbitrary points (a sensor cloud, an unstructured mesh) where the discrete
  transform needs the grid. With unit weights at the nodes it returns exactly
  the matching discrete transform: the contract that validates it, symmetric
  to the synthesis one.

## Attention decoders (`attention_decoder.py`)
- The continuous end of an attention operator, as the syntheses are the
  continuous end of an FNO: a latent field on a support (cloud, patches) and a
  point `x` give a value, smooth in `x` (MLPs with a smooth activation, a
  softmax, finite sums), so a PDE residual can be taken by autodiff. Measured:
  autodiff gradients 6e-12 from central differences on the three layers, and
  the Hessian matches the differences of the gradient (tests).
- The query is a network of `x`: that is the whole idea (cross attention
  with `MLP(x)`, as the continuum cross attention of arXiv 2406.06486,
  definition 11, with a query function of the point). Nothing depends on the
  other evaluation points, unlike `InstanceNorm`, which therefore has no place
  in a decoder; `LayerNorm` would (pointwise), none is used.
- `ContinuousPatchAttention`: a patch is a function on `D'`, so a pointwise
  query cannot be scored against it. The query is itself a function on `D'`,
  `q_x(xi) = Q(x, xi)`, and so is the value read off each patch,
  `<r_x, V v(k)>_{L^2(D')}`. Both brackets are quadratures with the reference
  weights in `"no"`: measured 7e-8 between Gauss 6x6 and 10x10 nodes, against
  2e-3 in `"nn"` (sums over the nodes).
- `ContinuousSliceAttention` is `PhysicsAttention(query=phi(x))`: the slices
  and tokens come from the latent cloud, only the deslice weights come from
  the point. Under `vmap` over points the tokens do not depend on `x` and are
  computed once.
- ⚠ torch's fused attention is differentiable once only (`derivative for
  aten::_scaled_dot_product_flash_attention_for_cpu_backward is not
  implemented`, torch 2.14): the cross-attention decoder uses
  `CloudAttention(fused=False)`, the `einsum` form. A query of one point gains
  nothing from a fused kernel anyway. The encoder may keep it: a residual
  differentiates the decoder in `x`, the encoder only once, in the
  parameters.
- `ContinuousPatchAttention` writes its two brackets as one matrix-vector
  product per head: the patch side (`K v(k)`, `V v(k)`, `(P, n d)` per head)
  does not depend on `x`, the query side does. Written as
  `einsum("n,nhd,knhd->hk")`, the head index is a `bmm` batch dimension, and
  torch's `bmm` batching rule copies the unbatched patch side once per point
  under the vmap over collocation points (and per tangent under a Hessian):
  measured 2026-10-26 on `laplacian_2d_disk_patch_attention.py` (8 PDEs,
  256 points), stage 2 above 9 GB on torch, 2.1 GB on JAX. A product
  `matrix @ vector` goes through the `mv` / `mm` batching rules, which fold
  the points into the product: 2.4 GB, every printed error and loss equal to
  JAX's. The values are `sum_k p_hk <r_h, V v(k)_h>` written
  `<r_h, sum_k p_hk V v(k)_h>`, so that the point-dependent `p_h` is again
  the vector. The einsum form is kept as the reference in
  `test_the_patch_layer_is_its_attention_formula`.
