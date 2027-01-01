# nonlinear_approximation/networks: design notes

Docstrings say what a network does; this file says why it is written that way.
See also `structure_preserving_nets/NOTES.md`.

## Embeddings (`embeddings.py`)
- `FourierEmbedding(learnable=False)`: frozen frequencies fix the band the
  network can represent once and for all, which is often the point of choosing
  them; `True` makes them parameters like the weights (the classical
  "learnable Fourier features").
- `BoxEmbedding` ("box", 2026-11-29): affine map of the domain's bounding box
  onto `[-1, 1]^d`, written for the 3D aneurysm PINNs (a tube 12 long; `z`
  raw saturates the first `tanh` layer). An embedding rather than an
  approximation-space pre-processing: it travels with the network, so
  `fine_tune` and a transfer to a stretched geometry keep the same input map
  (re-deriving it from the new box would change the function). Bounds are
  Python floats (`ValueEquality`): constants of the network, two networks
  built alike share their compiled programs.

## PirateNet (`pirate_net.py`)
- Follows the authors' reference JAX implementation (the `pirate` branch of
  https://github.com/PredictiveIntelligenceLab/jaxpi, `jaxpi/archs.py`). Each
  block mixes its output with its input through a trainable `alpha`
  initialised to 0 (the paper's default), so the network starts as a shallow,
  near-linear map (each block is the identity) and grows in complexity during
  training.
- Random weight factorization (a complementary trick of the paper) is not
  implemented: it is a generic reparametrization of dense layers, independent
  of the adaptive residual architecture, which `Linear` does not support
  either.

## ScannedMLP (`scanned_mlp.py`)
- The interior hidden-to-hidden layers (all but the first and last, which
  generally have another shape) are stacked into `(n_interior, width, width)`
  / `(n_interior, width)` arrays and applied with one `lax.scan`. This trades
  unrolled compilation, whose jaxpr/XLA graph grows linearly with depth, for a
  constant-size scan body: worthwhile for deep constant-width stacks (e.g.
  `hidden_sizes=[20] * 8`); for shallow networks (most PINN examples) `MLP` is
  simpler and just as fast.
- Parameters are drawn with the exact key-splitting sequence of `MLP`, so both
  give numerically identical parameters and predictions with the same
  arguments.
- `get_layer`/`set_layer`/`get_layers`/`set_layers` raise, since the interior
  layers are no longer individual `Linear` instances.
- `scan_weight` / `scan_bias` are declared `trainable(True)` (2026-10-31).
  They were plain fields, hence frozen under the trainable rule: only the
  first and last layers trained (33 of 177 reals for `[8, 8, 8]`). Since the
  stacked arrays are not `Linear` instances, nothing else declares them.

## Cleanup of 2026-10-03
- `ndof()` lives once in `ScimbaModule` (size of every array leaf); six
  networks repeated it. `Linear.ndof` had its own version, wrong: it added
  `prod(self.bias)`, the product of the bias values, instead of its size.
- The parameter-free activations (tanh, silu, gelu, sigmoid, softplus, hat,
  regularized hat, identity) are one `Elementwise(name)` class over the
  `ELEMENTWISE` table; nothing outside `activation_function` used the eight
  classes. `Wavelet` and `RbfSinus` were empty and are gone.
- `AdaptativeTanh` computed `(e^{ax} - e^{-ax}) / (e^{ax} + e^{-ax})`, which
  overflows to `inf / inf` (NaN) once `|a x| > 88` in float32; it is
  `jnp.tanh(a x)` now.
- `IsotropicRadial` raised a norm to its own order: the norm has no derivative
  at the centre (NaN gradient at `x = m`); it sums `|x - m|^p` instead.
- `PirateNetBlock.alpha` was created in float32 whatever the default dtype, so
  a trainable parameter stayed in single precision under x64.

## Eager forward passes stay eager (measured 2026-11-16)

- Tried: every `ScimbaModule.__call__` jitted when called eagerly on arrays
  (one program per module structure and input shape, fallback to eager on a
  concrete read). On the 18 test files that evaluate networks most (MLP,
  PirateNet, ResNet, adapters, FNO, graph layers) it compiled 161.8 ->
  169.2 s and ran 74 -> 79 s: the eager single-primitive programs (`dot`,
  `add`, `tanh` per shape) are shared by every network of the process, the
  jitted forward pass only by networks of one structure. Reverted. The
  forward pass inside a training step or a solver is jitted by its caller
  anyway.

## `ScannedMLP` hidden layers: one module-level program (2026-11-17)

- The interior `lax.scan` ran eagerly with a body closure made at each call,
  so every eager forward pass (also under an eager `vmap` / `grad`) compiled
  the same scan again. It is now `_hidden_layers`, a module-level `jit` (one
  program per network structure and input shape, inlined inside a trace).
  Measured serially, cold cache: test_adapter_families 1038 -> 983 programs,
  test_scanned_mlp 160 -> 151, test_checkpoint 378 -> 372, test_second_order
  652 -> 651 (2228 -> 2157, 32.9 -> 31.3 s of compilation). Unlike the
  whole-`__call__` jit tried above, this one only replaces a program that was
  already per-call, so it cannot lose sharing.
