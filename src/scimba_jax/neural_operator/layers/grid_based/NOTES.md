# neural_operator/layers/grid_based: design notes

Docstrings say what the grid layers compute; this file says why.

## Padding and cropping (`padding.py`)
- A spectral transform never sees the field it is given: it sees its implicit
  extension outside the domain (periodic for the FFT, even for the DCT, odd
  for the DST). If that extension is discontinuous at the boundary, the
  spectrum pays in high frequencies (Gibbs), and truncation to low modes
  becomes disastrous. These layers choose the extension instead of suffering
  it.
- This is what an FNO does on a non-periodic domain: a few cells of zeros, so
  the extended field is zero at both ends and the periodic junction is
  continuous.
- `PADDING_MODES`, name, extension, matching transform:
  - `zeros`: zeros; FFT (FNO usage);
  - `even`: mirror with the edge repeated, `2 1 | 1 2 3`; DCT-II;
  - `mirror`: mirror without repeating the edge, `3 2 | 1 2 3`; DCT-I;
  - `odd`: antisymmetric about the edge, `-1 0 | 1 2`; DST;
  - `periodic`: copy of the other end, `3 4 | 1 2 3 4`; FFT (already
    periodic);
  - `edge`: edge value repeated, `1 1 | 1 2 3`; none, raw smoothing.

## Spectral linear layers (`spectral_linear.py`)
- The only learned part of an FNO: the transforms are parameter-free changes
  of basis, and everything the network decides happens here.
- For each retained mode `k`, a dense matrix `R[k]` in `C^{c_out x c_in}`. It
  mixes channels mode by mode and does not mix modes: block-diagonal in mode.
  That makes it equivalent to a convolution (an operator diagonal in Fourier
  is a convolution) and bounds its cost to `prod(modes) * c_in * c_out`
  instead of the square.
- Real weights, complex spectrum: real and imaginary parts are two separate
  real arrays recombined at the call. A complex parameter would go through
  `ravel_pytree` and the library's optimisers (natural gradient included),
  with complex-gradient conventions they do not handle; two real arrays avoid
  the question. For a DCT or DST (real spectrum) the imaginary part does not
  exist.
- `separable=True`: one complex per channel and frequency instead of a
  `C x C` matrix per mode. The layer then only weights each frequency of each
  channel and does not mix channels at all; the mixing must happen elsewhere
  in the architecture. Far fewer parameters. Different channel counts make no
  sense without mixing, hence the error.
- The modulated version carries one more axis, contracted with `phi(mu)`: the
  same `R(mu) = W . phi(mu)` pattern as the convolutions. The tensor grows
  fast: `prod(modes) * c_in * c_out * q`, counted twice for real and imaginary
  parts. At `modes = (12, 23)`, `c = 32`, `q = 8` it is already 4.5 million
  reals. The effective tensor is a sum of `q` terms, so the initial scale is
  `1/sqrt(c_in * q)`, otherwise its amplitude grows with `q`.

## Spectral transforms (`spectral_transforms.py`)
- The choice between the three is not cosmetic: each diagonalises the
  Laplacian for a different boundary condition, because each corresponds to a
  way of extending the field outside the domain. FFT: periodic extension,
  periodic condition. DCT-II: even extension, Neumann (zero normal
  derivative). DST-I: odd extension, homogeneous Dirichlet (zero value).
- An FFT on a non-periodic field imposes a jump at the boundary, paid in high
  modes (Gibbs): the reason for the padding layers that go with these
  transforms.
- `axes` picks a subset of axes, which a factorised FNO needs (it transforms
  axis by axis).
- `n_modes` truncates to the lowest frequencies. Truncation lives here, not in
  the linear layer, so everything downstream works on an already small
  spectrum.
- Truncation of a full FFT axis is symmetric, and this is not a detail: keep
  frequencies `0..keep-1` and `-(keep-1)..-1`, so `2*keep-1` entries (positives
  first, negatives last in the FFT layout, so both ends are kept). Keeping
  `keep` on each side would keep `-keep` and drop `+keep`: for a real field,
  whose half spectrum imposes `X[-k] = conj(X[k])`, the asymmetry breaks
  Hermitian symmetry and the inverse no longer returns the projection of the
  field but another field. The inverse puts the zeros in the middle (where the
  high frequencies of a full FFT sit); since the kept block has `2*keep-1`
  entries, the cut falls at `(size + 1) // 2`.
- The real FFT's last axis returns a half spectrum (negative frequencies
  follow from the field being real).
- No layer has a learned parameter: they are changes of basis. What is learned
  acts in mode space (`spectral_linear.py`).
- DST-I is computed by an FFT of the odd extension of length `2n + 2`, which
  also explains its boundary condition (an odd field vanishes at both ends).
  Orthonormal and symmetric, so involutive: its own inverse. JAX does not
  provide it (only the DCT). `InverseSineTransform` exists only to carry the
  truncation and zero-filling.

### `ValueEquality` on `_AbstractSpectralLayer`
- Not decoration. These layers carry no array, so they land whole in the
  `aux_data` of what holds them (a `SpectralConvolution`, hence an
  `FNOBlock`, hence an `FNO`). JAX compares `aux_data` with `==` to decide
  whether two pytrees share a structure, and without `__eq__` that falls back
  to identity. Measured before the fix: two FNOs built with exactly the same
  arguments had different treedefs, so no executable was ever shared between
  two instances, and a GINO evaluated on two geometries compiled twice. The
  mixin applies because every attribute is a plain Python value.

## Convolutions and pooling (`convolution.py`)
- One code for dimensions 1, 2 and 3; only `dim` changes.
  `lax.conv_general_dilated` needs a batch axis, added and removed inside the
  call so the one-sample contract holds from outside.
- `_convolve` takes the kernel as an argument rather than a field, so the
  fixed-kernel and `mu`-dependent convolutions share exactly the same
  computation.
- `ModulatedConvolution`: the `ModulatedLinear` idea carried to the kernel,
  `K(mu) = W . phi(mu)`; contracting the last axis gives an ordinary kernel
  and the convolution is exactly that of `Convolution`. `q` is the number of
  base kernels the layer can mix. The effective kernel is a sum of `q` terms,
  so the initial standard deviation scales as `1/sqrt(fan_in * q)`, otherwise
  it grows with `q`.
- `Convolution` init is Glorot-like: the standard deviation decreases with the
  number of inputs feeding one output neuron.
- `MeanPooling` divides the sum by the number of points actually covered,
  obtained by reducing an array of ones with the same window. Otherwise a
  window straddling the boundary (`"SAME"` padding) would be divided by its
  nominal size and the mean would be wrong.

## FNO layer (`fno_block.py`)
- After arXiv 2512.01421, sections 3.4.3 to 3.4.5, which describes what
  NeuralOperator 2.0.0 does.
- The spectral convolution composes transform, linear layer in mode space and
  inverse transform. It sees only the retained low modes: its global reach and
  its limit.
- The block adds channel mixing in physical space and two skip paths. The two
  branches are complementary: the spectral convolution captures long-range,
  low-frequency correlations; the channel mixing, unbounded in frequency since
  it acts pointwise, restores the fine detail lost to truncation. The skip
  paths carry the full band and shorten gradient paths. Both start from the
  block input, so the channel-mixing skip also bypasses the spectral branch.
- Equation (42) and the paper's pseudocode disagree slightly, and the
  pseudocode describes the shipped code: the second normalisation comes after
  adding the MLP skip path, where the equation puts it before. The code follows
  the pseudocode.
- Channel convention: the paper works in `(B, C, N_1, ..., N_d)` (channels
  second); here, as everywhere in scimba, channels are last and a layer acts
  on one sample.
- Not implemented: `dropout` (zero by default in the paper) and the
  `preactivation` argument, which the paper mentions without describing the
  combinations it produces.
- `norm` (`N_k` in the paper, nature not fixed in that section) is any
  callable, or None.
- `channel_mlp_expansion=0.5` is the paper's value.
- Skip connections are not modulated, even in the modulated block: they are
  bandwidth shortcuts, not physical operators, and modulating them would
  multiply their cost by `latent_size` for a role the parameter does not
  change.

### Resolution read from the input
- `SpectralConvolution` reads the resolution from the input rather than
  fixing it at construction: weights are indexed by mode, not grid point, so
  they act at any resolution that respects Nyquist. Training at one resolution
  and evaluating at another is the central FNO property, and fixing it at the
  constructor would remove it. `shape` only checks Nyquist at construction.

### Spectral bases (`SPECTRAL_BASES`)
- Not cosmetic, and not only about the decoder: a cosine or sine basis makes
  every latent field satisfy the matching boundary behaviour at every layer
  (a sine basis vanishes at the boundary, so a Dirichlet condition survives
  the whole propagator). A Fourier basis makes every latent field periodic,
  silently wrong on a non-periodic domain; padding or a Fourier continuation
  exists to patch that. The block's `basis` applies to every layer, not only
  the last, which is what keeps a sine latent field zero on the boundary
  through the whole propagator.
- A DCT or DST has a real spectrum: complex weights there would silently
  return a complex field from a real one.
- `truncated_mode_shape` depends on the basis, and a mistake is not an
  approximation but a shape error deep in an `einsum`: on a full FFT axis the
  truncation is symmetric (`-(k-1)..k-1`, `2k-1` entries), the last axis
  carries a half spectrum (`k`), and a DCT or DST has no negative frequencies
  (`k` per axis).

### Kwargs forwarded one by one (`FNOBlock._new_spectral`)
- Every new argument must be added there: a forgotten one does not raise, it
  keeps its default. Seen on `basis`: the operator asked for a sine basis, the
  blocks stayed Fourier, and the only symptom was a parameter count 3.9x too
  large (complex spectrum and `2k-1` modes per axis instead of `k`). The same
  holds in `ModulatedFNOBlock._new_spectral`.
