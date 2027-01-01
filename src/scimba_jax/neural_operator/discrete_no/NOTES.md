# neural_operator/discrete_no: design notes

Docstrings say what the discrete operators do; this file says why.

## Two families of neural operators (`abstract_neural_operator.py`)
- `physic_no.AbstractPhysicNO` is the physics-informed one: an encoder reads
  a physical model, a propagator maps its coefficients, and the decoder is a
  function of `(beta, x)`, so the solution can be evaluated anywhere. That is
  what makes a PDE residual computable on it, and what a FEM/DG scheme turned
  into an operator needs. The price is paid in full-data mode: an FNO written
  that way must end on a plain Fourier transform rather than an FFT, since it
  answers at arbitrary points.
- `discrete_no` is the other family: an operator between discrete function
  spaces, values of `p` functions in, values of `q` functions out, on the same
  support. Nothing is evaluated off that support, which is what buys the FFT
  of a true FNO, or the input-dependent query of a standard transformer.
- One contract: an operator acts on a single sample; `NOProjector` adds the
  batch axis with `jax.vmap`. The abstract class says nothing about shapes:
  the layout of the `n` points (flat cloud, cartesian grid `(n1, n2)`, graph)
  and where channels sit are the architecture's business only.
- Coordinates are channels: an operator that needs positions receives them
  concatenated into its input channels, as a standard FNO does. Nothing in the
  interface knows about geometry.
- Parameters are explicit: one simulation is a pair `(u, mu)`, batched
  together (`jax.vmap(operator)(batch_u, batch_mu)`, one `mu` per sample). An
  architecture uses them by modulating its weights, e.g. `K(mu) = W . phi(mu)`.
  `mu` defaults to `None` so a non-parametric problem stays as short to write
  as before.
- `ndof` counts through `auto_partition`, the way the optimiser counts, so a
  frozen block or backbone is excluded exactly as during training.

## Pointwise operators (`pointwise_operators.py`)
- The local (`W`) part of an FNO layer on its own: the smallest non-trivial
  operators, on which the API is validated, since their exact answer is known
  on data produced that way.
- `PointwiseLinearOperator` carries no information between points.
  `PointwiseMLPOperator` is local but nonlinear: it separates "the data is
  pointwise" from "the data is pointwise up to a nonlinearity", and cannot
  represent anything nonlocal whatever its depth, which is the point.

## FNO (`grid_based/fno.py`)
- Three pieces, the restriction / propagation / reconstruction triplet:
  `G = Q o B_L o ... o B_1 o P`. The lifting `P` is a local MLP
  (`ChannelMLP`) from `in_channels` to `hidden_channels`; it acts point by
  point, invents no spatial correlation and only gives the blocks room to
  work. The `FNOBlock`s do all the nonlocal work at constant
  `hidden_channels`. The projection `Q` is the inverse local MLP down to
  `out_channels`.
- The number of functions is what the user declares: `in_channels` and
  `out_channels` (1 by default) alone size the two MLPs; between `P` and `Q`
  everything lives at `hidden_channels`.
- The resolution is never fixed. Block weights are indexed by mode, not by
  grid point; `grid_data` only checks Nyquist at construction and carries the
  domain. An FNO trained on one grid can be evaluated on another: the property
  that distinguishes it from a U-Net, and nothing in the class may take it
  back.
- Coordinates are channels, hence functions: `use_coordinates` evaluates them
  on the incoming grid rather than attaching a fixed array (nothing is read
  from `grid_data.grid`, which has the declared size and would fix the
  resolution). A finer input gives finer coordinates, not a shape error. This
  is what a user concatenating them to `u` would do; the class only saves the
  line. The bounds are read off `grid_data.domain`, which `GridData` keeps in
  its `aux_data` keyed on `(type, bounds)` (`_BoundsKeyed`, data_for_no
  NOTES 2026-10-04): they are compile-time constants, and two domains with
  different bounds compile two programs. (Corrected 2026-10-31: this line
  said the bounds were dynamic leaves sharing one executable.)
- `_AbstractFNO` writes the lifting / blocks / projection chain, shape checks
  and coordinates once; subclasses only say how to build a local MLP, build a
  block and apply them. `FNO` has fixed weights; `FNOModulated` has
  `W . phi(mu)` everywhere (lifting, mode weighting, channel mixing,
  projection), so the whole network changes with the PDE parameter without
  relearning any weight. `param_size` (dimension of `mu`) is mandatory and
  goes through `block_kwargs`, like `latent_size`.
- Like the whole discrete family, both act on one sample; the batch is added
  by `jax.vmap`, one `mu` per simulation.

## `DiscreteGeoFNO` (`grid_based/geofno_operator.py`)
- A `GeoFNO` decodes to a function and answers anywhere, which a PDE residual
  needs; an `AbstractNeuralOperator` answers with an array on a fixed support,
  which a data loss needs. They are the same operator seen from two sides, and
  this class is the discrete side: it stores the support (grid, mesh, cloud),
  calls the encoder and propagator, and evaluates the decoder there.
- Why a class rather than a second implementation: a data-only run needs no
  physical models, residual objects, domain samplers or functional-field
  registry; it needs an array in and an array out. Going through the
  physics-informed pipeline costs all that machinery and, measured on the disk
  example, a factor 20 in time: a registry of 320 entries makes every read of
  the source evaluate 640 `select_n` under `vmap`. It also cost a full day to a
  silent batching bug that a data pipeline cannot have, since arrays batch by
  themselves.
- Weights are shared, not copied: training here and then handing the same
  object to a `PhysicNOProjector` continues from where the data left off. Fit
  the data first, add the physics second (the order Franck's method
  prescribes) without changing objects.
- `output_points` need not be the input points: the decoder is continuous, so
  a model can be trained on one support and evaluated on another.
  `evaluate_at` is what a discrete operator cannot offer: the support is an
  argument rather than a property of the weights. Zero-shot super-resolution
  is this method, not a separate mode. `mu` is unused: the geometry is carried
  by the deformation and the PDE data by `u`.

## `PhiFEMFNO` (`grid_based/phifem_fno.py`)
- Duprez, Lleras, Lozinski, Vigon, Vuillemot, *Phi-FEM-FNO: a new approach to
  train a Neural Operator as a fast PDE solver for variable geometries*
  (arXiv 2502.10033). The domain travels with the data as a level-set channel.
- The network predicts `w`, never `u`: `u = phi w + g` vanishes wherever `phi`
  does, exactly on the boundary, whatever the network learned. The Dirichlet
  condition is a property of the architecture rather than a loss term. The
  paper measures the alternative (predicting `u`, `predict_solution=True`):
  slightly worse, and it gives up the exact boundary condition; it is there to
  be measured, not preferred.
- The loss compares `w`, deliberately: the reconstruction is exact and
  parameter-free, so losses on `w` and `u` differ only by the weight `phi`,
  small near the boundary, which would stop the network from being told about
  the region the method exists to handle.
- Why a class: which channel carries what, whether the lifting `g` is present,
  and whether the network answers `w` or `u` change, and live here rather than
  in every script. The backbone is held, not subclassed, so an FNO can be
  swapped for anything answering `(u, mu) -> array`.
- `phi_channel=1` is the layout `(f, phi)` and `(f, phi, g)` share. With
  `lifting_channel=None` the operator imposes `u = 0`; a non-homogeneous
  condition needs both this channel and a solver that produced its `w`
  accordingly.
- Two shapes: the network works on `(..., side, side, channels)` and the
  reconstruction reads `phi` from the input, so it needs the same layout.
  Nothing reshapes on the caller's behalf: a silent transpose between a
  solver's DOFs and a network's grid produces a plausible picture and a wrong
  answer.
- `reconstruct` is split from `solution` so a stored prediction (read from a
  file, or produced in a batch) becomes a solution without rerunning the
  network.
- `boundary_residual` is not machine zero and should not be: the solution is
  exactly zero where `phi` vanishes, but a grid node rarely falls there; on the
  band `|phi| < tolerance` it is bounded by `tolerance * max|w|` and shrinks
  with the tolerance, not with training. It checks that the construction holds
  (it stops holding under `predict_solution`); it is not an accuracy.

## U-Net (`grid_based/unet.py`)
- The skip connection (encoder map concatenated to the decoder map before the
  convolutions) is what distinguishes a U-Net from a plain encoder-decoder:
  without it all fine detail has to pass through the bottleneck.
- `GridData` says how many points each direction has, and the input shape is
  checked against it; it also provides the coordinates that `use_coordinates`
  appends (coordinates are channels, per the discrete-operator rule).
- Upsampling is parameter-free nearest-neighbour: what must be learned is
  learned by the following convolutions.
- The grid must halve `levels` times, checked at construction: otherwise the
  shapes no longer match at the skip concatenation and the error is obscure.
- `_AbstractUNet` writes levels, widths, skips and pooling once; subclasses
  only build and apply a convolution. `UNetModulated` makes every convolution
  a `ModulatedConvolution`, so the whole network changes with the PDE
  parameter without relearning any weight; `param_size` is mandatory, through
  `conv_kwargs`, like `latent_size` or `hidden_sizes`. Both act on one sample;
  the batch comes from `jax.vmap`, one `mu` per simulation.

## GINO (`pointcloud_based/gino.py`)
- Li, Kovachki, Choy, Li, Kossaifi, Otta, Nabian, Stadler, Hundt,
  Azizzadenesheli and Anandkumar, *Geometry-Informed Neural Operator for
  Large-Scale 3D PDEs* (arXiv 2309.00583).
- An FNO needs a regular grid, a geometry is a point cloud; GINO puts a
  transfer between them rather than weakening either. The two GNOs are kernel
  integrals truncated to a ball (`layers/pointcloud_based/
  cloud_grid_kernel_layer.py`); the FNO in the middle is the ordinary one on
  purpose, so the expensive, well-understood part runs on a structured grid
  whatever the geometry does.
- The geometry is the input twice: the cloud says where the surface is, the
  SDF says where everything else is relative to it. The paper feeds both, and
  the SDF is what the FNO sees: `v_0 = GNO(cloud)`, `v = FNO([v_0, sdf])`
  (the paper's "concatenated with the SDF input evaluated on the same grid"),
  `u = Q(GNO(v))`. Without the SDF the FNO gets a field that is zero wherever
  no cloud point came near and must infer the domain from that alone.
- The latent grid is a numerical choice, not the data's: it should cover the
  geometry and be fine enough that the ball of radius `radius` reaches a few
  nodes; nothing forces it to resolve the geometry.
- `cloud_channels=0` (default) is the paper's setting: the geometry's
  positions are the input and the encoder's kernel carries them.
- `gno_channels` is worth setting smaller than `hidden_channels`: a GNO kernel
  produces an `(out, in)` matrix per pair, so a decoder at 32 channels emits
  1024 numbers for each of the `n_points * n_neighbors` pairs, 23 million per
  sample on a 512-point cloud with a 45-node stencil. At 8 channels it is 64;
  the FNO keeps its own width either way.
- `grid_input`, when the same for every sample (fixed geometry), is stored as
  a frozen `jnp` leaf; passing `grid_input=` to a call overrides it per sample,
  which a dataset of different shapes needs.
- The projection is the pointwise `Q` of an FNO read at the query points: the
  decoder answers in the latent width, `Q` brings it down.

### Two classes: who owns the cloud
- `GINO` holds its clouds: one geometry for the life of the operator, stencils
  built once, every forward pass is kernels plus FNO. Its call is the plain
  `(u, mu)` of the discrete family, so it drops into `NOProjector` unchanged.
  The clouds and stencils are `jnp` leaves no field declares trainable: the
  door rule freezes them and the optimiser sees only the kernels, the FNO and
  the projection. `output_cloud` defaults to `input_cloud`, the usual case (a
  field on the surface).
- `GINO` drops its `PointCloudData` once the layers have read them, and this
  is not tidiness: a `PointCloudData` carries a CSR neighbour graph whose
  length depends on the geometry, so keeping one would key `jit` on that
  length and give every shape its own executable. The layers keep positions
  and weights, of fixed shape.
- In `GINO.__call__`, `u` is the field on the cloud, not the grid: the
  discrete contract is values on the support in and out, which lets it drop
  into `NOProjector` when the geometry is fixed and the source varies. The
  grid input travels separately because it is usually the same for every
  sample.
- `VaryingCloudGINO` takes the cloud with the call: the paper's setting (a
  dataset of shapes, one operator), more expensive to train since both
  stencils are rebuilt and differentiated through at every sample.
- What makes its batch legitimate: only `cloud_point` and
  `integration_weights` are read from the cloud, both of fixed shape at a given
  cloud size; the neighbour graph (CSR length geometry-dependent) is never
  touched. A stack of clouds is then a batched pytree and `vmap` goes through.
  This is a property to test, not to assume: a batch that merely runs would
  look identical if every member silently read the same shape.
- `grid_input=None` in `VaryingCloudGINO` uses the stored one, right only if
  the shape is fixed and the sampling varies. `cloud_weights` are the encoder's
  Riemann-sum weights over the physical domain; with bare positions and no
  weights, `1 / n_in` is used, a quadrature of nothing but a uniform draw on a
  domain of unit measure.
- Same weights both ways: neither class specialises the maths, so a model
  trained one way can be read by the other, which makes the cheap class a
  sanity check on the expensive one.

## Attention operators (`pointcloud_based/attention_no.py`)
- `TransformerNeuralOperator` (arXiv 2406.06486 sec. 4.2): pointwise lift of
  `(u(x), x)` (the positional encoding of eq. 14), post-norm encoder layers
  (eq. 10, `W_1 = W_2 = I` as in the paper's experiments), pointwise
  projection. `decoder=True` adds a cross-attention layer whose queries are a
  lift of `query_points` alone, so the output is read at points that carry no
  input; its norm is `"layer"` since the query cloud has no weights.
- `PatchTransformerNeuralOperator` (sec. 4.3, ViT neural operator) with a
  pointwise lift, as the paper's FANO (sec. 4.4) does: a dense lift of a
  flattened patch would tie the network to one number of nodes.
- `Transolver` (arXiv 2402.02366 eq. 6): pre-norm layers, an MLP lift of
  `(u(x), x)`, a final norm before the projection (as the paper's code).
- The three take `mode` and `norm` and pass them to every attention and every
  normalisation. The support is stored (geometry, frozen) and can be
  replaced at the call (`points`/`weights`, or `patches`): that is how a model
  trained on one discretisation is evaluated on another.
- Validation on the lopsided domain:
  `examples/examples_jax/neural_operators/discrete_no/attention_lopsided_laplacian.py`.
- Measured on the lopsided domain (2026-10-13), 1024 sources, lr 3e-3 with a
  cosine decay, steps 500 (transformer) and 2000 (the two others); mean
  relative L2 error on 64 test sources, trained on 49 cells x 4x4 nodes, the
  two other columns zero-shot:

  | model | trained | 6x6 nodes | other mesh (88 cells) |
  |---|---|---|---|
  | transformer nn | 20.3 % | 20.3 % | 30.3 % |
  | transformer no | 20.4 % | 20.4 % | 20.4 % |
  | patch nn | 7.6 % | 16.3 % | n/a |
  | patch no | 8.8 % | 8.8 % | n/a |
  | transolver nn | 8.0 % | 8.0 % | 19.1 % |
  | transolver no | 8.3 % | 8.3 % | 8.3 % |

  The cloud networks in `"nn"` integrate against the point density, which a
  new mesh changes; the patch network in `"nn"` depends on the number of
  nodes per patch.
- The patch network is not transferred to another macro-mesh: its patches
  are part of the operator (attention runs between them), so it is defined
  for one partition; only the discretisation inside each patch may change.
  The example skips that case (measured anyway before the rule: 10.5 % nn,
  11.4 % no, both modes off by a similar amount).
- ⚠ `NOProjector.project(n_epochs=...)` counts optimisation steps, one
  minibatch each. A `CosineDecay` sized `n_epochs * n_batches` decays over a
  fraction of the run. Measured on the patch network: 1000 steps with such a
  decay gave 8.9 %, 8000 steps with the decay on 8000 gave 3.0 % (256
  sources) and 2.8 % (1024 sources). Smaller rates (1e-4, 3e-4) and a warmup
  were worse than 3e-3: the models underfitted, they did not diverge.
