# neural_operator/physic_no: design notes

Docstrings say what the physics-informed operators do; this file says why.
`solver_based/` has its own `NOTES.md`.

## DeepONet (`abstract_deeponet.py`)
- Lu, Jin, Pang, Zhang, Karniadakis, *DeepONet: Learning nonlinear operators
  for identifying differential equations based on the universal approximation
  theorem of operators*, https://arxiv.org/pdf/1910.03193.

## Field encoding (`grid_based/field_encoding.py`)
- Shared by `PhysicInformedUnet` and `PhysicInformedFNO`, which read exactly
  the same thing off a model: the PDE's data conditions the operator, and
  which data does not depend on what comes after.
- Boundary residuals are left out on purpose: their right-hand side lives on
  the boundary and receives the normal with the point (`f_type` `"x"` ->
  `"x_n"`), so it has neither the signature nor the domain that grid
  evaluation requires. A model whose boundary data must enter the network
  overrides the operator's `encoder`, as does one whose interesting field is a
  coefficient stored elsewhere.

## `PhysicInformedFNO` (`grid_based/physic_informed_fno.py`)
- A discrete FNO ends with an inverse FFT: its output lives on its training
  grid, enough to fit data, not enough for a physics loss (a residual is
  differentiated in `x` at points a sampler chooses, and a field known only at
  nodes cannot be). This operator keeps everything up to the last spectral
  weighting on the grid and replaces the final inverse transform by the same
  series evaluated at an arbitrary point. `beta` is a spectrum rather than a
  field, and the decoder turns it back into a value.
- A finite sum of smooth modes is differentiable in `x` to any order by
  autodiff: what separates it from the Q1 expansion of `PhysicInformedUnet`,
  whose second derivative is piecewise zero (fine for an energy, not for a
  strong residual).
- Versus PINO: PINO also puts a PDE loss on an FNO but differentiates in the
  spectral domain (multiply by `ik`), exact and cheap but assuming
  periodicity, a constraint strong enough that a separate line of work lifts
  it by Fourier continuation on non-periodic domains. Here the series is
  evaluated pointwise and autodiff does the rest: an arbitrary evaluation
  point (a collocation sampler can drive the loss), and the freedom to pick a
  basis that matches the boundary condition instead of fighting it.

### The basis, the option that matters most (every layer, not just the decoder)
- `fourier`: periodic; silently wrong on a non-periodic domain (padding or
  Fourier continuation exists to patch it).
- `cosine`: zero normal derivative at the boundary, homogeneous Neumann for
  free and exactly.
- `sine`: zero value at the boundary, homogeneous Dirichlet for free and
  exactly. Measured at 0 and 1.5e-15 at the boundary against 1.6 inside.
- But the projection undoes it: `Q` acts after the series and `Q(0) != 0` as
  soon as it has a bias, so a sine basis alone does not give a Dirichlet
  solution end to end. Three ways out, the caller's choice: a boundary term in
  the loss; a `projection` without bias; or `boundary`, a final
  `(x, u) -> u` imposing the condition by construction (`g + phi(x) u` with
  `phi` vanishing on the boundary), as scimba's strong-BC PINN examples do.
- `CONTINUOUS_SYNTHESES` shares its keys with `SPECTRAL_BASES`, which
  guarantees the decoder evaluates the series the propagator produced; a
  mismatch shifts the field by half a cell without raising.
- `PhysicInformedFNO.encoder` was that mismatch (2026-10-31, user
  decision): it sampled the data on `grid_data.grid` (`linspace`, both ends)
  and handed them to the transform, which assumes the basis' nodes. It now
  samples on `self.synthesis.nodes()`, the nodes of the transform and of the
  decoder (`test_the_encoder_samples_on_the_nodes_of_the_transform`).
- `CONTINUOUS_ANALYSES` (the paper's equation 12) has no Chebyshev entry, and
  needs none: the paper shows Chebyshev is the cosine basis seen through a
  cosine deformation, so it comes with the deformation.

### Construction details
- `n_layers - 1` full blocks; the last spectral weighting is split between
  propagator and decoder, which makes the decoder continuous.
- No skip connections in the split block, and it is not a simplification: a
  skip reads the block's input, which lives on the grid, and the decoder has
  only a point. Without them the output is exactly a truncated series, hence
  differentiable in `x` to any order.
- The propagator stops before the inverse transform on purpose: the
  coefficients are what the decoder needs to evaluate the series anywhere,
  the whole difference with a discrete FNO.
- `projection="mlp"` (two layers with GELU) is the reference
  implementation's default; `"linear"` (one pointwise linear layer) is how the
  papers describe `P` and `Q`, cheaper, and the natural choice when a strong
  boundary condition is imposed afterwards.
- `input_scale` is not cosmetic: on a Laplacian the source carries the
  eigenvalues, so it is about a hundred times larger than the solution, and
  feeding that straight into a GELU network is a known way to learn nothing.
  The discrete FNO examples divide by one constant read off the training set
  (`float(jnp.std(f_train))`); this is the same knob.
- The encoder works under `stop_gradient`: the PDE's data is an input, not a
  parameter.
- `beta` stacks real and imaginary parts so it is always real: it travels
  through `ParamFunction`, whose bookkeeping is written for real arrays
  (`dims["beta"] = prod(shape)`). Stacking is cheaper than betting that a
  complex leaf survives every path.

## `GeoFNO` and `ResidualDeformation` (`grid_based/physic_informed_fno.py`)
- Geo-FNO (Li, Huang, Liu, Anandkumar, 2022): an FFT needs a uniform grid, a
  physical domain rarely is one, so learn a map that straightens it;
  everything spectral happens in the latent square and the deformation
  carries the geometry. `grid_data` is the latent grid, not the physical
  domain.
- The class docstring used to say the deformation is used in both directions
  (encoder at `T^-1(y_grid)`, sampling the fields exactly there with no
  interpolation, quadrature or projection error; Geo-FNO interpolates because
  its data is a fixed mesh, and the continuous analyses exist for that case).
  The current encoder (below) uses no inverse; this description matches the
  earlier version.
- The boundary condition survives the deformation only if the map respects
  the boundary: with a sine basis the series vanishes on the latent square's
  edge, which gives Dirichlet on the physical boundary exactly when `T` maps
  one onto the other (true of an analytic map chosen for it, not of an
  unconstrained learned one). A learned deformation may move the boundary
  inward, and nothing raises.
- `deformation`: an `InvertibleFunction` (analytic, nothing to learn) or an
  `InvertibleNet` (learned) share the protocol (`__call__`, `backward`), so
  neither is special-cased.
- `learn_deformation=True` leaves the deformation as it comes, so its own
  declarations decide (an `InvertibleNet` declares its weights and trains; an
  analytic map declares nothing and does not move). `False` wraps it in
  `trainable(..., False)`, the pre-trained case: the whole subtree is frozen.
- `sample_points` are where the fields are read, in the physical domain,
  independent of the deformation on purpose: it is the data's own sampling (a
  mesh, a point cloud), and letting it move with the thing being compared
  would make the comparison circular.
- `sample_area` is the physical area each point stands for, not a
  normalisation. The default assumes the points tile a domain of unit measure
  evenly; a sampling that does not must say so, or the quadrature is wrong by
  exactly that factor.
- `boundary` receives the physical point: a strong boundary condition is
  written on the domain one solves, not on the latent square.

### `ResidualDeformation`
- Geo-FNO writes `phi^-1(x) = x + f(x)` with `f` a small feedforward network,
  initialised around the identity. The residual form makes the map usable
  before it has learned anything.
- Measured, and why this class replaced two earlier attempts: an invertible
  network with ordinary random initialisation sent the unit disk onto
  `[-1.49, +0.41]`; the latent points fell outside the cube the series lives
  on, and the operator scored 1.14 relative error, worse than predicting zero.
  Squashing through a sigmoid put them back inside, over a third of the cube
  only, and the score settled at 0.998, nothing learned. Starting from a map
  that already works removes the problem.
- Nothing inverts, and nothing needs to: with the continuous analysis at the
  encoder the deformation appears only inside the basis functions
  (`psi_k(T(x))` on both sides), so it may be an ordinary residual network;
  an `InvertibleFunction` or `InvertibleNet` fits the same slot (forward pass
  only).
- `factor` with `offset` places a domain of any extent inside the unit cube
  (`0.5 / R` and `0.5` for a disk of radius `R`). A small `scale` keeps the
  start near the affine map.

### The encoder projects (paper's equation 12)
- No inverse deformation anywhere. An earlier version read the fields at
  `T^-1(grid nodes)`, simpler but demanding that `T` cover the latent cube,
  otherwise most nodes pull back outside the physical domain and the network
  is fed values from nowhere. Measured, a map learned from scratch cannot
  deliver that: 0% of the disk in the cube, 1.14, then 0.998 once squashed
  (the level of predicting zero). Projecting only asks that `T` land in the
  cube, which the residual parameterisation gives from the first step.
- The weights are `n |det J_T(x_j)| a_j`, with `a_j` the physical area (the
  paper's `m(x)`). Both factors are needed and neither is obvious: the
  Jacobian pays the change of variables (the sum is a quadrature in the latent
  variable, the points are spaced in the physical one); the `n` restores the
  discrete-transform convention, which the analysis reproduces with weights of
  one at the nodes, not `1/n`.
- Measured, a silent failure: with `|det J| / n` the coefficients came out
  1024 times too small, the latent field was numerically zero, and the
  operator learned the family mean without ever seeing the source. Every
  variant scored the same 0.48-0.53 whatever its width, learning rate or epoch
  count: a floor that looked structural and was a normalisation.
- The two factors cancel when the points were drawn as `T^-1(nodes)`:
  `|det J_T| a_j = 1/n`, so the weights are one. The case to check a new
  sampling against.
- `encode_values` is split from `encoder` so one operator serves two
  pipelines: a `PhysicNOProjector` hands over a physical model and the fields
  are read off it; a plain `NOProjector` hands over an array, as a
  data-driven operator is normally trained. Same weights, same forward pass,
  two front doors. It is also the tabulated route: values at fixed points need
  no callable, hence no functional-field registry, which both made the batch
  silently wrong here and cost a factor 20 in time.

## `PhysicInformedUnet` (`grid_based/physic_informed_unet.py`)
- The pattern of every PhysicNO: predict degrees of freedom on a basis, here
  a fixed one. The decoder does the conceptual work: it returns a function of
  `(beta, x)`, evaluable anywhere, hence differentiable by autodiff, hence
  able to carry a PDE residual. The U-Net alone cannot: it only speaks to
  nodes.
- Q1 is C0, which constrains the loss: first derivatives are piecewise
  constant, second derivatives vanish inside each cell. A strong residual
  `-Delta u = f` by autodiff on this expansion is identically zero in the
  cells and the loss sees nothing. Use a formulation needing only first
  derivatives: Deep Ritz, `int(1/2 |grad u|^2 - f u)`, or a Galerkin residual.
- The U-Net is apart in this family: it is born discrete (a `3x3` kernel means
  three cells, so its physical extent shrinks under refinement). An FNO or GNO
  is written in the continuum with its basis already there; here Q1 is
  grafted. This class is a test bench for the mechanics (expansion, residual,
  mixed loss), not the reference case of the pattern.
- The number of DOFs is not free: one value per node is exactly the Q1 count.
  A richer basis (Q2, DG with `k` modes per cell) would need another output
  form from the propagator (a finer grid, or `k` channels).
- The Q1 space is built with scimba's Galerkin infrastructure rather than
  rewritten: it knows how to locate a point, evaluate a basis and handle
  connectivity. `n` points per direction, so `n - 1` cells.
- `storage=False` is deliberate: the decoder only does pointwise evaluation
  and reads no face, so filling the face quadrature would cost a construction
  for tables nobody reads. Switch it on the day a Galerkin residual (which
  integrates over boundary faces) is assembled.
- The decoder's variables are frozen (`trainable(..., False)`): the decoder is
  data, not a parameter. Without this barrier the mesh is reachable by the
  optimiser, which would deform it to pass through the observations: the
  inverse-problem-on-the-disk trap, 1578 active reals for a 337-weight
  network. Acceptance criterion: `ndof() == unet.ndof()`.
- `model_callables` delegates to `field_encoding.interior_rhs_callables`,
  shared with the physics-informed FNO: which PDE data conditions the operator
  does not depend on the network that follows.

## `PatchAttentionPhysicNO` (`pointcloud_based/attention_physic_no.py`)
- The pattern of every PhysicNO with attention: the encoder reads the PDE's
  fields at the nodes of macro-cell patches (`MacroPatchData`), the
  propagator is the patch transformer's encoder (patched attention), the
  decoder is `ContinuousPatchAttention`, smooth in `x`. A strong residual is
  then taken by autodiff, as for `PhysicInformedFNO`, on a geometry no FFT
  fits (any macro-mesh).
- Its parts are built here rather than borrowed from
  `PatchTransformerNeuralOperator`: that network's discrete projection would
  sit unused among the active parameters, a null direction of ENG's Gram.
- `boundary(x, u)` is applied last, so a strong Dirichlet condition is exact:
  measured 1e-17 on the circle with `(1 - |x|^2) u`.
- Measured on the disk (`laplacian_2d_disk_patch_attention.py`, the family of
  `laplacian_2d_disk_geofno.py`, 45 O-grid cells x 4x4 nodes, 43 681
  parameters, CPU): data alone 4.7 % test error after 1500 steps (94 s); then
  300 steps with the residual: 6.0 % at weight 1e-2 (the residual term ended
  ten times the data term), 4.8 % at 1e-3. With 720 sensors per PDE the
  residual adds little; its use is the regime with few or no data.
