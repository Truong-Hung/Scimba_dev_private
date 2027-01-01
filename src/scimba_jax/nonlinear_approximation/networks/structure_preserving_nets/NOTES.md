# nonlinear_approximation/networks/structure_preserving_nets: design notes

Docstrings say what a layer does; this file says why it is written that way.

## The spatial period is frozen (`PeriodicGSymplecticNet.period`, `PeriodicGSymplecticLayer.period`, `PeriodicGradPotentialSymplecticLayer.L`)
- The spatial period is geometry. It is declared frozen because it lives
  inside a model that the space declares trainable: it inherited that role and
  ended up in the ENG Gram matrix.
- It is also the same object in the network and in each of its layers (12
  references for 6 layers). `auto_partition` deduplicated active leaves by
  identity, and that deduplication does not survive a pytree round trip: a
  different `n_theta` inside and outside `jit` ("add got incompatible shapes
  (1145, 1145), (1170, 1170)"). Frozen, the leaf is not deduplicated at all
  and the count is stable. The layers carry the same object as the network,
  hence a shared (frozen) leaf. See the CLAUDE.md section on `trainable`.

## `InvertibleNetBasedICNN` (`invertiblenet_based_icnn.py`)
- `u` is a strictly convex ICNN, so ∇²u is SPD everywhere and Newton converges
  quadratically, in ~5-8 iterations from `v(y)` (or `y` if `v` is None). With
  a trained `v`, 5 suffice.
- `abs_det_jacobian` is its own (2026-10-31): the inherited
  `InvertibleNet.abs_det_jacobian` multiplies over `self.layers`, empty here,
  and returned 1 (a density space calling it would have ignored the map).

## `AffineFlowLayer.log_abs_det_jacobian` (2026-10-31)
- The forward conditions part `i` on the parts `0..i-1` already
  transformed; the log-determinant conditioned on the untransformed ones,
  which coincide only for `K = 2`. It now transforms them as it goes (one
  extra `s` network evaluation per part). Checked against `slogdet` of
  `jacfwd` of a `CouplingLayer` for `K = 2, 3, 4` (off by 0.07 to 0.1
  before).

## `VolumePreserving` (2026-10-03)
- Thirteen classes (the symplectic layers and nets, `ConstantFlowLayer`)
  each wrote `log_abs_det_jacobian = 0` and `abs_det_jacobian = 1`; they now
  inherit the `VolumePreserving` mixin, whose methods take `*args` since the
  separated layers are called as `(p, q, mu)` and the others as `(y, mu)` or
  `(inputs)`. `nonlinear_ode_layers.py` was empty and is gone.

## `GatedCouplingFlow` (`gated_coupling.py`, 2026-11-18)
- RealNVP couplings in the MASK form so that all layers share one structure:
  their parameters are STACKED and applied by one `lax.scan` (the jaxpr of 2 and
  of 8 layers has the same size, tested). The masks, `scale_free`, `t_on`,
  `t_off` and `active` are frozen children: a new activity or new times are new
  inputs of the same program (tested: 0 compilations). They are built from
  numpy scalars: a weak-typed `jnp.asarray(float)` leaf made a new gate value
  (strong-typed) a new program.
- The gate multiplies the scale and the shift; the CONDITIONER also reads the
  time clamped at `t_off` (the first version clamped the gate only: the map kept
  moving after `t_off` through the conditioner's time input, 5e-2 measured).
- Log-scale `2 tanh(s / 2)`, zero on periodic axes (a scaled angle is not
  periodic) and for `"additive"`; periodic axes enter the conditioner through
  the MLP's periodic embedding. Then `S(x + P e_i) = S(x) + P e_i` for both
  couplings (tested), the shift being periodic in the kept part.
- Last layer of each conditioner at zero: a new flow is exactly the identity.
- In 1D nothing is kept: a layer is an affine map in `x` whose coefficients
  depend on `(t, mu)` only (exact for the Ornstein-Uhlenbeck flow, too poor for
  a general 1D flow).
- Compression (2026-11-18): `layer(i)` / `with_layer` (used only by the deleted
  `ProgressiveFlow`), the constructor's `activation_times` / `active` and the
  public `coupling_masks` are gone; the gates are set by `with_gates` only. The
  layers are stacked by `stack_pytrees` (host stacking: fewer eager programs).
  Values bit-identical before/after.

## `LASymplecticLayer` (2026-11-24)
- It could not run: it gave `size // 2` to sublayers that halve their size
  themselves. With that fixed, the forward read a pair that each sublayer had
  swapped and `backward` did not invert it (1.4 off). The state is now kept as
  `(q, p)` like `GSymplecticLayer`, sheared in the order `p, q, q, p`.
- A unit determinant did not see the order error: the test checks `D^T J D = J`.
