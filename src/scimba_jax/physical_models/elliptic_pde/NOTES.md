# physical_models/elliptic_pde: design notes

Docstrings say what the code does; this file says why it is written that way.

## Curvilinear Poisson (`curvilinear_poisson.py`)

- The unknown `u` is a function of the physical coordinates themselves (not of
  some Cartesian pair), so the Laplacian is written in its curvilinear form,
  with the `1/r` and `1/r^2` factors.
- `AxisymmetricPoissonResidual` multiplies the equation by `r`. The domain
  includes the symmetry axis `r = 0`, where the `1/r` term is singular:
  collocation points sampled arbitrarily close to the axis would dominate the
  loss with huge, spurious values. The axis is a removable singularity (any
  axisymmetric solution has `u_r -> 0` there), so the weighted equation is
  equivalent for `r > 0` and regular at `r = 0`.

## General elliptic residual (`general_elliptic.py`)

- `GeneralEllipticResidual`: `A`, `b` and `c` are always fixed (no gradient),
  the only case the class supports; no manual `tree_flatten` /
  `tree_unflatten` is needed. A dynamic `A`/`b`/`c` is a different residual
  class: it would come in through `construct_residual`'s `*vars` (the
  live-pytree mechanism used for `rho`), as a separate model in the
  approximation space.
- The default `A` (no anisotropy) is built with `np.eye` (rather than
  `jnp.eye`) so that it follows the frozen numpy array convention used
  elsewhere (`KernelBasis.centers`,
  `EllipticCollocationScheme.collocation_points`).
- A value `A` is wrapped into a callable in `construct_residual`: a raw
  np/jnp array on the left of `a @ grad` raises inside
  `ndarray.__matmul__` before the `ParamFunction.__rmatmul__` fallback can
  handle it. The wrapper's argument must be named after a model variable
  (`get_args_extended_function` inspects parameter names).

## Laplacians (`laplacians.py`)

- `ParametricDiffusionResidual`: unlike `ParametricLaplacianResidual` (which
  reads its parameter through a PINN `mu` argument carried by the model),
  `alpha` is a plain `jnp.ndarray` attribute of the residual, read directly in
  `construct_residual`, the same pattern as `ShallowWaterWeakForm`'s
  `z_max`/`sigma`. One residual instance per `jax.vmap` batch slot, each with
  its own `alpha` (a dynamic pytree leaf), rather than one model handling
  every `alpha` through an extra input. Meant for batching many independent
  solves of the same PDE at different diffusivities via `jax.vmap` over a
  whole solve (e.g. a `TimeDiscreteCollocationScheme` time stepping), rather
  than for training a PINN over a range of `mu`.
- `LaplacianDirichletDG` uses `model_type='x_dofsl'` so that it works with
  spaces such as `DGEllipticApproximationSpace`. Its former docstring said
  the boundary conditions were enforced strongly (no boundary residual);
  the code adds `DirichletResidual` terms when `bc == "weak"` (the default).

## Monge-Ampère (`monge_ampere.py`)

- The flow network (RealNVP) has been removed from this module: use
  `InvertibleNetBasedICNN`
  (`nonlinear_approximation/networks/structure_preserving_nets/invertiblenet_based_icnn.py`)
  separately to fit `T ≈ ∇u` after the Monge-Ampère training has converged.
- `use_log`: the log form is numerically more stable when `g` is very peaked
  (e.g. a ring density).
- `MongeAmperePicardResidual` (Bahari et al., Eq. 4.3): the RHS is frozen
  (`freeze()`) at each gradient step; at the fixed point the scheme recovers
  `g(∇u) det(∇²u) = f`. The `d!` cancels with the paper's `ρ = f/(d! g)`. The
  natural-gradient projector drives the linearised PDE at each step.
- `InverseFlowResidual`: `grad_u_fn` is a plain callable `x (d,) -> ∇u(x) (d,)`
  that captures `space_u` internally. This avoids passing `space_v` to the
  `∇u` evaluator, which would evaluate the wrong network. When `<<` composes
  with a plain callable `g`, it calls `g(*args)` with `args = (x, mu)`, so
  `grad_u_fn` and `id_x` accept `*args` and extract `args[0] = x`.
- `boundary_post_processing`: near face `i` (`φ_i ≈ 0`) the correction
  removes the normal component of the displacement; at corners, several
  corrections activate simultaneously.

## Stationary Navier-Stokes (`navier_stokes_stationary.py`)

- Three levels of physics: Stokes (creeping flow, linear,
  `-ν Δu + ∇p = f, ∇·u = 0`); Navier-Stokes (full nonlinear stationary,
  `(u·∇)u - ν Δu + ∇p = f, ∇·u = 0`); Navier-Stokes + thermal (Boussinesq,
  `(u·∇)u - ν Δu + ∇p = f + α (T - T_ref) g, ∇·u = 0, (u·∇)T - κ ΔT = Q`).
- Layout examples in 2D:
  - `"vec"`: `[u_x, u_y, p]`,
    `ApproximationSpace({"x":2}, [(nn, "vec", 3)])`; thermal
    `[u_x, u_y, p, T]`, size 4.
  - `"field_scalar"`: `[(nn_u, "field", 2), (nn_p, "scalar", 1)]`; thermal
    adds `(nn_T, "scalar", 1)`. Gives direct access to `divergence_x()` and
    `laplacian_x()` on the velocity field without decomposing into scalar
    components.
  - `"scalar"`: `[(nn_ux, "scalar", 1), (nn_uy, "scalar", 1), (nn_p, "scalar", 1)]`.

## Helmholtz: one sign convention, `Δu + k²u = f` (2026-10-31)
- User decision. The PINN residuals (`helmholtz.py`) were written for
  `-Δu - k²u = f`, the weak form (`HelmholtzWeakForm`, DG fluxes, CSL
  preconditioner) for `Δu + κu = f`: one physical source was `f` for one
  method and `-f` for the other. The residuals now follow the weak form, the
  plus sign. A user of `HelmholtzND` / `HelmholtzInteriorResidual` with a
  source `f` written for the old convention must pass `-f` (the save/load
  tutorial was updated: `-100 *` became `100 *`). Boundary residuals
  unchanged. Test: `tests/test_jax/physical_models/test_helmholtz_one_convention.py`.
- The `-Δu + k²u` examples (`helmholtz_2d_square*.py`, kernel collocation)
  are a positive reaction-diffusion problem, not this one: unchanged.

## Linear elasticity in strong form (`linear_elasticity.py`, 2026-11-21)
- For collocation and PINNs; the FEM has `LinearElasticityWeakForm`. Constant
  Lame coefficients, so `-div sigma = -mu lap u - (lambda + mu) grad div u`,
  written with the operators Stokes uses (`laplacian`, `partial_derivative`).
- The traction is built component by component,
  `mu (d_j u_i + d_i u_j) n_j + lambda div(u) n_i`, the normal read like
  `NeumannResidual` reads it. One field variable with `dim` components.
- `LinearElasticityND` takes `displacement={group: g}` and
  `traction={group: t or None}` and refuses a group with no condition or two:
  a forgotten side would be silently unconstrained in collocation.
- Checked exactly: the Timoshenko-Goodier cantilever is a cubic, a kernel
  basis plus cubic monomials collocates it to round-off; a wrong lambda by
  20 % fails the test.
