# Discrete neural operators

Operators that map the values of input fields on a support (grid or point cloud) to the values of output fields on the same support, trained on input/output pairs. They have no decoder: they answer at the support's points only, which is what allows a real FFT (FNO) or grid convolutions (U-Net).

| file | operator | problem | data |
|---|---|---|---|
| `pointwise_operator_1d.py` | pointwise linear / pointwise MLP | $v=W^Tu$, exact then perturbed | synthetic |
| `unet_source_to_solution.py` | U-Net, `UNetModulated` | $f\mapsto u$: Laplacian 2D; advection-diffusion 1D in $\varepsilon$ | manufactured |
| `fno_source_to_solution.py` | FNO, `FNOModulated` | the same two cases | manufactured |
| `unet_time_stepper_from_fem.py` | U-Net | $(u^n,f)\mapsto u^{n+1}$, heat 2D | CG-FEM, SDIRK2 |
| `fno_rk4_time_stepper.py` | FNO as the field of `Rk4Flow` | $u^n\mapsto u^{n+1}$, periodic advection-diffusion 2D | P0 DG, SSP-RK3 |
| `phifem_fno_variable_geometry.py` | FNO on $(f,\phi)$, $u=\phi w$ | Poisson on a varying domain | $\phi$-FEM |
| `gino_lopsided_laplacian.py` | GINO | $f\mapsto u$, Poisson on the lopsided domain | CG-FEM |

## Common setting

**Training** (`NOProjector`). Given input arrays and target arrays (one per sample, channels last) and possibly a parameter $\mu$, minimise the mean squared error between the operator's output and the targets, with Adam on mini-batches. The scripts print the relative $L^2$ errors on the training AND test sets: their gap separates a network short of capacity from one that memorises its training set.

---

## 1. Pointwise operators: validating the API

`pointwise_operator_1d.py`

**Problem.** $p=3$ input functions and $q=2$ output functions on 64 points, 256 samples drawn from 8 Fourier modes.

**Method.**

1. Exact case: $v(x)=W^Tu(x)$ with one matrix $W$ for all points. `PointwiseLinearOperator` can represent it exactly: $W$ must be recovered and the loss must fall to machine precision.
2. Nearly local case: $v=W^Tu+\varepsilon\,G_\sigma*(W^Tu)$, a Gaussian smoothing with $\varepsilon=0.05$. $W$ must be recovered up to $O(\varepsilon)$.
3. Control: case 2 with `PointwiseMLPOperator`, richer but still local. If it does no better, what remains is non-local, out of reach of any pointwise operator.

4000 epochs each.

**Results.** None recorded; the recovered $W$ and the relative errors are printed.

---

## 2. Source to solution, U-Net and FNO

`unet_source_to_solution.py`, `fno_source_to_solution.py`

**Problem.** Two manufactured families: $u$ is drawn, $f$ is computed from it, and the operator learns $f\mapsto u$, with no discretisation error in the data.

* Laplacian on $(0,1)^2$, $64\times64$ grid: $u=\sum_{k,l\le4}a_{kl}\sin(k\pi x)\sin(l\pi y)$.
* $-\varepsilon u''+u'=f$ on $(0,1)$, 64 points, $u=\sum_{k\le4}a_k\sin(k\pi x)$, $\varepsilon\in[10^{-2},1]$: the operator to invert changes with $\varepsilon$.

**Method.** 256 training and 64 test samples, Adam.

* Laplacian: a plain `UNet` or `FNO`. For the FNO this is the most favourable case: the inverse is diagonal in the Fourier basis.
* Advection-diffusion: `UNetModulated` or `FNOModulated` receive $\mu=\log_{10}\varepsilon$ and modulate their weights by it. The same data is learned by a plain network that does not see $\varepsilon$, widened to a comparable parameter count, as a control.
* FNO only: the trained 1D operator is also evaluated on a grid twice as fine (128 points) without retraining, since its weights are indexed by mode, not by grid point.

**Results.** None recorded; train and test errors are printed for each network.

---

## 3. A learned time stepper from FEM data

`unet_time_stepper_from_fem.py`

**Problem.** On $(0,1)^2$, $D=0.05$, $u=0$ on the boundary, $u(0)=0$, $f$ a mixture of 3 Gaussians with random centres, amplitudes and widths, fixed in time:

$$
\partial_tu-\nabla\cdot(D\nabla u)=f .
$$

**Method.**

* Data: Q1 CG-FEM on a $32\times32$ node grid, Pareschi-Russo SDIRK2; the whole batch of trajectories in one `jax.vmap` over the sources. Q1 nodal DOFs are the grid, so no interpolation is needed.
* The U-Net learns the increment: $u^{n+1}=u^n+s\,N_\theta(u^n,f)$. One step barely moves the solution, and a network asked for $u^{n+1}$ directly did worse than copying $u^n$.
* 400 epochs; the identity predictor $u^{n+1}=u^n$ is reported as a control, and the network is also rolled out from $u^0=0$ over the whole horizon.

**Results** (recorded in the file).

| | train | test |
|---|---|---|
| one step, U-Net | 2.48e-03 | 2.79e-03 |
| one step, identity | 9.96e-02 | 9.94e-02 |
| one step, on the increment | 2.49e-02 | 2.81e-02 |
| rollout, after 1 / 4 / 8 / 16 steps | | 4.09e-02, 2.28e-02, 2.02e-02, 1.98e-02 |

The rollout error falls then flattens instead of compounding.

---

## 4. Variable geometry with $\phi$-FEM

`phifem_fno_variable_geometry.py`

**Problem.** $-\Delta u=f$ on a domain that changes with each sample, $u=0$ on its boundary. The domain is $\{\phi<0\}$, $\phi$ a pinched ellipse with random centre, half-axes and pinch; $f=a+b\sin(\pi x)\sin(\pi y)$. After Duprez et al., *$\phi$-FEM-FNO* (arXiv:2502.10033).

**Method.** The FNO receives $(f,\phi)$ on the $33\times33$ node grid and predicts $w$; the solution is $u=\phi\,w$, which vanishes on the boundary whatever the network learned. The data comes from a $\phi$-FEM solver (Q1 on a $32\times32$ background mesh) that solves all geometries in one compiled program. 384 training and 96 test geometries, 800 epochs.

**Results.** None recorded; train and test errors on $w$ are printed.

⚠ The $\phi$-FEM solver has no ghost penalty yet, so the reference itself carries about 2% error: the operator is measured against that reference, not the exact solution.

---

## 5. GINO on the lopsided domain

`gino_lopsided_laplacian.py`

**Problem.** $-\Delta u=f$ in the lopsided domain of `../../mesh/irregular_domains.py` (non-convex, with a notch), $u=0$ on the wall, $f$ a mixture of 3 Gaussians; $u$ from a batched Q1 finite-element solve.

**Method.** GINO: a graph kernel integral from the point cloud to a $32\times32$ latent grid, an FNO on that grid (with the signed distance as a channel), and a kernel integral back to the cloud. The encoder is a quadrature over the domain, so the cloud carries points and weights.

* Case 1, fixed cloud (`GINO`): the mesh's cell midpoints, weighted by the cell areas.
* Case 2, a cloud per sample (`VaryingCloudGINO`): 400 uniform points weighted $|\Omega|/n$, drawn afresh for each sample. The trained operator is then evaluated on clouds of other sizes.

1000 epochs each.

**Results.** None recorded; test errors are printed for both cases. `graph_based/gnn_unet_lopsided_laplacian.py` quotes 2.3e-02 for case 1, measured on an earlier domain of similar size and shape.

---

## 6. A learned vector field in an RK4 flow, from DG data

`fno_rk4_time_stepper.py`

**Problem.** On the unit torus, $b=(1,1/2)$, $D=5\cdot10^{-3}$, random smooth periodic initial conditions:

$$
\partial_tu+b\cdot\nabla u-D\Delta u=0 .
$$

**Method.**

* Data: P0 DG (upwind plus SIPG fluxes, `PeriodicEllipticDGscheme`) on a $32\times32$ mesh, SSP-RK3 at $\Delta t=0.005$, every 4th state kept; the batch is one `vmap` of the solver. P0 DOFs are the cell grid.
* Model: `Rk4Flow(vector_field=GridStateField(fno, (32, 32)))`, a discrete flow whose stages are RK4 and whose right-hand side is an FNO; `GridStateField` reshapes the flat state to the grid and holds the FNO as a pytree field (its weights are trained).
* Training: one step through `DiscreteBatchedProjector`, the model being a pytree whose call is the rollout engine (`utils.rollout.rollout_steps`, 1 step); the trained flow is iterated by the same engine (`keep="all"`) over the horizon.

**Results.** Train / test one-step error $1.9\cdot10^{-3}$ / $4.3\cdot10^{-3}$ (identity: $1.2\cdot10^{-1}$); rollout from the test initial states: $5.8\cdot10^{-3}$ after 1 step, $3.1\cdot10^{-2}$ after 12. Training 56 s on CPU.


---

## See also

* `../physic_no/`: U-Net and FNO with a decoder, trained with the PDE.
* `../graph_based/`: graph operators on the same data.
