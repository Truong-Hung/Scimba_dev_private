# Physics-informed operators in 2D

`PhysicNO` operators on the 2D Laplacian whose propagator is a grid network (U-Net or FNO) and whose decoder makes the output a function of $\mathbf x$. Since the output is differentiable in $\mathbf x$, the loss can include the PDE itself, not only data.

| file | propagator | decoder | loss | domain |
|---|---|---|---|---|
| `laplacian_2d_deep_ritz_unet.py` | U-Net | Q1 expansion | data + Deep Ritz energy | $(0,1)^2$ |
| `laplacian_2d_strong_residual_fno.py` | FNO | sine series | data + strong residual | $(0,1)^2$ |
| `laplacian_2d_disk_geofno.py` | FNO on a latent square | sine series through a map | data | unit disk |

## Common setting

**Problem.** $-\Delta u=f$, $u=0$ on the boundary. On the square, the family is manufactured: $u=\sum_{k,l\le3}a_{kl}\sin(k\pi x)\sin(l\pi y)$ with random $a_{kl}$, and $f$ is computed from it.

**Operator.** The encoder evaluates $f$ on a $32\times32$ grid, the propagator maps that grid to a grid of coefficients, and the decoder expands them in a basis of functions of $\mathbf x$. The data term compares the operator's output with the solution at fixed sensor points. Training is `ContinuousBatchedProjector` on sub-batches of PDEs (Adam unless stated otherwise).

---

## 1. U-Net with a Deep Ritz energy

`laplacian_2d_deep_ritz_unet.py`

**Method.**

* Decoder: the Q1 expansion on the grid. Q1 is only $C^0$: its second derivatives vanish in every cell, so a strong residual $-\Delta u-f$ would see nothing. The physical term is the Deep Ritz energy, which needs first derivatives only:

$$
E(u)=\int_\Omega\Big(\tfrac12|\nabla u|^2-f\,u\Big).
$$

* The energy is integrated with its sign (`ScimbaMean`), not squared: its minimum is negative, and a mean squared value would push it towards 0.
* Loss weights: data 1 (200 sensors), energy $10^{-2}$ (600 points), boundary 1 (100 points). 64 training and 16 test PDEs; Adam (1000 epochs), then SS-Broyden (200 epochs).

**Results.** None recorded; the test errors after each phase and their ratio are printed.

---

## 2. FNO with a strong residual

`laplacian_2d_strong_residual_fno.py`

**Method.**

* Decoder: a truncated sine series, smooth, so the strong residual $-\Delta u-f$ can be differentiated at any point (4000 collocation points, weight $10^{-2}$; data weight 1).
* Every sine mode vanishes on the boundary, so $u=0$ holds exactly, provided the final projection has no bias; no boundary residual is needed. `BASIS` switches to cosine or Fourier modes.
* 256 training and 64 test PDEs; data only (1200 epochs), then data and residual (600 more epochs).

**Results.** None recorded; train and test errors, the unweighted loss terms and the test error with and without the residual are printed.

⚠ The manufactured solutions are sums of sine modes, so they lie exactly in the decoder's basis: this flatters the case.

---

## 3. Geo-FNO on the disk

`laplacian_2d_disk_geofno.py`

**Problem.** Unit disk, $f$ a Gaussian whose centre and width are drawn at random ($\mu$: centre in $(-0.45,0.45)^2$, width in $(0.15,0.35)$). The reference is a Q2 finite-element solve on a mesh mapped onto the disk, all PDEs in one compiled program.

**Method.** The FNO works on a latent square, and a map sends the disk onto it (Geo-FNO, Li et al. 2022). Three runs with the same data, seed and budget, differing only by the map:

* analytic: the elliptical grid map, in closed form;
* learned: an `InvertibleNet`, trained with the operator;
* pre-trained: the same network fitted to the analytic map first, then frozen.

The sine decoder vanishes on the edge of the latent square, and the analytic map sends the circle exactly onto that edge, so $u=0$ on the circle exactly; a learned map has no such guarantee. 256 training and 64 test PDEs, 1200 epochs, data loss only.

**Results.** None recorded; a table gives, for each map, the number of trained parameters, the train and test errors to the FEM reference, $|u|$ on the circle and the training time.

---

## 4. Second-order training of a physics FNO

* `../../fine_tuning/fno_pretrain_then_physics.py` (moved to the fine-tuning examples): a pre-trained FNO fine-tuned on one new input with the physics loss only, adapters only (`fine_tune`), SS-BFGS against ENG.
* `fno_physics_eng_pretraining.py`: an FNO (32x32 grid, about 4000 weights) trained from scratch on the physics loss of 128 inputs whose solutions are not finite sine sums; Adam against ENG with a few inputs per step, on all the step's points or on `points_per_model` of them per input. Same wall-clock budget per row, no plots.

The rows of ENG are pairs (input, point) weighted as the loss weighs them: see `optimizers/doc_math/05_physics_neural_operators.html`.

## See also

* `../discrete_no/`: the same U-Net and FNO trained on input/output pairs only.
* `../`: physics-informed operators in 1D (DeepONet).
