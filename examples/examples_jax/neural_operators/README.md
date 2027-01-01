# Operators in 1D: DeepONet, DG and FD encoders

One-dimensional operator learning with `PhysicNO`: a DeepONet for the antiderivative, trained from data, physics or both, and two operators whose encoder is a classical solver (DG, finite differences) with a few trainable parameters.

| file | operator | trained on | optimizer |
|---|---|---|---|
| `anti_derivative_data_informed.py` | DeepONet, $f\mapsto\int_0^xf$ | data $F(x_k)$ | Adam, SS-BFGS |
| `anti_derivative_physics_informed.py` | DeepONet, $f\mapsto\int_0^xf$ | residual $u'-f$, $u(0)=0$ | Adam, SS-BFGS |
| `anti_derivative_physics_and_data_informed.py` | DeepONet, $f\mapsto\int_0^xf$ | residual and data | Adam, SS-BFGS |
| `anti_derivative_physics_and_data_informed_heterogeneous_data.py` | DeepONet, $f\mapsto\int_0^xf$ | residual and scattered data | Adam, SS-BFGS |
| `laplacian_1d_dg_patchwise_bases.py` | DG solve with a learned basis | PDE residual | SS-BFGS |
| `reaction_diffusion_fd.py` | FD solve and Gaussian decoder | PDE residual | Adam, SS-BFGS |

## Common setting

**PhysicNO** (`AbstractPhysicNO`, `PhysicNOApproximationSpace`). An operator maps a physical model (its PDE data) to a function, in three steps:

$$
\text{model}\ \xrightarrow{\ \text{encoder}\ }\ \alpha\ \xrightarrow{\ \text{propagator}\ }\ \beta\ \xrightarrow{\ \text{decoder}(\beta,\,x)\ }\ u(x).
$$

**Training** (`ContinuousBatchedProjector`). The projector holds a batch of physical models; at each epoch it draws a sub-batch of them and collocation points, and minimises the weighted residuals of every model (PDE, boundary, data) evaluated on the operator's output. The default optimizer is Adam.

---

## 1. Antiderivative with a DeepONet

`anti_derivative_data_informed.py`, `anti_derivative_physics_informed.py`, `anti_derivative_physics_and_data_informed.py`, `anti_derivative_physics_and_data_informed_heterogeneous_data.py`

**Problem.** Learn $f\mapsto u$ with $u'=f$ on $(0,1)$, $u(0)=0$, for $f$ a Gaussian random field (exponential covariance, correlation length 0.2, 50 Karhunen-Loève modes); after example 4.1.1 of Lu et al., *DeepONet* (arXiv:1910.03193).

**Method.**

* DeepONet: the encoder reads $f$ on a grid of 100 points, an MLP $[40,40,40]$ maps it to 5 coefficients, and an MLP $[40,40]$ in $x$ decodes them.
* 100 training and 100 test fields; sub-batches of 50; Adam then, from scratch, SS-BFGS, 2000 epochs each.
* The four files differ by what the loss sees:

| file | $f$ given as | loss |
|---|---|---|
| data informed | values on the grid | $u(x_k)=F(x_k)$ on the grid |
| physics informed | a callable | $u'-f$ at 1000 points, $u(0)=0$ (weight 10) |
| physics and data | values on the grid | $u'-f$ and $u=F$ on the grid, $u(0)=0$ |
| heterogeneous | a callable, plus 1000 random values of $F$ | $u'-f$, $u(0)=0$, $u=F$ |

* `TRAIN_MODE_*="load"` reloads a previous training if one was saved next to the script, and trains (then saves) otherwise.

**Results.** None recorded; the mean relative $L^2$ errors on the training and test fields are printed after each optimizer, and one field of each set is plotted.

---

## 2. DG solve with a learned patchwise basis

`laplacian_1d_dg_patchwise_bases.py`

**Problem.** $-u''=f$ on $(0,1)$, $u=0$ at both ends, for two sources: $f=4\pi^2\sin(2\pi x)$ and $f=(2.1\pi)^2\sin(2.1\pi x)$.

**Method.** The encoder is a full DG solve (SIPG, 10 cells, degree 4); its basis is the Taylor basis of each cell multiplied by $2+0.1\,N_\theta$, $N_\theta$ an MLP $[12,12]$ (`PatchwiseParametricBasis`). The propagator is the identity and the decoder evaluates the DG expansion. $\theta$ is trained so that the DG solutions satisfy the strong residual, with SS-BFGS, 1000 epochs, 6000 points.

**Results.** None recorded; the solution for each source is plotted against the exact one.

---

## 3. Finite-difference encoder and Gaussian decoder

`reaction_diffusion_fd.py`

**Problem.** A family of 100 problems on $(0,1)$, $u=0$ at both ends:

$$
-D(x)\,u''+a(x)\,u=f(x),\qquad D_i=e^{-ix}+0.1,\quad a_i=1+0.5\cos(ix),\quad f_i=\sin((i+1)\pi x).
$$

**Method.** The encoder solves the problem by centred finite differences on 64 interior nodes, with the reaction term scaled by a parameter $\tau$; the decoder is $u(x)=\sum_i\alpha_i\exp(-|x-x_i|^2/2\sigma^2)$. Only $\tau$ and $\sigma$ are trainable (`trainable(True)`), the grid is frozen. Adam (1000 epochs), then SS-BFGS from scratch (100 epochs), on sub-batches of 50 problems.

**Results.** None recorded; the best loss is printed and two solutions are plotted.

---

## See also

* `physic_no/`: physics-informed operators in 2D (U-Net, FNO, Geo-FNO).
* `discrete_no/`, `graph_based/`: operators trained on input/output pairs.
