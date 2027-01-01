# Kernel collocation, time-dependent problems

Time stepping with a collocation basis in space: each Runge-Kutta stage is a collocation solve for the linear coefficients. The basis is a Gaussian kernel, an untrained network (`DeepBasis`) or a basis trained beforehand.

| file | problem | basis | time scheme | checks |
|---|---|---|---|---|
| `heat_1d_segment.py` | heat, $(0,1)$ | Gaussian, 20 points | Pareschi-Russo | exact solution |
| `heat_1d_segment_parametric_rbf.py` | heat, diffusivity $\alpha$ | Gaussian, 20 points | implicit Euler | 2000 values of $\alpha$ in one `vmap` |
| `1d_heat_equation_parametric_deep_basis.py` | heat, diffusivity $\alpha$ | untrained `DeepBasis`, one per run | implicit Euler | 2000 values of $\alpha$ in one `vmap` |
| `nonlinear_reaction_diffusion_1d_segment.py` | $\partial_tu-u''+u^2=f$ | Gaussian, 20 points | Crank-Nicolson | exact solution |
| `advection_reaction_diffusion_2d_square_isotropic_diffusion.py` | ADR, $(-1,1)^2$ | Gaussian, $16\times16$ | Pareschi-Russo | exact solution |
| `wave_2d_square.py` | wave as a first-order system | Gaussian, $20\times20$ | Crank-Nicolson | finite differences |
| `2d_heat_equation_deep_basis.py` | heat, $(0,1)^2$ | `DeepBasis`, fixed against trained | implicit Euler | exact solution |
| `2d_heat_equation_learn_variance_centers.py` | heat, $(0,1)^2$ | Gaussian, fixed against learned | implicit Euler | exact solution |

## Common setting

**Semi-discrete problem.** The PDE is written $\partial_tU+A(U,t)=0$, $A$ the spatial residual, source included. With a basis $\varphi_j$ (here $\varphi_j(\mathbf x)=k(\mathbf x,\mathbf y_j)$ for a Gaussian kernel), $U(t,\mathbf x)=\sum_j\alpha_j(t)\,\varphi_j(\mathbf x)$, and $\alpha(0)$ comes from collocating $u_0$ (`initialize`).

**Stages** (`TimeDiscreteCollocationScheme`). For a Butcher tableau $(a_{ij})$, stage $i$ solves at the collocation points

$$
U_i-U_n+a_{ii}\,\Delta t\,A(U_i,t_i)+\Delta t\sum_{j<i}a_{ij}\,A(U_j,t_j)=0,
$$

with Dirichlet imposed weakly at boundary collocation points. Each stage is an `EllipticCollocationScheme` Newton solve, linear in $\alpha$ whatever the basis, so one iteration suffices for a linear $A$.

**Kernel width.** $\sigma=\texttt{SIGMA\_FACTOR}\times$ the point spacing. Collocating a Laplacian with narrow kernels gives badly conditioned systems: a factor around 2 to 3 is needed for diffusion.

**Learned bases.** The basis parameters are trained by `Projector` (SS-Broyden) on `RKStageConsistencyResidual`, with two components: the residual of the last implicit stage, $u_i+a_{ii}\Delta t\,A(u_i)-u_n$, and the initial condition $u_0-u_0(\mathbf x)$ (weights 1 and 50). `TimeDiscreteCollocationApproximationSpace` runs the time stepping inside the loss.

---

## 1. Heat 1D

`heat_1d_segment.py`

**Problem.** $\partial_tu-u''=0$ on $(0,1)$, $u=0$ at both ends, $u_0=\sin(\pi x)$, $T=0.1$; $u=e^{-\pi^2t}\sin(\pi x)$.

**Method.** 20 equispaced centers, which are also the collocation points; $\texttt{SIGMA\_FACTOR}=3$; Pareschi-Russo, 8 steps.

**Results.** None recorded; the relative $L^2$ and maximum errors at $T$ are printed.

---

## 2. Parametric heat 1D, batched

`heat_1d_segment_parametric_rbf.py`, `1d_heat_equation_parametric_deep_basis.py`

**Problem.** $\partial_tu-\alpha u''=0$ on $(0,1)$, $u=0$ at both ends, $u_0=\sin(\pi x)$, $T=0.1$, 2000 draws of $\alpha$; $u=e^{-\alpha\pi^2t}\sin(\pi x)$.

**Method.**

* $\alpha$ is a `jnp` field of the residual, so `jax.vmap` solves the 2000 problems in one compiled program; implicit Euler, 100 steps.
* Gaussian basis: 20 points, $\texttt{SIGMA\_FACTOR}=3$.
* `DeepBasis`: a randomly initialised MLP with 20 outputs ($[20,20]$ hidden), never trained; only the coefficients are solved for, as in extreme learning machines. Each run draws its own network, so the statistics cover the random basis as well as $\alpha$.

**Results.** None recorded; the time of one draw against the whole batch and the error statistics over the draws are printed, the mean solution and error (with their spread) plotted.

---

## 3. Nonlinear reaction-diffusion

`nonlinear_reaction_diffusion_1d_segment.py`

**Problem.** On $(0,1)$, $u=0$ at both ends, $T=0.1$, $f$ manufactured from $u=e^{-t}\sin(\pi x)$:

$$
\partial_tu-u''+u^2=f,\qquad f=(\pi^2-1)\,u+u^2 .
$$

**Method.** Residual written in the file, $u^2$ as `rho * rho`; 20 points, $\texttt{SIGMA\_FACTOR}=2$; Crank-Nicolson, 100 steps, a Newton solve per stage.

**Results.** None recorded; the relative $L^2$ and maximum errors are printed.

---

## 4. Advection-reaction-diffusion 2D

`advection_reaction_diffusion_2d_square_isotropic_diffusion.py`

**Problem.** $(-1,1)^2$, $d=I$, $\mathbf b=(1,0)$, $c=1$, $u=0$ on the boundary, $T=0.1$; $f$ manufactured from $u=e^{-t}\sin(\pi x)\sin(\pi y)$:

$$
\partial_tu-\nabla\cdot(d\nabla u)+\mathbf b\cdot\nabla u+cu=f .
$$

**Method.** `GeneralEllipticResidual`, rebuilt at each stage time because $f$ depends on $t$; $16\times16$ grid of centers and collocation points, $\texttt{SIGMA\_FACTOR}=3$; Pareschi-Russo, 8 steps.

**Results.** None recorded; the relative $L^2$ and maximum errors at $T$ are printed.

---

## 5. Wave equation as a first-order system

`wave_2d_square.py`

**Problem.** With $v=\partial_tu$ and $\mathbf w=-c^2\nabla u$, $c=1$, on $(0,1)^2$:

$$
\partial_tv+\nabla\cdot\mathbf w=0,\qquad \partial_t\mathbf w+c^2\nabla v=0,
$$

$u_0=e^{-75|\mathbf x-\mathbf x_c|^2}$, so $v_0=0$ and $\mathbf w_0=-c^2\nabla u_0$; $v=0$ on the boundary, $\mathbf w$ free there; $T=0.2$.

**Method.**

* One 3-component Gaussian basis on a $20\times20$ grid; the residual returns $(\nabla\cdot\mathbf w,\ c^2\nabla v)$.
* Dirichlet on $v$ only: boundary weights $(1,0,0)$.
* $\texttt{SIGMA\_FACTOR}=1.2$, much narrower than for diffusion, because the pulse is narrow (standard deviation $0.08$); wide kernels give an overshoot at the edges. Crank-Nicolson, $\Delta t=10^{-2}$, 20 steps.
* Reference: leapfrog finite differences on $u$ with $u=0$ on the boundary, $(v,\mathbf w)$ read off by differences.

**Results.** None recorded; the relative $L^2$ gap of each field to the reference is printed and the fields are plotted. $\texttt{SIGMA\_FACTOR}=1.2$ halves these gaps compared with 3.

---

## 6. Fixed against trained bases, heat 2D

`2d_heat_equation_deep_basis.py`, `2d_heat_equation_learn_variance_centers.py`

**Problem.** $\partial_tu-\alpha\Delta u=0$ on $(0,1)^2$, $\alpha=1.2$, $u=0$ on the boundary, $u_0=\sin(2\pi x)\sin(2\pi y)$, $T=0.01$.

**Method.** Implicit Euler, 50 steps; 200 interior and 150 boundary collocation points for the time stepping; training on 1500 points, 250 SS-Broyden epochs.

* `deep_basis`: a `DeepBasis` with 20 functions ($[20,20]$ hidden), untrained against trained.
* `learn_variance_centers`: 25 Gaussian centers ($5\times5$), fixed ($\sigma=0.3$) against a `DeepFeatureGaussianKernel` with trainable centers.

**Results.** None recorded; the $L^2$ errors and times of both bases are printed, solutions and errors plotted.

---

## See also

* `../`: the stationary problems and the learned kernels.
* `comparative_studies_jax/kernel/`: time and space convergence of the heat 1D and ADR 2D cases.
* `benchmarks/benchmarks_jax/kernel`: the `heat_1d` and `advection_reaction_diffusion_2d` datasets.
* `dg/time_dependent/`, `fem/solve/time_dependent/`: the parametric heat equation by DG and FEM.
