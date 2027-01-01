# Learned DG

Seven examples where something inside a DG scheme is trained through a differentiable solve.

| file | what is learned | loss | optimiser |
|---|---|---|---|
| `dgelliptic_learned_basis.py` | basis factor $N_\theta$ shared by every cell | strong residual | ENG |
| `dgelliptic_learnable_flux_1d.py` | SIPG penalty $\sigma(\theta)$ | strong residual | ENG |
| `dgelliptic_learnable_post_processing_1d.py` | operator $\mathrm{Op}(u)=u+N_\theta(u)$ | strong residual | ENG |
| `dgelliptic_mapping_1d.py` | mesh mapping, 1 parameter | strong residual | ENG |
| `dgelliptic_mapping_2d.py` | mesh mapping in $x$, 1 parameter | strong residual | ENG |
| `dgelliptic_inverse_reaction_coeff.py` | reaction coefficient $c_\theta(x)$ | data | ENG |
| `dg_fem_pinn_decomposition_disk_2d.py` | enrichment of the 4 outer patches | strong residual | Adam, then ENG |

## Common setting

**The solve as a map** (`DGEllipticApproximationSpace`). The DG residual $F$ depends on the
parameters $\theta$ (basis, flux, mapping, operator or coefficient); the space returns its root

$$\theta\;\longmapsto\;u_h(\theta),\qquad F\big(\theta,u_h(\theta)\big)=0 .$$

**The loss** (`Projector`): mean squares of the labelled residuals $R_\ell$ (interior, boundary
or data) at sampled points. The DOFs are never optimised: they are what the solve returns.

$$J(\theta)=\sum_{\ell}\frac{1}{N_\ell}\sum_{i=1}^{N_\ell}\big|R_\ell\big(u_h(\theta)\big)(x_i)\big|^2 .$$

**Implicit differentiation** (`solve_with_implicit_diff`): the backward pass never goes through
the Newton loop, only through one adjoint solve at the root,

$$\frac{du_h}{d\theta}=-\Big(\frac{\partial F}{\partial u}\Big)^{-1}\frac{\partial F}{\partial\theta}.$$

**ENG** (the `Projector` default): natural gradient with the Gram matrix of the per-point
Jacobians $J_i=\partial_\theta R(x_i)$, damping $\lambda$ (default $10^{-6}$), step $\eta$ from a line search,

$$G=\sum_i\frac{w_i}{N}J_i^{T}J_i,\qquad \theta\leftarrow\theta-\eta\,(G+\lambda I)^{-1}\nabla J(\theta).$$

Only fields declared `trainable` move: $n_\theta$ must equal the declared parameters, never the mesh or the DOFs.

---

## 1. Learned basis

**Problem.**

$$
\left\{\begin{aligned}
-u''&=4\pi^2\sin(2\pi x) &&\text{in }(0,1),\\
u(0)&=u(1)=0,
\end{aligned}\right.
\qquad u=\sin(2\pi x).
$$

**Method.** SIPG, 10 cells, degree 4 ($\sigma=25$, 50 DOFs). The Taylor basis $T_k$ is multiplied by one
MLP $[12,12]$ shared by every cell (193 parameters), so the DOF count and the sparsity are the classical ones:

$$\varphi_k(x)=T_k(x)\,\big(2+0.1\,N_\theta(x)\big).$$

Strong residual plus Dirichlet residual on 6000 points, 80 ENG epochs. Reference: the same scheme with the plain Taylor basis.

**Results** (measured 2026-09-25, loss 8.9e-04 → 3.8e-10, about 7 s; relative $L^2$ error at 50 DOFs):

| classical | learned, initial | learned, trained |
|---|---|---|
| 7.54e-07 | 7.53e-07 | 9.31e-10 |

A gain of about 800. ⚠ All errors use the solve the training sees (assembled Jacobian, direct solve):
a matrix-free CG stalls on the trained basis, which is worse conditioned, and reports 9.4e-04.

---

## 2. Learned SIPG penalty

**Problem.**

$$
\left\{\begin{aligned}
-u''&=\pi^2\sin(\pi x) &&\text{in }(0,1),\\
u(0)&=u(1)=0,
\end{aligned}\right.
\qquad u=\sin(\pi x).
$$

**Method.** 4 cells, Taylor $\mathbb Q_4$, penalty $\sigma(\theta)/h_F$ with the local face size. The
constant is confined to a window by construction, $\theta$ being the only trainable field (`LearnableSIPGFlux`):

$$
\sigma(\theta)=\sigma_{\text{lo}}+(\sigma_{\text{hi}}-\sigma_{\text{lo}})\,\mathrm{sigmoid}(\theta),
\qquad \sigma_{\text{lo}}=0.15\,p(p+1)=3,\quad \sigma_{\text{hi}}=3\,p(p+1)=60 .
$$

Start $\theta=0$; 100 ENG epochs on 1200 points.

**Results.** No trained value is recorded in the file. Its comments record why the setting is coarse and wide:
the error varies by a factor 400 across this window, by under 2 % across a window inside the safe range,
and 12 cells are exact to 1e-10. ⚠ The window straddles the coercivity threshold on purpose: $\sigma_{\text{lo}}<p(p+1)=20$.

---

## 3. Learned post-processing operator

**Problem.** The unknown is the post-processed field $U=\mathrm{Op}(u_h)$:

$$
\left\{\begin{aligned}
-U''&=-2 &&\text{in }(0,1),\\
U(0)&=1,\quad U(1)=4,
\end{aligned}\right.
\qquad U=(1+x)^2,\qquad \mathrm{Op}(u)=u+N_\theta(u).
$$

**Method.** 4 cells, $\mathbb Q_1$, SIPG $\sigma=2$; $N_\theta$ an MLP $[16,16]$ composed with the expansion,
so the DG solve is nonlinear (Newton, 20 iterations). The discrete residual is zero for every $N_\theta$, so the loss
is the continuous one, $-U''+2$ on 600 points plus $U-(1+x)^2$ on the boundary; 200 ENG epochs.

**Results.** No run is recorded in the file. $N_\theta$ is identified only up to a rescaling of its input and on the
range $u_h$ visits: the check is the error on $U$, not the shape of $N_\theta$. ⚠ Why $u+N_\theta(u)$ and not $N_\theta(u)$:
an untrained network is nearly flat and the undamped Newton diverges (DOFs at 8e16, then NaN).

---

## 4. Learned mesh mapping, 1D

**Problem.** A boundary layer of width $O(\varepsilon)$ at $x=1$, $\varepsilon=0.02$:

$$
\left\{\begin{aligned}
-\varepsilon u''+u'&=1 &&\text{in }(0,1),\\
u(0)&=u(1)=0,
\end{aligned}\right.
\qquad u=x-\frac{e^{x/\varepsilon}-1}{e^{1/\varepsilon}-1}.
$$

**Method.** 12 cells, Taylor $\mathbb Q_3$, SIPG (local $h$) plus upwind flux. The mesh carries one trainable parameter:

$$\varphi_s(\xi)=\frac{e^{s\xi}-1}{e^{s}-1},\qquad \varphi_s(0)=0,\quad \varphi_s(1)=1,\quad \varphi_s'>0\ \ \forall s .$$

The mesh cannot fold, $s<0$ packs cells at $x=1$, and the inverse is 8 Newton steps. Start $s=0.3$;
PINN residual $-\varepsilon u''+u'-1$ plus Dirichlet on 800 points, 300 ENG epochs. Nothing tells the mapping where the layer is.

**Results** (measured 2026-09-25, after fixing a bug that froze the stored geometry of learned mappings): loss 2.19e-3,
smallest cell centred at $x=0.996$. ⚠ The Gauss rule is even on purpose: an odd one puts a point at the cell centre
and the mapping gradient comes back NaN.

---

## 5. Learned mesh mapping, 2D

**Problem.** Advection along $x$ only, $\varepsilon=0.02$:

$$
\left\{\begin{aligned}
-\varepsilon\,\Delta u+\partial_x u&=1 &&\text{in }(0,1)^2,\\
u&=0 &&\text{on }\partial\Omega.
\end{aligned}\right.
$$

The 1D profile of case 4 locates the layer at $x=1$ but is not the exact solution: it does not vanish at $y=0,1$.

**Method.** $10\times5$ cells, $\mathbb Q_3$, same fluxes as case 4; the $x$-stretch alone, $s_0=-0.8$:

$$\varphi_s(\xi,\eta)=\Big(\frac{e^{s\xi}-1}{e^{s}-1},\ \eta\Big).$$

2000 points, 80 ENG epochs, $\lambda=10^{-6}$. The final solution is re-solved with GMRES (non-symmetric system).

**Results** (as recorded in the docstring; the case is being tuned): ENG finds the refinement, Adam does not, in 1D
as in 2D. An $8\times2$ mesh converges to $s_x=-2.4$ while other counts in $y$ do not, an open question. ⚠ With a second
parameter for $y$ the map compressed $y$ ($s_y=-1.065$) and left $x$ alone, hence the single $x$-stretch.

---

## 6. Inverse problem: a reaction coefficient

**Problem.** Recover $c$ from 40 noise-free values of $u$ at $x_i\in[0.02,0.98]$:

$$
\left\{\begin{aligned}
-u''+c(x)\,u&=f &&\text{in }(0,1),\\
u(0)&=u(1)=2,
\end{aligned}\right.
\qquad u=2+\sin(2\pi x),\quad c=10\,x(1-x).
$$

**Method.** DG $\mathbb Q_1$ Lagrange, 40 cells, SIPG $\sigma=2$; $c_\theta$ an MLP $[16,16]$ inside the bilinear form
$(u',v')+(c_\theta u,v)$ (`LaplacianReactionWeakFormLearnableCoeff`). No PDE residual, only the data:

$$J(\theta)=\frac{1}{40}\sum_{i=1}^{40}\big|u_h(\theta)(x_i)-u(x_i)\big|^2 .$$

100 ENG epochs.

**Results** (measured 2026-09-25, about 9 s): data loss 6.24e-10, RMS error 8.5e-04 on $u$ and 5.5e-02 on $c$.

---

## 7. Domain decomposition on the disk

**Problem.**

$$
\left\{\begin{aligned}
-\Delta u&=1 &&\text{in the disk of radius }R=2,\\
u&=0 &&\text{on the circle,}
\end{aligned}\right.
\qquad u=\frac{R^2-r^2}{4}.
$$

**Method.** Five-patch O-grid, curved at geometry order 4, DG-SIPG on every patch ($\sigma=50\,p(p+1)$, local $h$,
Dirichlet imposed weakly by the flux). Centre: $8\times8$ cells, $\mathbb Q_2$ Lagrange. Each petal: $2\times2$ cells,
$\mathbb Q_2$ plus one learned function, with its own MLP $[10,10,10]$ and $y$ the unit-cell coordinates:

$$\varphi_{10}(x)=b(y)\,N_p(x),\qquad b(y)=\prod_{d=1}^{2}\big(4y_d(1-y_d)\big)^2 .$$

The Lagrange part carries the interface coupling; the bubble keeps the enrichment off every face, and squared it lies
outside $\mathbb Q_2$. Loss: $-\Delta u_h-1$ on 2000 points of the disk of radius $0.98R$; 10 Adam epochs, then 120 ENG ($\lambda=5\cdot10^{-6}$).

**Results.** No run of this configuration is recorded; the reference is the same container, all $\mathbb Q_2$. The docstring records
an earlier design with the network alone in the petals: the patches disconnected, and the trained run (6.98e-02) sat 1 % from
the all-zero petals (6.89e-02). ⚠ Despite the file name, no patch is FEM or PINN: all five are DG, only the basis differs.

---

## See also

* `benchmarks/benchmarks_jax/dg_learned_basis`: learned bases (patchwise, cellwise, with a learned mapping) on
  several problems; its row `laplacian_1d_sin2pix / patchwise` is case 1.
* `benchmarks/benchmarks_jax/inverse_reaction`: case 6 on the 2D disk, through four discretisations (DG / FEM,
  unstructured / block-structured).
* `examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py`: the same `Projector` pattern for a PINN.
