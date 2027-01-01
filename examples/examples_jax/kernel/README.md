# Kernel collocation, stationary problems

Elliptic problems solved by collocation on a basis of Gaussian kernels: the linear coefficients come from a least-squares solve, with no training. The last three cases also learn the kernel itself (widths, centers or a feature map) by an outer optimisation.

| file | problem | domain | kernel |
|---|---|---|---|
| `laplacian_2d_square.py` | Poisson | $(-1,1)^2$ | Gaussian, $\sigma=0.5$ |
| `laplacian_2d_flower.py` | Poisson | flower | Gaussian, $\sigma=0.5$ |
| `laplacian_2d_batman.py` | Poisson | Batman shape | Gaussian, $\sigma=0.5$ |
| `helmholtz_2d_square.py` | $-\Delta u+k^2u=f$, $k=2$ | $(-1,1)^2$ | Gaussian, $\sigma=0.5$ |
| `advection_reaction_diffusion_1d_segment.py` | ADR, variable diffusion | $(-1,1)$ | Gaussian, $\sigma=0.2$ |
| `advection_reaction_diffusion_2d_square_isotropic_diffusion.py` | ADR, $d=I$ | $(-1,1)^2$ | Gaussian, $\sigma=0.5$ |
| `advection_reaction_diffusion_2d_square_anisotropic_diffusion.py` | ADR, $d=(1+x)I$ | $(-1,1)^2$ | Gaussian, $\sigma=0.5$ |
| `advection_reaction_diffusion_2d_square_convection_dominated.py` | ADR, $\mathbf b=(10,0)$ | $(-1,1)^2$ | Gaussian, $\sigma=0.4$ |
| `laplacian_2d_square_learn_variance.py` | Poisson | $(0,1)^2$ | fixed against learned widths |
| `laplacian_2d_square_learn_variance_centers.py` | Poisson | $(0,1)^2$ | fixed against learned centers and features |
| `laplacian_2d_flower_learnable.py` | $-\Delta u=1$ | flower | fixed against learned centers and widths |
| `linear_elasticity_cantilever_kernel.py` | linear elasticity, cantilever | $(0,8)\times(-\frac12,\frac12)$ | Gaussian, $\sigma=0.8$ |
| `linear_elasticity_cantilever_random_features.py` | linear elasticity, cantilever | $(0,8)\times(-\frac12,\frac12)$ | random features (RFM), 5 patches $\times$ 200 |
| `linear_elasticity_cantilever_random_features_global.py` | linear elasticity, cantilever | $(0,8)\times(-\frac12,\frac12)$ | global random features, 1000, no POU |
| `linear_elasticity_cantilever_learned_bases.py` | linear elasticity, cantilever | $(0,8)\times(-\frac12,\frac12)$ | 4 learned bases of 100 functions (Projector) |

## Common setting

**Approximation.** With centers $\mathbf y_j$ and a Gaussian kernel (`KernelBasis`, `GaussianKernel`),

$$
u_h(\mathbf x)=\sum_{j=1}^{M}\alpha_j\,k(\mathbf x,\mathbf y_j),\qquad k(\mathbf x,\mathbf y)=\exp\Big(-\frac{|\mathbf x-\mathbf y|^2}{2\sigma^2}\Big).
$$

**Collocation** (`EllipticCollocationScheme`). The residuals of the physical model are imposed at $N$ interior and $N_b$ boundary points: the PDE inside, Dirichlet ($u=g$) on the boundary. This gives an overdetermined system in $\alpha$, solved in the least-squares sense by Newton (`solve`); the problems here are linear, so one or two iterations suffice. Unless stated otherwise, the centers are the interior collocation points ($M=N$), drawn at random.

**Learned kernels.** The kernel parameters $\theta$ become trainable, and $\alpha(\theta)$ is the collocation solution for these parameters (`CollocationEllipticApproximationSpace`, differentiated through the solve). `Projector` (ENG) then minimises the PDE and boundary residuals of $u_h(\theta,\alpha(\theta))$ at fresh random points.

---

## 1. Poisson on simple and complex domains

`laplacian_2d_square.py`, `laplacian_2d_flower.py`, `laplacian_2d_batman.py`

**Problem.** $-\Delta u=f$, $u=g$ on the boundary, with $u=\sin(\pi x)\sin(\pi y)$:

| file | domain | points (interior, boundary) |
|---|---|---|
| square | $(-1,1)^2$, $g=0$ | 1000, 100 |
| flower | $r<0.35+0.15\cos 6\theta$ around $(0.5,0.5)$ | 1000, 100 |
| Batman | the Batman curve, in $(-7.2,7.2)\times(-3.5,3.5)$ | 1000, 300 |

**Method.** The flower and Batman domains are `VolumetricDomain`s defined in the file by a level set (for sampling the interior) and a parametrised boundary curve (for sampling the boundary).

**Results.** None recorded; the relative $L^2$ error is printed and the solution plotted (with its error on the Batman shape).

---

## 2. Helmholtz

`helmholtz_2d_square.py`

**Problem.** $-\Delta u+4u=f$ on $(-1,1)^2$, $u=0$ on the boundary, $u=\sin(\pi x)\sin(\pi y)$; residual written in the file.

**Method.** 1000 interior and 200 boundary points, 2 Newton iterations.

**Results.** None recorded; the relative $L^2$ error is printed, solution and error plotted.

---

## 3. Advection-reaction-diffusion

`advection_reaction_diffusion_1d_segment.py`, `advection_reaction_diffusion_2d_square_isotropic_diffusion.py`, `advection_reaction_diffusion_2d_square_anisotropic_diffusion.py`, `advection_reaction_diffusion_2d_square_convection_dominated.py`

**Problem.** In divergence form, with Dirichlet data and $f$ from the exact solution $u=\sin(\pi x)$ in 1D, $\sin(\pi x)\sin(\pi y)$ in 2D:

$$
-\nabla\cdot(d\,\nabla u)+\mathbf b\cdot\nabla u+c\,u=f .
$$

| file | $d$ | $\mathbf b$ | $c$ | points |
|---|---|---|---|---|
| 1D | $1+0.5x$ | $1$ | 1 | 500, 2 |
| isotropic | $I$ | $(1,0)$ | 1 | 1000, 200 |
| anisotropic | $(1+x)\,I$ | $(1,0)$ | 1 | 1000, 200 |
| convection dominated | $I$ | $(10,0)$ | 1 | 500, 300 |

**Method.** The operator is the library's `GeneralEllipticResidual` / `GeneralElliptic`. Each file first checks at one point that the manufactured $f$ satisfies the PDE.

**Results.** None recorded; the relative $L^2$ and maximum errors are printed, solution and error plotted.

---

## 4. Learned kernel widths and centers

`laplacian_2d_square_learn_variance.py`, `laplacian_2d_square_learn_variance_centers.py`

**Problem.** $-\Delta u=f$ on $(0,1)^2$, $u=0$ on the boundary, $u=\sin(\pi x)\sin(\pi y)$.

**Method.** Both files compare a classical and a learned kernel basis on the same 81 centers ($9\times9$ grid), with 300 interior and 100 boundary collocation points.

* Classical: `GaussianKernel`, fixed $\sigma=0.3$, one collocation solve.
* `learn_variance`: one width $\sigma_j$ per center (`GaussianKernelLocal`), trained 80 epochs.
* `learn_variance_centers`: `DeepFeatureGaussianKernel`, $k(\mathbf x,\mathbf y)=\exp\big(-\sum_iw_i(\phi_i(\mathbf x)-\phi_i(\mathbf y))^2\big)$ with $\phi(\mathbf x)=\mathbf x+\text{MLP}(\mathbf x)$; the weights, the MLP and the centers are trained, 80 epochs.

**Results.** None recorded; both $L^2$ errors and times are printed, and the solutions, errors, loss history and (for centers) the kernel footprints are plotted.

---

## 5. Learned kernel on the flower

`laplacian_2d_flower_learnable.py`

**Problem.** $-\Delta u=1$ on the flower of section 1, $u=0$ on the boundary; no closed form.

**Method.** Classical: $\sigma=0.5$, centers on the 300 interior collocation points. Learned: 81 random centers, trainable together with one width per center, 100 ENG epochs.

**Results.** None recorded; both solutions and their PDE residuals are plotted.

---

## See also

* `time_dependent/`: the same bases in time-stepping schemes.
* `benchmarks/benchmarks_jax/kernel`: kernel collocation benchmarks (benchopt).

---

## Linear elasticity: the Timoshenko-Goodier cantilever

`linear_elasticity_cantilever_kernel.py`, `linear_elasticity_cantilever_random_features.py`, `linear_elasticity_cantilever_random_features_global.py`, `linear_elasticity_cantilever_learned_bases.py`

**Problem.** The case of the FEM example `fem/solve/classical_approach/elasticity/solve_2d_linear_elasticity_cantilever.py`, in strong form (`LinearElasticityND`), plane stress, $E=10^3$, $\nu=0.3$:

$$
-\mu\,\Delta u-(\lambda+\mu)\,\nabla(\nabla\cdot u)=0,\qquad
\sigma(u)\,n=\big(2\mu\,\varepsilon(u)+\lambda\,\mathrm{tr}\,\varepsilon(u)\,I\big)\,n .
$$

The exact displacement (a cubic) is imposed on the west side, the exact parabolic shear traction on the east side, the long faces are free ($\sigma n=0$).

**Method.** One displacement field with two components. Each side has its own collocation points (`bc_collocation_points={side: points}`) and its own residual: 1600 interior points, 40 on each end, 320 on each long face. The interior and traction rows are weighted by $1/\mu^2$. The system is linear and solved by one SVD (`LinearLeastSquares`). The kernel width decides the accuracy: narrow kernels ($\sigma \le 0.25$) return $u\approx0$, wide ones suit the smooth (cubic) solution.

- kernels: Gaussian, $\sigma=0.8$, centred on the interior points;
- random features (`RandomFeaturePOUBasis`): 5 patches centred on $x=0,2,\dots,8$, radii $(1, \tfrac{0.5}{0.75})$, 200 `tanh` features each. The patches must cover the beam where their windows sum to one (flat part $|t|\le0.75$): centred in their cells, the windows fall to $1/2$ on the faces and the solution is lost.
- global random features (`RandomFeaturesBasis`): 1000 frozen `tanh` features centred on interior points, bandwidth $s=2$, no patches. Nothing to lay out on the geometry, which matters where a partition of unity is hard to build. Bandwidth at 1000 features: $s=0.5$: $1.3\cdot10^{-7}$, $1$: $7.5\cdot10^{-9}$, $2$: $2.5\cdot10^{-10}$, $4$: $8.8\cdot10^{-10}$.

**Results.**

| basis | functions | relative $L^2$ error | tip deflection (exact 2.0700) | time |
|---|---|---|---|---|
| Gaussian kernels | 1600 | $1.8\cdot10^{-2}$ | 2.0343 | 8 s |
| random features, POU | 1000 | $7.9\cdot10^{-8}$ | 2.0700 | 5 s |
| global random features | 1000 | $4.9\cdot10^{-10}$ | 2.0700 | 3 s |

**Learned bases** (`linear_elasticity_cantilever_learned_bases.py`). Only 100 functions per basis, whose parameters are trained: the coefficients come from the collocation solve on 400 fixed interior points, and a `Projector` minimises the PINN loss of the same strong form (`LinearElasticityND(model_type="x_dofsl")`) on points drawn anew at each epoch, the gradient going through the solve by its implicit adjoint (`CollocationEllipticApproximationSpace`). 100 epochs of ENG:

| basis (100 functions) | learned | error before | after | time |
|---|---|---|---|---|
| Gaussian kernels | centres, $\sigma$ | $1.0$ | $6.7\cdot10^{-4}$ | 24 s |
| global random features | centres, $w$, $b$ | $7.5\cdot10^{-5}$ | $6.3\cdot10^{-5}$ | 24 s |
| random features, POU (2 patches $\times$ 50) | $w$, $b$ | $9.1\cdot10^{-2}$ | $2.0\cdot10^{-4}$ | 27 s |
| `DeepBasis` (MLP 2-32-100) | the MLP | $1.0$ | $1.9\cdot10^{-3}$ | 22 s |

At 100 functions the POU needs few, rich patches: 3 patches of 33 or 5 of 20 give 1.0 with the fixed basis.
