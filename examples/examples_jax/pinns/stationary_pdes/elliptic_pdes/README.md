# Elliptic PDEs, PINNs

Scalar elliptic problems solved by physics-informed neural networks: Poisson on simple and complex domains, parametric problems, curvilinear coordinates, and multi-material interfaces.

| file | problem | conditions | optimizer |
|---|---|---|---|
| `laplacian_2d_square.py` | Poisson, $(-1,1)^2$ | Dirichlet, strong then weak | ENG, Adam, SS-BFGS |
| `laplacian_4d_hypercube.py` | Poisson, $(-1,1)^4$ | Dirichlet, strong then weak | ENG |
| `laplacian_2d_fish.py` | Poisson, fish-shaped domain | Dirichlet, weak | ENG, against CG-FEM |
| `laplacian_2d_square_parametric_dirichlet_neumann.py` | Poisson, $\mu\in[1,2]$ in the data | mixed, weak | SS-BFGS, ENG |
| `laplacian_2d_disk_parametric_dirichlet_neumann.py` | $-\mu\Delta u=f$, unit disk | mixed, weak | SS-BFGS, ENG |
| `reaction_diffusion_2d.py` | $-\Delta u+u=f$ | Dirichlet, strong | ENG, adaptive regularization |
| `helmholtz_2d_square_with_features.py` | Helmholtz, parametric | periodic, by embedding | ENG |
| `poisson_2d_cylindrical.py` | Poisson in $(r,\theta)$ | Dirichlet, weak | ENG |
| `poisson_3d_axisymmetric.py` | Poisson in $(r,z)$ | Dirichlet, weak | ENG |
| `bi_material_electrostatic_2d.py` | electrostatics, two materials | Dirichlet, Neumann, interface, weak | ENG |
| `magnetostatic_2d.py` | magnet in vacuum | hard, by RBF correction | ENG, SS-Broyden |
| `magnetostatic_2d_tri_material.py` | magnet, polar piece, vacuum | hard, by RBF correction | ENG |
| `magnetostatic_2d_without_interface.py` | magnet in vacuum | lifting + RBF correction | ENG |

## Common setting

**Loss.** The unknown is a network $u_\theta$, an MLP unless stated otherwise. Each residual of the physical model (interior, one per boundary label, data) is evaluated at collocation points drawn by the sampler, and

$$
L(\theta)=\sum_\ell w_\ell\,\frac1{N_\ell}\sum_{i=1}^{N_\ell}\big|R_\ell(u_\theta)(x_i)\big|^2 ,
$$

with the weights $w_\ell$ keyed by residual label (`weights={"interior": [1.0], "boundary": [40.0]}`), 1 by default.

**Boundary conditions.** *Weak*: the boundary residual is one more term of $L$. *Strong*: a post-processing builds the condition into the ansatz, e.g. $u=\varphi\,N_\theta$ with $\varphi=0$ on $\partial\Omega$, and the boundary term disappears.

**Optimizer.** `Projector` defaults to energy natural gradient (ENG): a Gauss-Newton step $(G+\lambda I)^{-1}\nabla L$, $G$ the Gram matrix of the residual Jacobian, $\lambda$ the `matrix_regularization`, followed by a line search. Adam, SS-BFGS and SS-Broyden are chosen with `optimizer=`.

---

## 1. Poisson on the square

`laplacian_2d_square.py`

**Problem.** $-\Delta u=f$ in $(-1,1)^2$, $u=0$ on the boundary, $u=\sin(\pi x_1)\sin(\pi x_2)$.

**Method.**

* MLP $[32,32]$, 1000 collocation points.
* Strong condition, $u=(x_1+1)(1-x_1)(x_2+1)(1-x_2)\,N_\theta$, trained three times: ENG (50 epochs), Adam (1000), SS-BFGS (100).
* Weak condition, boundary weight 40, ENG.

**Results.** None recorded; each run is plotted against the exact solution, which compares the optimizers.

---

## 2. Poisson on the 4D hypercube

`laplacian_4d_hypercube.py`

**Problem.** $-\Delta u=f$ in $(-1,1)^4$, $u=0$ on the boundary, $u=\prod_{i=1}^4\sin(\pi x_i)$, $f=4\pi^2u$.

**Method.** MLP $[24,24,24]$, $10^4$ collocation points, 200 ENG epochs; strong condition by a post-processing that vanishes on $\partial\Omega$, then weak condition (`matrix_regularization=1e-4`).

**Results.** None recorded; the solution is plotted on 2D slices of the hypercube.

---

## 3. Poisson on a fish, PINN against FEM

`laplacian_2d_fish.py`

**Problem.** $-\Delta u=50$ in the fish (`Fish2D`: body ellipse, dorsal, tail and pelvic fins), $u=0$ on the boundary; no closed form.

**Method.**

* PINN: MLP $[16,16,16]$, 7500 interior and 4000 boundary points, boundary weight 40, 1500 ENG epochs.
* Reference: CG-FEM $\mathbb Q_3$ on an unstructured quadrilateral mesh ($h=0.025$) built with GMSH from the fish's own boundary curves, Dirichlet imposed on the boundary DOFs. The mesh is cached in `mesh_fish_p3_h0.025.npz`.

**Results.** None recorded; both solutions and their pointwise difference are plotted.

---

## 4. Parametric Dirichlet-Neumann problems

`laplacian_2d_square_parametric_dirichlet_neumann.py`, `laplacian_2d_disk_parametric_dirichlet_neumann.py`

**Problem.** The network takes $(x,\mu)$, $\mu\in[1,2]$, and solves a whole family at once.

| file | domain | equation | Dirichlet | Neumann |
|---|---|---|---|---|
| square | $(0,1)^2$ | $-\Delta u=1$ | $u=\mu$ on the other three sides | $\partial_nu=0$ on top |
| disk | unit disk | $-\mu\Delta u=f$ | lower half circle | upper half circle |

On the disk, $f$, $g_D$ and $g_N$ come from $u=\log(1+x_1^2+x_2^2+x_1x_2)$.

**Method.** MLP $[20,20,20]$ on $(x_1,x_2,\mu)$, boundary weights 30; SS-BFGS (500 epochs), then a fresh network with ENG (50 epochs).

**Results.** None recorded; both trainings are plotted.

---

## 5. Reaction-diffusion with adaptive ENG regularization

`reaction_diffusion_2d.py`

**Problem.** $-\Delta u+u=f$ in $(0,1)^2$, $u=0$ on the boundary (strong), $u=\sin(\pi x_1)\sin(\pi x_2)$.

**Method.** MLP $[16,16]$, 100 ENG epochs with Armijo line search and `adaptive_matrix_regularization=True`: $\lambda$ starts at $10^{-6}$ and is adjusted every epoch from the line-search outcome (relaxed when the full step is accepted, tightened when it fails), in the Levenberg-Marquardt manner.

**Results.** None recorded. A fixed $\lambda$ has to be hand-tuned: too large and the step degenerates into a slow gradient step, too small and the near-singular Gram matrix gives steps the line search keeps rejecting.

---

## 6. Helmholtz with a periodic embedding

`helmholtz_2d_square_with_features.py`

**Problem.** $\mu\in(0,1)$, $k=1$, in $(-1,1)^2$:

$$
-\Delta u+k^2u=f,\qquad u(x_1,x_2,\mu)=\cos(k\pi x_1)\cos(k\pi x_2)\,e^{-\mu^2}.
$$

**Method.**

* The solution is 2-periodic, so the network receives $(\cos(\pi x_i),\sin(\pi x_i))$ instead of $x_i$ (`embedding="periodic"`, `embedding_axes=[0, 1]`), and $\mu$ unchanged. The ansatz is periodic by construction: no boundary residual.
* MLP $[16,16]$, 2000 points, 150 ENG epochs.

**Results.** Relative $L^2$ error $2.8\cdot10^{-4}$ at 150 epochs with one feature per axis; three features give $2.6\cdot10^{-4}$ for a longer training.

---

## 7. Poisson in curvilinear coordinates

`poisson_2d_cylindrical.py`, `poisson_3d_axisymmetric.py`

**Problem.** The network takes the curvilinear coordinates directly and the operator carries the metric factors:

$$
-\Big(\partial_{rr}u+\frac1r\partial_ru+\frac1{r^2}\partial_{\theta\theta}u\Big)=f
\qquad\text{or}\qquad
-\Big(\partial_{rr}u+\frac1r\partial_ru+\partial_{zz}u\Big)=f .
$$

| file | domain | exact $u$ |
|---|---|---|
| cylindrical | $(r,\theta)\in(1,2)\times(0,2\pi)$ | $\sin(\pi(r-1))\cos(2\theta)$ |
| axisymmetric | $(r,z)\in(0,1)^2$ | $(1-r^2)\sin(\pi z)$, regular on the axis |

**Method.** The physical domain is the image of the unit square by a `DomainMapping`. Non-homogeneous Dirichlet data from the exact solution, weak, weight 40; MLP $[16,16,16]$, 2000 points, 50 ENG epochs.

**Results.** None recorded; solution and error are plotted.

---

## 8. Two-material electrostatics

`bi_material_electrostatic_2d.py`

**Problem.** $\Omega=(-1,1)^2$ with an inclusion $(-0.5,0.5)\times(-0.25,0.25)$. One network with two outputs, $u_{\text{out}}$ and $u_{\text{in}}$, each harmonic:

* $u_{\text{out}}=1$ on the west side, $-1$ on the east side, $\partial_nu_{\text{out}}=0$ on south and north;
* on the interface, $u_{\text{out}}=u_{\text{in}}$ and $\partial_nu_{\text{out}}=\varepsilon_r\,\partial_nu_{\text{in}}$, $\varepsilon_r=3.3$.

**Method.** All conditions weak; MLP $[16,16,16]$, 2000 interior and 6000 boundary points, 400 ENG epochs.

**Results.** None recorded; both outputs are plotted.

---

## 9. Magnetostatics with hard interface conditions

`magnetostatic_2d.py`, `magnetostatic_2d_tri_material.py`, `magnetostatic_2d_without_interface.py`

**Problem.** $\Omega=(0,1)^2$, magnet $\Omega_m=(0.3,0.5)\times(0.3,0.6)$ with $\mu_m=1.01$ and $B_c=1$; in the three-material case, a polar piece $\Omega_p=(0.5,0.6)\times(0.2,0.7)$ with $\mu_p=2000$. The potential is harmonic in each material, zero on $\partial\Omega$, continuous across interfaces, and its flux jumps by the magnetisation; with $\mathbf n$ leaving the magnet:

$$
\mu_m\,\partial_nu_{\text{vac}}-\partial_nu_{\text{mag}}=-B_c\,n_y .
$$

**Method.**

* One network per material. All boundary and interface conditions are hard: the vacuum field is $N_\theta+\sum_jc_j\varphi_j$, with Gaussian RBFs centred on boundary and interface points, and at every evaluation $c$ solves (pseudo-inverse, cut-off `rcond`) the linear system that imposes the conditions at those points. The loss holds only the Laplacian residuals.
* `magnetostatic_2d.py`: MLPs $[16]\times5$ (SiLU), 2000 ENG epochs. Optional harmonic corner functions $\operatorname{Re},\operatorname{Im}(w\log w)$ (`USE_CORNER_SINGULARITY`). If `Magneto_bi_validation.csv` (FEM reference, not shipped) is present, a second network is trained with 500 FEM data points added to the loss (SS-Broyden, 400 epochs), and both are compared to the reference.
* `magnetostatic_2d_tri_material.py`: three MLPs $[14]\times4$, seven blocks of constraints (outer boundary, continuity and flux on the three interfaces), 4000 ENG epochs.
* `magnetostatic_2d_without_interface.py`: a single network for $v=u-w$, where the piecewise-linear lifting $w$ satisfies the flux jump exactly ($w=-\tfrac{B_c}{\mu_m}(y-0.6)$ above the magnet, $\tfrac{B_c}{\mu_m}(0.3-y)$ below, 0 elsewhere). $v$ is then harmonic with no jump, up to $\mu_m\approx1$; only the outer Dirichlet condition goes through the RBF correction. 2000 ENG epochs with Armijo.

**Results.** None recorded; the scripts plot the potential and, when the CSV reference is present, print the relative $L^2$ error to it.

---

## See also

* `../elliptic_systems/`: Navier-Stokes, the vector case.
* `fem/solve/classical_approach/multi_materials/`, `dg/classical_approach/multi_materials/`: the same magnetostatic problems by FEM and DG.
* `examples/how_to_jax/pinns/helmholtz_2d_square_with_features.py`: several embeddings compared on the Helmholtz case.
