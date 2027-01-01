# Helmholtz, CG-FEM

These examples solve the complex Helmholtz equation with an absorbing boundary condition. The first two use a direct solve on a disk; the third uses a shifted-Laplacian multigrid preconditioner in a heterogeneous medium.

| file | domain, medium | solver | size |
|---|---|---|---|
| `solve_2d_helmholtz_robin_unstructured_disk.py` | unit disk, $k=32$ | dense direct solve | GMSH mesh, $\mathbb Q_3$ |
| `solve_2d_helmholtz_robin_unstructured_disk_batched_sources.py` | same, 64 sources | one LU, `jax.vmap` over sources | same |
| `solve_helmholtz_shifted_laplacian_precond_heterogeneous_hard.py` | unit square, $k$ = 100 / 150 | BiCGSTAB + CSL multigrid | $290^2$ $\mathbb Q_1$, 169 362 DOFs |
| `solve_helmholtz_schwarz_oras_vs_shifted_laplacian.py` | unit square, $k$ = 20 / 40 / 80 / 160 | BiCGSTAB + CSL multigrid, RAS, ORAS (impedance), additive and multiplicative; set-up, compilation and solve times; one figure per $k$ | up to $320^2$ $\mathbb Q_1$, 206 082 DOFs |
| `solve_helmholtz_scattering_annulus_schwarz.py` | annulus $0.25<\lvert x\rvert<1$, plane wave on a sound-soft hole, $k$ = 10 / 20 / 40 | FGMRES(20) + CSL multigrid, RAS, ORAS additive and multiplicative, ORAS + GDSW, ORAS + geometric coarse space, on coordinate-bisection subdomains; error against the Bessel series | GMSH mesh refined once, $\mathbb Q_2$, up to 40 392 DOFs |

## Common discretisation

The library writes the equation with $+\Delta$. The complex field is stored as a real pair:

$$
\Delta u+(\kappa+i\,\kappa_{\mathrm{im}})\,u=f,\qquad u=(u_{\mathrm{Re}},u_{\mathrm{Im}}),\qquad \kappa=k(x)^2 .
$$

**Weak form** (`HelmholtzWeakForm(dim, kappa, f, kappa_im)`). Find $u_h\in V_h$ such that

$$
b(u_h,v)=(f,v)\qquad\forall v\in V_h,
$$

with

$$
b(u,v)=-(\nabla u,\nabla v)+\big((\kappa+i\,\kappa_{\mathrm{im}})\,u,v\big)+i\,k\,\langle u,v\rangle_{\partial\Omega}.
$$

Each component is tested separately, so in complex notation $b$ is bilinear, not sesquilinear.

**Absorbing condition** (`Sommerfeld(k)`, i.e. `ComplexRobin(0, -k)`): $\partial_n u-i\,k\,u=0$ on the boundary.

**Shifted Laplacian** (`shifted_laplacian_solver`, after Oosterlee, Vuik, Mulder and Plessix). The preconditioner applies a multigrid cycle to the same problem with an imaginary shift $\kappa_{\mathrm{im}}=\varepsilon$:

$$
M_\varepsilon\,u=\Delta u+\big(k(x)^2+i\,\varepsilon(x)\big)\,u,\qquad \varepsilon(x)=2\,k(x).
$$

The shift is additive and $O(k)$. The multiplicative $\beta k^2$ used in the paper stalls at $k=100$, while the additive shift carries over pointwise to a heterogeneous medium with no retuning.

All sources are real, L1-normalised Gaussians: $f=(\delta_\sigma(x-x_0),0)$ with $\delta_\sigma(y)=e^{-|y|^2/2\sigma^2}/(2\pi\sigma^2)$.

---

## 1. Point sources on an unstructured disk

`solve_2d_helmholtz_robin_unstructured_disk.py` (needs the `mesh` extra)

**Problem.** The domain is the unit disk with $k=32$ ($\kappa=1024$), and the Sommerfeld condition holds on the whole circle. The source is two Gaussians with $\sigma=0.01$, centred at $(0.3,-0.2)$ and $(-0.4,0.5)$. The solution is an outgoing wave leaving through the boundary.

**Method.**

* The mesh is triangulated freely by GMSH (`mesh_size=0.1`), then recombined into quadrilaterals.
* Isoparametric $\mathbb Q_3$: geometry and element both have degree 3, with Gauss rule order 8.
* The problem is linear, so `LinearSolve` does one dense solve $u=u_0-J^{-1}F(u_0)$.
* ⚠ The default matrix-free CG assumes a definite operator. Helmholtz with $\kappa>0$ is not one.

**Results.** No measurement is recorded. The script plots $\mathrm{Re}\,u$, $\mathrm{Im}\,u$ and $|u|$.

---

## 2. Same disk, 64 random sources at once

`solve_2d_helmholtz_robin_unstructured_disk_batched_sources.py` (needs the `mesh` extra)

**Problem.** The equation, mesh and boundary condition are those of case 1. There are 64 random sources, each a mixture of three Gaussians:

$$
f^{(j)}=\Big(\textstyle\sum_{i=1}^{3}A_i^{(j)}\,\delta_{\sigma_i^{(j)}}\big(x-c_i^{(j)}\big),\,0\Big),\qquad A\sim\mathcal U[0.5,1.5],\ \sigma\sim\mathcal U[0.02,0.05],
$$

with centres drawn uniformly in the disk of radius 0.85.

**Method.**

* The source enters only the right-hand side, so the Jacobian $K$ is the same for every draw.
* $K$ is LU-factorised once, outside the `vmap`.
* `jax.vmap` runs one program that assembles each residual and back-substitutes: $u^{(j)}=u_0-K^{-1}F(u_0;f^{(j)})$.
* ⚠ The source must be a pytree (`GaussianMixtureSource`, a `ScimbaPytree`) whose parameters are leaves. With a plain closure, the traced values end up in `aux_data`, and the solve raises an error.

**Results.** No timing is recorded. The script plots the source and the solution for three random draws.

---

## 3. Heterogeneous medium, shifted-Laplacian multigrid

`solve_helmholtz_shifted_laplacian_precond_heterogeneous_hard.py`

**Problem.** The domain is $(0,1)^2$. The wavenumber is $k=150$ in the disk of radius 0.12 centred at $(0.5,0.5)$, and $k=100$ elsewhere. The boundary condition is $\partial_n u-100\,i\,u=0$ on all four sides, and the source is a Gaussian ($\sigma=0.02$) at $(0.5,1/32)$, so the wave has to cross the inclusion.

**Method.**

* $\mathbb Q_1$ on $290^2$ cells, from the pollution rule $h\sim k^{-3/2}$ calibrated on $k=40$, $h=1/40$ and applied at $k=150$.
* The preconditioner is one V-cycle on $M_\varepsilon$ with $\varepsilon(x)=2k(x)$.
* The hierarchy has two levels ($290\to145$, $kh_{\text{coarse}}\approx1.03$), with damped Jacobi ($\omega=0.5$), one pre-sweep and one post-sweep.
* The coarse level is solved by a dense LU. BiCGSTAB runs to tolerance $10^{-8}$.
* ⚠ Three levels amplify: at $kh=2.5$ the coarse grid no longer represents the wave, and the residual grows threefold per cycle.

**Results.** BiCGSTAB converges in **16 iterations** to a residual of $6.4\cdot10^{-9}$, where a dense direct solve would need about 230 GB. The field shows the shorter wavelength inside the inclusion.

---

## 4. Scattering by a sound-soft hole, Schwarz on an unstructured annulus

`solve_helmholtz_scattering_annulus_schwarz.py` (needs the `mesh` extra and scipy)

**Problem.** The plane wave $u_{\mathrm{inc}}=e^{ikx}$ hits the hole $\lvert x\rvert<0.25$ of the annulus $0.25<\lvert x\rvert<1$. The scattered field solves

$$
\Delta u_s+k^2u_s=0,\qquad u_s=-u_{\mathrm{inc}}\ \text{on}\ \lvert x\rvert=0.25,\qquad \partial_nu_s-i\,k\,u_s=0\ \text{on}\ \lvert x\rvert=1,
$$

with $k$ = 10, 20, 40. The Dirichlet datum is imposed by lifting.

**Method.**

* GMSH meshes the annulus (exact circles) in curved quads at $2h$, and every cell is split into four: the fine level is the solve mesh, the coarse level serves the two-level methods.
* Isoparametric $\mathbb Q_2$ at 11 nodes per wavelength (2 832, 11 256 and 40 392 DOFs). At $k=20$, $\mathbb Q_1$ at the same nodes per wavelength is 12 times less accurate.
* FGMRES(20) to $10^{-8}$ with: no preconditioner; the two-level CSL multigrid on the nested pair; RAS; ORAS (`transmission=complex_robin(0, -k)`) additive and multiplicative; ORAS with a GDSW or a geometric (the coarse level) coarse space.
* Subdomains by recursive coordinate bisection of the cells, one cell of overlap: 16 at every $k$, and $(k/5)^2$ (a fixed size in wavelengths).

**Results.** FGMRES iterations:

| | $k=10$, 4 / 16 | $k=20$, 16 | $k=40$, 16 / 64 |
|---|---|---|---|
| none | > 2000 | > 2000 | > 2000 |
| CSL-MG | 25 | 21 | 24 |
| RAS | 61 / > 500 | > 500 | > 500 / > 500 |
| ORAS | 18 / 45 | 51 | 55 / 132 |
| ORAS mult | 8 / 22 | 25 | 28 / 61 |
| ORAS + GDSW | 18 / 64 | 112 | 261 / > 500 |
| ORAS + geometric | 16 / 33 | 18 | 18 / 22 |

* ORAS on a fixed decomposition hardly depends on $k$; its count grows with the number of subdomains.
* GDSW makes ORAS worse: its coarse functions do not resolve the waves.
* The geometric coarse space and the CSL multigrid give counts independent of $k$. Both factor densely a coarse problem a quarter of the fine one (10 236 DOFs at $k=40$: 7 to 21 s of set-up, 2 to 3.6 s per solve), where one-level ORAS solves in 0.4 to 0.7 s.
* Relative $L^2$ error against the Bessel series of the same problem: $7.0\cdot10^{-3}$, $6.7\cdot10^{-3}$, $1.2\cdot10^{-2}$. Against free-space scattering (Hankel series) it is $3.7\cdot10^{-2}$ at $k=10$ and $1.8\cdot10^{-2}$ at $k=40$, mostly the reflection of the first-order condition.

---

## See also

* `benchmarks/benchmarks_jax/helmholtz_shifted_laplacian` (benchopt) compares BiCGSTAB alone with CSL + multigrid on the unit square. BiCGSTAB alone fails in both media. CSL converges in 35–37 iterations at $k=100$ on $160^2$ (about 6 s) and in 10 iterations with a $k=40$ inclusion in a $k=20$ background. Four `vmap`-batched sources take 6.7 s, against 5.9 s for one.
* `src/scimba_jax/linear_approximation/solvers/helmholtz.py` explains the cost: the dense coarse LU accounts for almost all of it.
