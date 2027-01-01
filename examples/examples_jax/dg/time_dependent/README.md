# Time-dependent problems, DG

A spatial DG operator (weak form plus numerical flux) and a Butcher tableau, time-stepped by `TimeDiscreteDGscheme` (or `ExplicitTimeDiscreteDGscheme` for an explicit tableau): four hyperbolic cases, two heat equations and one stiff reaction-diffusion system.

| file | problem | space, face flux | time scheme | checks |
|---|---|---|---|---|
| `1d_transport_equation.py` | transport, Shu-Osher profile, periodic | Taylor $\mathbb P_2$, upwind, artificial viscosity | RK4 | one period: $u(T)=u_0$ |
| `1d_sod_shock_tube.py` | Euler, Sod | Taylor $\mathbb P_2$, HLLC, artificial viscosity | SSPRK3 | exact Riemann solution |
| `2d_euler_cylindrical_explosion.py` | Euler 2D, cylindrical explosion | Taylor $\mathbb Q_1$, HLLC, artificial viscosity; $\mathbb Q_2$ with `--limiter` | SSPRK3 (explicit, stored cell-mass inverses) | 1D radial reference, conservation |
| `2d_euler_riemann.py` | Euler 2D, Riemann problem (Lax-Liu configuration 3) | Taylor $\mathbb Q_1$, HLLC, positivity limiter, transmissive sides | SSPRK3 | density contours |
| `1d_heat_equation_parametric.py` | heat, diffusivity $\alpha$ | Taylor $\mathbb P_2$, SIPG | implicit Euler | 2000 values of $\alpha$ in one `vmap` |
| `2d_heat_equation_unstructured_disk.py` | heat, unit disk | Lagrange $\mathbb Q_2$ isoparametric, SIPG | implicit Euler | curved unstructured mesh |
| `2d_gray_scott_reaction_diffusion.py` | Gray-Scott, periodic | Taylor $\mathbb Q_2$, diagonal SIPG | Pareschi-Russo | gap to a finite-difference reference |

## Discretisation, common to all

**Semi-discrete problem.** Find $u_h(t)\in V_h$ (discontinuous, one polynomial per cell), with $u_h(0)$ the $L^2$ projection of $u_0$, such that

$$
(\partial_t u_h,v)+A_h(u_h,v)=0\qquad\forall v\in V_h,
\qquad
A_h(u,v)=\sum_K\int_K\big(a(u,v)-l(v)\big)\,dx+\sum_F\int_F\Phi_F(u,v)\,ds .
$$

The volume part comes from the weak form, the face part $\Phi_F$ from the numerical flux, and the two are assembled separately. Boundary faces see a ghost state $u^+=g$ (weak Dirichlet). With `PeriodicEllipticDGscheme`, the two ends of each axis are paired as one more interior face.

**Face terms.** With $[w]=w^--w^+$ and $\{w\}$ the mean, the hyperbolic files use $a(u,v)=-f(u)\cdot\nabla v$ and $\Phi_F=\hat f(u^-,u^+,n)\cdot[v]$. The diffusion files use SIPG:

$$
\Phi_F(u,v)=-\{A\nabla u\}\cdot n\,[v]-\{A\nabla v\}\cdot n\,[u]+\frac{\sigma}{h}\,\big(n^T\{A\}n\big)\,[u][v].
$$

**Stages.** A stage is a linear combination of whole DG operators, the flux included. With $M$ the block-diagonal mass matrix, stage $i$ solves

$$
M\,U_i-M\,u_n+a_{ii}\Delta t\,A_h(U_i,t_i)+\Delta t\sum_{j<i}a_{ij}\,A_h(U_j,t_j)=0,
$$

and a final $b$-weighted stage is appended when $b$ is not the last row of $A$. Each stage is solved by Newton with a matrix-free Krylov solver (CG by default, $\|F\|\le10^{-13}$). An explicit stage ($a_{ii}=0$) is a mass solve; `ExplicitTimeDiscreteDGscheme` stores the inverses of the cell masses once, and a stage is then one residual and one product per cell.

**Tableaux.**

$$
\text{RK4 }\begin{array}{c|cccc}0&&&&\\\tfrac12&\tfrac12&&&\\\tfrac12&0&\tfrac12&&\\1&0&0&1&\\\hline&\tfrac16&\tfrac13&\tfrac13&\tfrac16\end{array}
\qquad
\text{SSPRK3 }\begin{array}{c|ccc}0&&&\\1&1&&\\\tfrac12&\tfrac14&\tfrac14&\\\hline&\tfrac16&\tfrac16&\tfrac23\end{array}
\qquad
\text{implicit Euler }\begin{array}{c|c}1&1\\\hline&1\end{array}
\qquad
\text{Pareschi-Russo }\begin{array}{c|cc}\gamma&\gamma&0\\1&1-\gamma&\gamma\\\hline&1-\gamma&\gamma\end{array},\ \ \gamma=1-\tfrac{\sqrt2}{2}.
$$

**Artificial viscosity** (`ArtificialViscosity`, hyperbolic files). Troubled cells are flagged once per step from $u_n$ (Persson-Peraire indicator), and $\nu_K\,\nabla u\cdot\nabla v$ is added with an SIPG face term, $\sigma=(p+1)(p+2)$ and local $h$:

$$
\nu_K=\nu_0\,\frac{h_K\,\lambda(u_{K,0})}{p}\;S\Big(\frac{s_K-s_0+\kappa}{2\kappa}\Big),
\qquad s_K=\log_{10}\frac{E_{\mathrm{top},K}}{E_K},\quad s_0=-4\log_{10}p .
$$

$E$ is the energy of the DOF coefficients ($E_{\mathrm{top}}$ that of the highest modes: those of degree $p$ in some direction, the last mode in 1D), $u_{K,0}$ the coefficient of the constant mode, $S$ a cosine ramp from 0 to 1, and $\kappa=0.5$.

---

## 1. Linear transport, Shu-Osher profile: `1d_transport_equation.py`

**Problem.** $a=1$, $(0,1)$ periodic; $u_0$ is the Jiang-Shu four-feature profile (triple Gaussian, square wave, triangle, half ellipse), mapped to $(0,1)$ by $x_0=2x-1$ and lifted by $+1$. $T=1$ is one period, so $u(T)=u_0$.

$$
\partial_tu+a\,\partial_xu=0 .
$$

**Method.**
* `ConservationLawWeakForm1D` with $f(u)=au$; LLF with $\alpha=|a|$, which is exactly upwind.
* Taylor $\mathbb P_2$, 100 cells, RK4, $\Delta t=0.05\,h/(2p+1)$.
* Run twice: without and with artificial viscosity ($\nu_0=1$, $\lambda=|a|$).

**Results.** None recorded; both runs are plotted against $u_0$.

---

## 2. Sod shock tube: `1d_sod_shock_tube.py`

**Problem.** $\gamma=1.4$, $p=(\gamma-1)\big(E-\tfrac12\rho u^2\big)$, $T=0.2$, Riemann data at $x_0=0.5$: $(\rho,u,p)=(1,0,1)$ left, $(0.125,0,0.1)$ right.

$$
\left\{
\begin{aligned}
\partial_t\rho+\partial_x(\rho u)&=0,\\
\partial_t(\rho u)+\partial_x(\rho u^2+p)&=0,\\
\partial_tE+\partial_x\big(u(E+p)\big)&=0 .
\end{aligned}
\right.
$$

**Method.**
* `EulerWeakForm1D`, Taylor $\mathbb P_2$, 64 cells, quadrature order 3; the Riemann data serve as boundary ghost states (the waves do not reach the ends by $T$).
* Faces: the finite-volume `EulerHLLCFlux` applied to the DG traces (`HyperbolicFluxDG`). With the Davis bounds $S_L=\min(u_L-c_L,u_R-c_R)$, $S_R=\max(u_L+c_L,u_R+c_R)$:

$$
S^*=\frac{p_R-p_L+\rho_Lu_L(S_L-u_L)-\rho_Ru_R(S_R-u_R)}{\rho_L(S_L-u_L)-\rho_R(S_R-u_R)},
\qquad
\hat f\in\{F_L,\ F^*_L,\ F^*_R,\ F_R\}\ \text{by the signs of } S_L,S^*,S_R .
$$

* Artificial viscosity with $\nu_0=0.15$, $\lambda=|u|+c$. SSPRK3, $\Delta t=0.15\,h/(3\,(2p+1))$.

**Results.** Plotted against the exact solution (rarefaction $[0.263,0.486]$, contact $0.685$, shock $0.850$). $\nu_0=0.15$ comes from a sweep over $[0.02,2]$: it roughly halves the contact width compared with $\nu_0=2$ (about $0.035$ against $0.07$), and the minimum density stays within $0.001$ of $0.125$.

⚠ Below $\nu_0\approx0.05$, HLL develops a stationary spike at $x_0$, which lies on a cell interface; HLLC does not.

---

## 3. Heat 1D, batched over the diffusivity: `1d_heat_equation_parametric.py`

**Problem.** $\alpha\sim\mathcal U([1,1.5])$, 2000 draws, $T=0.1$:

$$
\left\{
\begin{aligned}
\partial_tu-\alpha\,\partial_{xx}u&=0 &&\text{in }(0,1),\\
u&=0 &&\text{at }x=0,1,
\end{aligned}
\right.
\qquad u(x,t;\alpha)=e^{-\alpha\pi^2t}\sin\pi x .
$$

**Method.**
* $a(u,v)=\alpha\,\nabla u\cdot\nabla v$, SIPG with $A=\alpha I$, $\sigma=(p+1)(p+2)$, global $h=1/20$.
* Taylor $\mathbb P_2$, 20 cells; implicit Euler, $\Delta t=10^{-3}$, 100 steps.
* $\alpha$ is a `jnp` leaf of the weak form, so `jax.vmap` solves the 2000 problems in one compiled program.

**Results.** None recorded; the script prints the time of one draw against the batch, and the error statistics over the draws.

⚠ An untimed warm-up solve runs first: without it, the one-time JAX start-up can invert the comparison.

---

## 4. Heat on the disk, unstructured mesh: `2d_heat_equation_unstructured_disk.py`

**Problem.** Unit disk, $T=0.15$; no closed form used.

$$
\left\{
\begin{aligned}
\partial_tu-\Delta u&=0 &&\text{in the disk},\\
u&=0 &&\text{on the circle},
\end{aligned}
\right.
\qquad u_0=1-x^2-y^2 .
$$

**Method.**
* O-grid mesh (central square and four curved petals, 3 cells per block edge), isoparametric Lagrange $\mathbb Q_2$.
* `LaplacianWeakForm`, SIPG with $\sigma=2p(p+1)$ and local $h$. Implicit Euler, $\Delta t=0.01$, 15 steps.

**Results.** None recorded; the script prints $\max u_h(T)$ and plots $u_h(T)$.

⚠ The affine rule $\sigma=p(p+1)$ is not coercive on curved cells, and a time loop amplifies any negative eigenvalue step after step.

---

## 5. Gray-Scott reaction-diffusion: `2d_gray_scott_reaction_diffusion.py`

**Problem.** $\Omega=(-1,1)^2$ periodic, $u_0=1-e^{-10((x+0.05)^2+(y+0.02)^2)}$, $v_0=e^{-10((x-0.05)^2+(y-0.02)^2)}$; $\varepsilon_1=0.2$, $\varepsilon_2=0.1$, $b_1=40$, $b_2=100$, $c_1=c_2=1000$.

$$
\left\{
\begin{aligned}
\partial_tu&=\varepsilon_1\Delta u+b_1(1-u)-c_1uv^2,\\
\partial_tv&=\varepsilon_2\Delta v-b_2v+c_2uv^2 .
\end{aligned}
\right.
$$

**Method.**
* One 2-component Taylor $\mathbb Q_2$ space, $24\times24$ cells; the reaction goes into $a$:

$$
a\big((u,v),(\varphi,\psi)\big)=\varepsilon_1\nabla u\cdot\nabla\varphi+\varepsilon_2\nabla v\cdot\nabla\psi+\big(c_1uv^2-b_1(1-u)\big)\varphi+\big(b_2v-c_2uv^2\big)\psi .
$$

* `DiagonalSIPGFlux`: the SIPG face term of each component with its own diffusivity $D=(\varepsilon_1,\varepsilon_2)$, $\sigma=(p+1)(p+2)$, global $h$.
* Pareschi-Russo, fully implicit (the reaction is stiff), $\Delta t=10^{-2}$, 40 steps, $T=0.4$; Newton-BiCGSTAB with block-Jacobi preconditioning, $\|F\|\le10^{-10}$.
* Reference: periodic finite differences, $160\times160$, RK4 with $\Delta t=2\cdot10^{-5}$.

**Results.** Relative $\ell^2$ and max gaps of $u$, $v$ to the reference are printed; none recorded.

---

## 6. Cylindrical explosion (2D Sod problem): `2d_euler_cylindrical_explosion.py`

**Problem.** Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., sec. 17.1: $\gamma=1.4$, $\Omega=(-1,1)^2$, $T=0.25$, Sod's data on a disc, at rest:

$$
(\rho,p)=(1,1)\ \text{for } r<0.4,\qquad (\rho,p)=(0.125,0.1)\ \text{for } r>0.4,
$$

$$
\partial_t\begin{pmatrix}\rho\\\rho\mathbf v\\E\end{pmatrix}+\nabla\cdot\begin{pmatrix}\rho\mathbf v\\\rho\mathbf v\otimes\mathbf v+p\,I\\\mathbf v(E+p)\end{pmatrix}=0,
\qquad p=(\gamma-1)\big(E-\tfrac12\rho|\mathbf v|^2\big).
$$

A circular shock ($r\approx0.8$) and contact ($r\approx0.6$) run outward, a rarefaction runs inward and focuses at the centre. The waves do not reach the box by $T$: the ambient state is an exact ghost state on the four sides.

**Method.**
* `EulerWeakForm(dim=2)`, Taylor $\mathbb Q_1$, $160\times160$ cells (409 600 DOFs), quadrature order 3.
* Faces: the finite-volume `EulerHLLCFlux` on the DG traces (`HyperbolicFluxDG`), the same object as in 1D, written in the frame of the face normal.
* Artificial viscosity, $\nu_0=0.5$, $\lambda=|\mathbf v|+c$ (`euler_wave_speed_bound`). In 2D the top modes are the shell $\max_l\alpha_l=p$ of the $\mathbb Q_p$ basis, so a front aligned with an axis is flagged.
* SSPRK3 with `ExplicitTimeDiscreteDGscheme`, $\Delta t=\min\big(0.8\,h/(2\cdot3\cdot2),\ h^2/(2\cdot2\,\sigma\,\nu_{\max})\big)$: the hyperbolic CFL bound (speed bound 2 over the run) and the parabolic bound of the added diffusion; the second one is active, 480 steps.
* Initial state: the cell averages of the data (higher modes zero). The $L^2$ projection of the sharp disc on $\mathbb Q_1$ has negative densities at quadrature points of the cut cells.
* Reference: the radial 1D Euler system with its geometric source (`RadialEulerPDE`), finite volumes, HLLC, 2000 cells; the 2D solution is cut along the $x$-axis and the diagonal.

**Results** (CPU). 68 s for the time loop, compile included; mass and energy conserved to $6\cdot10^{-14}$ and $7\cdot10^{-14}$ (relative). $L^1$ gap of the density to the radial reference: 0.0034 along the axis, 0.0038 along the diagonal. 388 of 25 600 cells carry viscosity at $T$, all on the shock. Minimum density over the run: 0.116 with viscosity, 0.105 without (ambient 0.125). `--quick` runs $48\times48$ cells in a few seconds.

**With `--limiter`** (`euler_positivity_limiter`, Zhang-Shu): the state is scaled towards each cell mean after every stage until $\rho$ and $p$ are $\ge10^{-13}$ at the cell and face quadrature points and the Gauss-Lobatto $\times$ Gauss points; the initial state is then the limited $L^2$ projection, and $\Delta t$ also meets $2\Delta t\,S/h\le\hat w_1$ ($\hat w_1=1/2$ at $\mathbb Q_1$, $1/6$ at $\mathbb Q_2$). At $\mathbb Q_2$ the viscosity is off by default (with it the cell means leave the admissible set after a few steps). $160\times160$ cells, CPU, compile included:

| run | time loop | $L^1$ gap, axis / diagonal | cells at the bound per step (mean / max) |
|---|---|---|---|
| $\mathbb Q_1$ + viscosity (default) | 67 s | 0.0034 / 0.0038 | n/a |
| $\mathbb Q_1$ + viscosity + limiter | 72 s | 0.0032 / 0.0036 | 0.0 / 8 |
| $\mathbb Q_2$ + limiter, no viscosity | 172 s | 0.0021 / 0.0024 | 3.8 / 32 |

Mass and energy are conserved to $10^{-14}$ in all three.

---

## 7. 2D Riemann problem: `2d_euler_riemann.py`

**Problem.** Configuration 3 of Schulz-Rinne, Collins and Glaz (1993), as numbered by Lax and Liu (1998) and computed by Kurganov and Tadmor (2002): $\gamma=1.4$, $\Omega=(0,1)^2$, $T=0.3$, four constant states around $(0.5,0.5)$:

| quadrant | $\rho$ | $u$ | $v$ | $p$ |
|---|---|---|---|---|
| $x>0.5,\ y>0.5$ | 1.5 | 0 | 0 | 1.5 |
| $x<0.5,\ y>0.5$ | 0.5323 | 1.206 | 0 | 0.3 |
| $x<0.5,\ y<0.5$ | 0.138 | 1.206 | 1.206 | 0.029 |
| $x>0.5,\ y<0.5$ | 0.5323 | 0 | 1.206 | 0.3 |

The four interfaces are shocks; they meet in a mushroom-shaped jet along the diagonal.

**Method.**
* `EulerWeakForm(dim=2)`, Taylor $\mathbb Q_1$, $128\times128$ cells, HLLC on the DG traces, SSPRK3 (`ExplicitTimeDiscreteDGscheme`).
* `boundary_conditions={"boundary": Transmissive()}`: the ghost state of the face flux is the interior trace, $\hat F(u,u;n)=F(u)\cdot n$.
* `limiter=euler_positivity_limiter(1.4)`, applied to the $L^2$ projection and after every stage; $\Delta t=\min\big(0.8\,h/(2\cdot3\,S),\ h/(2\cdot2\,S)\big)$ with $S=3$ (the means reach $|v|+c=2.91$). No artificial viscosity.

**Results** (CPU). 102 s for the time loop, compile included (864 steps, 262 144 DOFs); $\rho\ge0.103$ and $p\ge1.4\cdot10^{-13}$ at the check points over the run, 50 cells on average (240 at most) scaled by the limiter per step: the oscillations of an unlimited DG scheme at the shocks reach the pressure bound there. `--quick` runs $48\times48$ cells in 8 s.

⚠ $\mathbb Q_2$ (`--orders 1 2`) is not usable yet: where a shock meets a transmissive side (normal velocity about zero) the boundary cell gains mass step after step from $t\approx0.26$ and the run ends on a non-finite state at CFL 0.8 ($48^2$ and $96^2$), with two density blobs of about 12 at CFL 0.4; with Dirichlet sides it finishes. The artificial viscosity does not help at $\mathbb Q_2$. A slope (TVB) limiter is the next step.

---

## See also

* `benchmarks/benchmarks_jax/dg_hyperbolic` (benchopt): transport in 1D and 2D and Burgers across degrees, with and without the limiter; Sod with LLF, HLL, HLLC and Roe, and on a non-uniform mesh.
* `benchmarks/benchmarks_jax/heat_time_convergence` (benchopt): the DG rows, i.e. orders in $\Delta t$ and $h$ for every tableau.
* `../../fem/solve/time_dependent/`: the CG-FEM versions of the heat and Gray-Scott cases (Gray-Scott with Neumann conditions there).
