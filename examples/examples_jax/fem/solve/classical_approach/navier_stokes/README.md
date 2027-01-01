# Navier-Stokes

The unsteady cylinder by hand (any Re; every option: `--help`):

```bash
python solve_cylinder_schaefer_turek_unsteady_2d.py --re 100 --times 2,5,7.75,7.83,7.92,8 --output run.npz
python replay_cylinder_unsteady_2d.py run.npz --fields vorticity,speed,pressure --save figures
python compare_cylinder_unsteady_solvers.py --restart run.npz --solvers cahouet_chabat,pcd,lsc,fas
```

The first computes (about 3 min on a laptop: 24 092 DOFs, 960 steps), saves the history and draws it; the second
draws a saved run again; the third runs the same steps with several stage solvers (table, JSON, bars). The
results and what is not verified: section 4.

The incompressible Navier-Stokes system on Taylor-Hood elements: three stationary solvers and the unsteady cylinder.

| file | problem | solver | reaches |
|---|---|---|---|
| `solve_lid_driven_cavity_navier_stokes_2d.py` | lid-driven cavity | Newton-Krylov, block preconditioner | Re 400 |
| `solve_lid_driven_cavity_fas_2d.py` | lid-driven cavity | nonlinear multigrid (FAS) | Re 1000 |
| `solve_cylinder_schaefer_turek_2d.py` | Schäfer-Turek 2D-1 | Newton-Krylov, block preconditioner | Re 20 |
| `solve_cylinder_schaefer_turek_unsteady_2d.py` | Schäfer-Turek 2D-2 (2D-3), vortex shedding | TR-BDF2, Newton-Krylov or FAS per stage | Re 100 |
| `replay_cylinder_unsteady_2d.py` | draws a saved run again | | |
| `compare_cylinder_unsteady_solvers.py` | stage solvers side by side | | |
| `schaefer_turek.py` | the channel, its mesh, spaces and multigrids, shared | | |
| `solve_aneurysm_3d.py` | 3D fusiform aneurysm, reference for the PINNs | Newton-Krylov, block preconditioner, continuation | Re 100 |
| `aneurysm.py` | the aneurysm, its mesh, spaces and preconditioner, shared | | |

## Common setting

$$
\left\{
\begin{aligned}
(\mathbf u\cdot\nabla)\mathbf u-\nu\,\Delta\mathbf u+\nabla p&=0,\\
\nabla\cdot\mathbf u&=0,
\end{aligned}
\right.
\qquad \nu=1/\mathrm{Re}.
$$

**Weak form** (`NavierStokesWeakForm`). Find $(\mathbf u_h,p_h)\in V_h\times Q_h$ such that

$$
\big((\mathbf u_h\cdot\nabla)\mathbf u_h,\mathbf v\big)+a\big((\mathbf u_h,p_h),(\mathbf v,q)\big)=0\qquad\forall(\mathbf v,q),
$$

with the Stokes form

$$
a\big((\mathbf u,p),(\mathbf v,q)\big)=\nu\,(\nabla\mathbf u,\nabla\mathbf v)-(p,\nabla\cdot\mathbf v)-(\nabla\cdot\mathbf u,q).
$$

**Element**: $\mathbb Q_2/\mathbb Q_1$, inf-sup stable. The Jacobian (Oseen plus Stokes)
comes from automatic differentiation of this form, with the block structure

$$
J=\begin{pmatrix}A & B^{T}\\ B & 0\end{pmatrix},\qquad S=-BA^{-1}B^{T}.
$$

The viscosity is a leaf of the weak form: a continuation in Re compiles once.

---

## 1. Lid-driven cavity, Newton-Krylov

**Problem.**

$$
\left\{
\begin{aligned}
(\mathbf u\cdot\nabla)\mathbf u-\nu\,\Delta\mathbf u+\nabla p&=0 &&\text{in }\Omega=(0,1)^2,\\
\nabla\cdot\mathbf u&=0 &&\text{in }\Omega,\\
\mathbf u&=(1,0) &&\text{on the lid } y=1,\\
\mathbf u&=0 &&\text{on the other walls.}
\end{aligned}
\right.
$$

The pressure is defined up to a constant. Continuation in Re: 100 → 400.

**Method.**

* Newton; each step solved by FGMRES, preconditioned by
  $\begin{pmatrix}A & B^{T}\\ 0 & \hat S\end{pmatrix}^{-1}$, rebuilt at every iterate.
* $A^{-1}$: one V-cycle, multiplicative Schwarz smoother.
* $\hat S^{-1}$: LSC (default) or PCD (`--pcd`),

$$
\hat S^{-1}_{\text{LSC}}=-(BD^{-1}B^T)^{-1}BD^{-1}AD^{-1}B^T(BD^{-1}B^T)^{-1},
\qquad
\hat S^{-1}_{\text{PCD}}=-M_p^{-1}F_pA_p^{-1}.
$$

**Results** (Newton / FGMRES / time; gap to Ghia's $u(0.5,y)$):

| mesh, Schur | Re 100 | Re 400 | gap |
|---|---|---|---|
| 32², PCD | 6 / 182 / 12.2 s | 15 / 4 568 / 72.6 s | 4.0e-3 |
| 32², LSC | 4 / 89 / 6.8 s | 5 / 304 / 11.4 s | 4.0e-3 |
| 64², LSC | 4 / 110 / 13.1 s | 4 / 387 / 28.0 s | 2.9e-3 |

⚠ Re 1000 is not reached: FGMRES hits its cap at every Newton step.

---

## 2. Lid-driven cavity, nonlinear multigrid

**Problem.** The same cavity, continuation 100 → 1000.

**Method.** The Full Approximation Scheme: the cycle carries the solution, and each coarse
level solves

$$
F_H(u_H)=F_H(R\,u_h)+R\,\big(b_h-F_h(u_h)\big),
\qquad u_h\leftarrow u_h+P\,(u_H-R\,u_h).
$$

* Coarse levels rediscretised (FAS needs a nonlinear coarse residual).
* Smoother: Vanka on vertex stars, one block per pressure node with the velocity DOFs
  around it; $\omega=0.5$, then $0.3$ past Re 400.
* Coarsest level (16², 2 467 DOFs): Newton bordered by the gauge $\operatorname{mean}(p)=0$; each step a
  sparse LU with scimba-native (`MG(coarse="auto")` above 2 048 DOFs), a dense LU without it.
* Tolerance $\|F\|<10^{-6}$ on intermediate Re, $10^{-7}$ on the last.

**Results** (64², 37 507 DOFs, 3 levels, V(2,2)):

| Re | 100 | 400 | 600 | 800 | 1000 |
|---|---|---|---|---|---|
| cycles to $10^{-9}$ | 17 | 16 | 31 | 50 | 147 |
| gap to Ghia | 5.1e-3 | 2.9e-3 | | | 6.5e-3 |

Cycle counts do not grow with $h$. ⚠ Open: 0.93 per cycle at Re 1000, the coarse levels
being unstabilised at a cell Reynolds number near 60.

---

## 3. Flow past a cylinder, Schäfer-Turek 2D-1

**Problem.** Channel $(0,2.2)\times(0,0.41)$ minus the disk of radius $0.05$ centred at
$(0.2,0.2)$, $\nu=10^{-3}$:

$$
\left\{
\begin{aligned}
(\mathbf u\cdot\nabla)\mathbf u-\nu\,\Delta\mathbf u+\nabla p&=0,\quad \nabla\cdot\mathbf u=0 &&\text{in }\Omega,\\
\mathbf u&=\Big(\tfrac{4U_m\,y(H-y)}{H^2},\,0\Big),\quad U_m=0.3,\ H=0.41 &&\text{on the inflow } x=0,\\
\mathbf u&=0 &&\text{on the walls and the cylinder},\\
\nu\,\partial_n\mathbf u-p\,\mathbf n&=0 &&\text{on the outflow } x=2.2.
\end{aligned}
\right.
$$

With $\bar U=2U_m/3$ and $D=0.1$, $\mathrm{Re}=\bar UD/\nu=20$. Curved gmsh mesh (needs the `mesh` extra).

**Method.**

* The Newton-Krylov of case 1 with LSC. PCD is singular here: with an outflow the pressure
  has no free constant.
* Forces from the residual, with the cylinder left free:

$$
\mathbf F=-\sum_{i\in\Gamma_{\text{cyl}}}R_u(\mathbf u_h,p_h)_i,
\qquad C_D=\frac{2F_x}{\bar U^2D},\quad C_L=\frac{2F_y}{\bar U^2D}.
$$

**Results** (reference $C_D=5.57954$, $C_L=0.010619$, $\Delta p=0.117520$):

| DOFs | Newton / FGMRES | $C_D$ | $C_L$ | $\Delta p$ |
|---|---|---|---|---|
| 20 282 | 5 / 107 | 5.57929 | 0.00941 | 0.11837 |
| 79 948 | 5 / 115 | 5.57925 | 0.01053 | 0.11775 |

---

## 4. Unsteady flow past a cylinder, Schäfer-Turek 2D-2

**Problem.** The channel of case 3, inflow of maximum $U_m=1.5$ ($\bar U=1$), $\nu=\bar UD/\mathrm{Re}$
($10^{-3}$ at Re 100), ramped from rest by $\tfrac12(1-\cos\pi t)$ on $[0,1]$:

$$
\partial_t\mathbf u+(\mathbf u\cdot\nabla)\mathbf u-\nu\,\Delta\mathbf u+\nabla p=0,\qquad \nabla\cdot\mathbf u=0 .
$$

`--case 2d-3`: the inflow times $\sin(\pi t/8)$ on $[0,8]$, no ramp.

**Method.**

* Time: TR-BDF2 (`--tableau`), the pressure an algebraic component. A stage, $s=a_{ii}\Delta t$:

$$
\begin{pmatrix}M+s(\nu K+N(\mathbf U))&s\,B^T\\ s\,B&0\end{pmatrix}\begin{pmatrix}\mathbf U\\ P\end{pmatrix}=\begin{pmatrix}\mathbf f\\ 0\end{pmatrix}.
$$

  Velocity and pressure are second order; the SDIRK methods lose the pressure to order 1.
* Stage solver (`--solver newton`): Newton, FGMRES, block triangular, one velocity V-cycle (damped
  Jacobi, coarsest level smoothed) and the Schur complement of `--schur`:

$$
\hat S^{-1}_{\text{CC}}=-\Big(\tfrac1{s^2}A_p^{-1}+\tfrac{\nu}{s}M_p^{-1}\Big),\qquad
\hat S^{-1}_{\text{PCD}}=-\tfrac1s M_p^{-1}\big(\tfrac1sM_p+\nu A_p+N_p\big)A_p^{-1},\qquad \text{LSC},
$$

  with $A_p$ zero on the outflow. `--linearly-implicit`: one Newton step per stage.
* Each stage starts from an extrapolation in time of the velocity (`--guess`), and Newton keeps one
  linearisation for its steps (`--chord`).
* `--solver fas`: the nonlinear multigrid, Vanka stars applied all at once, $F$ evaluated once per smoothing and
  updated by the Jacobian between the sweeps; the patch inverses are kept over a chunk of steps (`--vanka`).
* Forces at every step by the unsteady residual, inertia included, the cylinder left free:

$$
\mathbf F=-\sum_{i\in\Gamma_{\text{cyl}}}\big(M\,\partial_t\mathbf u+A(\mathbf u,p)\big)_i .
$$

* One compiled program (chunks of a scan); Re and $\Delta t$ are leaves. The run stops with a message
  at the first step whose stage solve does not converge.

**Stage solvers** (developed shedding, 24 092 DOFs, 3 levels, $\|F\|\le10^{-6}\Delta t$; per time step of 2 stages:
Newton steps or cycles / FGMRES iterations / ms, quiet CPU):

| solver | $\Delta t=1/120$ | $\Delta t=1/480$ |
|---|---|---|
| Newton, Cahouet-Chabat (default) | 4 / 22.4 / 71.5 ms | 2 / 16.2 / 57.3 ms |
| the same, `--guess 3` | 2 / 21.9 / 65.9 ms | 2 / 17.9 / 60.0 ms |
| linearly implicit | 2 / 19.4 / 58.5 ms | |
| FAS V(4,4) | 4.3 cycles / 141 ms | 4.0 cycles / 123 ms |
| before the performance work: Newton | 4 / 28.0 / 130 ms | 4 / 17.6 / 103 ms |
| before: FAS V(1,1) | 6 cycles / 1090 ms | 4 cycles / 792 ms |

95 128 DOFs, $\Delta t=1/200$: 417 to 246 ms per step (FGMRES 20.0 to 21.6); Re 400: 718 to 409 ms (47 to 44), 343 ms
(34) with `--guess 3`. Memory 0.8 GB (Newton) and 1.35 GB (FAS, 2.0 before) at 24 092 DOFs. Details and what does
not pay (float32 cycles): solvers NOTES.

**Results** (2D-2, Re 100, TR-BDF2, default solver, from rest to $t=8$, values over the last 1.5; CPU shared
with other jobs):

| mesh, $\Delta t$ | max $C_D$ | max $C_L$ | St | $\Delta p(t_0+\tfrac1{2f})$ | ms per step, total |
|---|---|---|---|---|---|
| 24 092 DOFs, 1/120 | 3.2221 | 0.9820 | 0.3012 | 2.5071 | 181 ms, 190 s |
| 24 092 DOFs, 1/200 | 3.2220 | 0.9821 | 0.3015 | 2.5070 | 131 ms, 223 s |
| 95 128 DOFs, 1/200 | 3.2256 | 0.9854 | 0.3018 | 2.4914 | 458 ms, 752 s |
| Schäfer and Turek 1996 (intervals) | 3.22-3.24 | 0.99-1.01 | 0.295-0.305 | 2.46-2.50 | |
| FEATFLOW, level 6, 1/1600 | 3.2274 | 0.9866 | 0.30184 | 2.4852 | |

On the finer mesh the values are 0.06 %, 0.1 %, 0.01 % and 0.25 % from FEATFLOW's; the minima are 3.1625 and
-1.0199 (FEATFLOW 3.1643 and -1.0213). Peak memory 1.0 GB and 2.4 GB.

2D-3 (24 092 DOFs, $\Delta t=1/120$, 109 s): max $C_D$ 2.9482 at $t=3.933$, max $C_L$ 0.4754 at $t=5.700$,
$\Delta p(8)=-0.1111$. FEATFLOW level 6: 2.9438 at 3.937, 0.4775 at 5.693, $-0.1115$.

Sources, read on 2026-11-25. 2D-1: the FEATFLOW page (5.57953523384, 0.010618948146, 0.11752016697, spectral). 2D-2:
FEATFLOW's official series of 2014 (`20141124_dfg_bench2_official.zip`, with the higher-order line integration),
analysed with the script's own functions; $\Delta p$ there is 2.4852 at $t_0+1/(2f)$ and 2.4829 at the maximum of
$C_L$. (The table of the page itself is older: 3.2200, 0.9859, 0.30188 at level 6.) 2D-3: the table of the FEATFLOW
page (old line integration, $C_D$ still growing with the level) and the sign of $\Delta p$ from its series. The
1996 intervals of 2D-2 are those tabulated in arXiv:1902.06168 from Schäfer and Turek 1996. Not verified: the 1996
paper itself (its copy at TU Dortmund is gone), hence its 2D-3 intervals, and the values of John (2004), not used.

**Other Reynolds numbers.** `--re` sets $\nu$ (printed), `--re-start R0 --re-ramp T` brings the viscosity
from its value at $R_0$ to the one at Re over $[0,T]$. Above Re $\approx$ 200 the real flow is
three-dimensional, and Q2/Q1 without stabilisation needs a fine mesh at the cylinder.

Tried (default solver): Re 20 (24 092 DOFs, $t=5$): steady, $C_D$ 5.5769, $C_L$ 0.0107 (2D-1: 5.5795, 0.0106), 61 ms
per step. Re 200 (24 092 DOFs, $\Delta t=1/200$, $t=6$): shedding, St 0.319, 144 ms per step. Re 400 (95 128 DOFs,
$\Delta t=1/250$, $t=3$, still transient): with the Jacobi weight 0.5 FGMRES grows with the wake, 78 iterations per step in
the mean and 727 at the worst; with the l1 weights (`--smoother l1_jacobi`, chosen by `auto` above Re 200), 30 and
49, and the same forces (max $C_D$ 3.4798 and 3.4799). At Re 100 the l1 weights cost more (38 against 29 iterations per
step). Re 2000 on 3 964 DOFs with $\Delta t=0.1$: the run stops at step 4 with its message. `--re 400 --re-start 50` on
24 092 DOFs, $\Delta t=1/120$, weight 0.5, ran to $t=3$ (up to 240 FGMRES iterations per step). Re 400 to $t=8$ (95 128
DOFs, $\Delta t=1/250$, `--guess 3`, 2026-11-25): 369 ms per step, 25 to 34 FGMRES per step, $C_D$ in [2.873, 3.439], $C_L$ in
[-2.868, 2.800] over the last 1.5, St 0.344 (no reference known here; the mesh is too coarse for a converged wake).

**By hand.** `--times t1,t2,...` chooses the stored snapshots and `--fields vorticity,speed,pressure` what is
drawn; the history goes to `--output` (`.npz`), which `replay_cylinder_unsteady_2d.py` draws again
(`--movie flow.gif`) and from which a run restarts (`--restart`).
`compare_cylinder_unsteady_solvers.py --restart cylinder_unsteady.npz --solvers pcd,lsc,fas` runs the same
steps with several solvers: table, JSON and bars.

### Where we stopped (2026-11-25)

Done: the runs above, the solver table (one mesh, two $\Delta t$), the replay and comparison scripts, the unit tests
(`test_time_discrete_multi_space.py`), the orders in time (`benchmarks/slow_tests`, `time_discrete_multi_space.py`).
Not verified: the mesh and the time needed for a converged wake at Re 400 and above; the stage solvers compared on
one mesh (the default one ran on two); GPU; the torch backend (importing it fails on `double_backend` itself, in
`utils/padded_batch.py`, before any of this code). Not done: a benchopt dataset for the unsteady case (its objective is
the stationary one; the comparison script plays that part).

---

## 5. Stationary flow in a 3D fusiform aneurysm

`solve_aneurysm_3d.py` (with `aneurysm.py`)

**Problem.** A straight vessel along $z$ with a Gaussian bulge, $0<z<12$, $|(x,y)-c(z)|<R(z)$:

$$
R(z)=r_0\Big(1+\beta\,e^{-\left(\frac{z-z_c}{\lambda w}\right)^2}\Big),\qquad r_0=1,\ \beta=0.6,\ z_c=5,\ w=1.25,
$$

$\lambda$ the stretch of the bulge (`--stretch`, 1 by default: the stretch widens the bulge and keeps the tube
length, the inlet and the outlet), $c(z)=(\text{offset}\,\beta r_0 e^{-(\dots)^2},0)$ an optional lateral offset
(`--offset`, 0). Poiseuille inflow $\mathbf u=2\bar U(1-r^2)\mathbf e_z$, $\bar U=1$, at $z=0$, no-slip wall,
do-nothing outflow at $z=12$; $\mathrm{Re}=\bar U D/\nu=2/\nu=100$. The geometry is
`FusiformAneurysm3D` (`domains/meshless_domains/domains_3d.py`), the same object for the mesh and for the
meshless domain of the PINNs.

**Method.**

* Mesh: `macro_mesh_ogrid_tube`, 5 O-grid blocks per segment along $z$ (6 segments), the section scaled by
  $R(z)$, geometry of degree 4 (volume error $6.5\cdot10^{-4}$; $1.2\cdot10^{-2}$ at degree 2, the quadratic
  quarter circles), nested refinements by `mesh_hierarchy` (3 levels).
* Taylor-Hood $Q_2/Q_1$, Newton-Krylov with FGMRES and the block-triangular preconditioner of case 3: one
  V-cycle on the vector Laplacian, LSC on the Schur complement; continuation Re 50, 100.
* The velocity smoother is multiplicative Schwarz on the cell closures (one patch per cell). The default face
  patches (two cells) give the same iterations with twice the memory: 3.1 against 1.45 GB at 13 708 DOFs,
  6.3 GB at 27 124, the patches being rebuilt inside the traced Newton step.
* Output (`--output`): the DOFs and options (`aneurysm.load_reference` rebuilds the spaces, then
  `vessel.evaluate(points)` anywhere), 20 000 validation points with $(u,v,w,p)$, the fields on the plane
  $y=0$ (`midplane_points`, `midplane_values`, for the PINN figures) and full-density slices
  $z=\text{const}$ (23 planes, step 0.1, `plane_points`); the PINNs draw their measurements from the slices
  with `noisy_subset` (`pinns/stationary_pdes/elliptic_systems/navier_stokes_3d_aneurysm.py`).

**Results** (CPU, 12 cores, 2026-11-29, Re 100):

| mesh | DOFs | Re 50: Newton / FGMRES | Re 100: Newton / FGMRES | solve | peak memory |
|---|---|---|---|---|---|
| 6 segments, 2 levels (240 cells) | 7 000 | 6 / 155 | 3 / 115 | 11 s | 0.8 GB |
| 6 segments, 3 levels (1920 cells, default) | 51 764 | 5 / 193 | 3 / 156 | 85 s | 4.5 GB |
| 8 segments, 3 levels (2560 cells) | 68 652 | 5 / 183 | 3 / 149 | 103 s | 7.3 GB |

Times include compilation. The 2-level solution differs from the default one by $1.6\cdot10^{-2}$ (velocity,
relative $L^2$ on the validation points) and $1.5\cdot10^{-2}$ (pressure); with the $h^3$ rate of $Q_2$ the
default reference is accurate to a few $10^{-3}$ on the velocity. Upstream of the bulge ($z=1$) the axial
velocity is the Poiseuille profile to $1.0\cdot10^{-3}$ of its maximum. The flow separates in the bulge: a ring
vortex, $u_z<0$ near the wall for $4.1<z<5.45$ (minimum $-0.012$) on the plane $y=0$.
With the bulge stretched by 30 % (`--stretch 1.3`, same mesh): Newton 5 / 4, FGMRES 189 / 158, 94 s, 4.5 GB; a
weaker vortex ($u_z<0$ for $3.95<z<5.4$, minimum $-0.005$).

---

## See also

* `../stokes/`: the linear case, same element and preconditioners.
* `../../time_dependent/`: the other time-dependent problems.
* `benchmarks/benchmarks_jax/navier_stokes_preconditioners`: Schur approximations and
  smoothers compared (benchopt).
