# Stationary Navier-Stokes, PINNs

Incompressible stationary flows: two lid-driven cavities, a channel with a cylinder, a heated cavity (Boussinesq) and a 3D aneurysm reconstructed from wall and slice data, then transferred to a stretched aneurysm.

| file | flow | conditions | network |
|---|---|---|---|
| `navier_stokes_2d_NS2d-C.py` | lid-driven cavity, $Re=100$ (PINNacle NS2d-C) | weak, $p(0,0)=0$ by a data term | one MLP, $(u,v,p)$ |
| `navier_stokes_2d_lid_driven.py` | lid-driven cavity, regularised lid, $\nu=5\cdot10^{-4}$ | hard | one MLP or two |
| `navier_stokes_2d_cylinder.py` | channel with a cylinder, $\nu=2\cdot10^{-3}$ | hard | one MLP or two |
| `navier_stokes_2d_square.py` | differentially heated cavity | hard on $\mathbf u$ and $T$, weak $\partial_nT=0$ | one, three or four MLPs |
| `navier_stokes_3d_aneurysm.py` | 3D fusiform aneurysm, $Re=100$, WS-PINN | weak no-slip on the wall, slice data, no inlet or outlet condition | one MLP $5\times16$, $(u,v,w,p)$ |
| `navier_stokes_3d_aneurysm_transfer.py` | the same, transferred to a stretched bulge | as above | the same, full weights or PiSSA / LoRA adapters |
| `aneurysm_pinn.py` | reference reading, network, models, stages and errors of the aneurysm PINNs | | |

## Common setting

$$
(\mathbf u\cdot\nabla)\mathbf u-\nu\Delta\mathbf u+\nabla p=\mathbf f,\qquad \nabla\cdot\mathbf u=0 .
$$

The loss is the weighted sum of mean squared residuals at collocation points, one weight per component (`weights={"interior": [1.0, 1.0, 10.0]}` weights momentum and divergence separately). *Hard* conditions are built into the ansatz by a post-processing of the network output, so that their boundary terms disappear. All files train with ENG, the `Projector` default.

Except NS2d-C, the files use `NavierStokesND` (or `NavierStokesThermalND`), and `MODE` selects the layout: `"vec"` (one network for all fields), `"field_scalar"` (one network for $\mathbf u$, one per scalar field) or, for the heated cavity, `"scalar"` (one per component).

---

## 1. Lid-driven cavity, PINNacle NS2d-C

`navier_stokes_2d_NS2d-C.py`

**Problem.** $(0,1)^2$, $\nu=1/Re=10^{-2}$, $\mathbf u=(4x(1-x),0)$ on the lid, no-slip on the other walls; the pressure is fixed by $p(0,0)=0$. Problem 11 of the PINNacle benchmark (Hao et al., 2023, appendix B1).

**Method.** MLP $[18,20,20,18]$ with output $(u,v,p)$; residual written in the file; Dirichlet on $(u,v)$ weak; $p(0,0)=0$ as a one-point data residual; 200 ENG epochs.

**Results.** None recorded; the three fields are plotted.

---

## 2. Lid-driven cavity, all conditions hard

`navier_stokes_2d_lid_driven.py`

**Problem.** $(0,1)^2$, $\nu=5\cdot10^{-4}$, lid $\mathbf u=(\sin^2(\pi x),0)$, no-slip elsewhere. The regularised lid vanishes at the top corners, which removes the corner singularity of $u=1$.

**Method.** With $\varphi=x(1-x)y(1-y)$, $u=\varphi\,N_u+y\sin^2(\pi x)$, $v=\varphi\,N_v$, $p$ free: no boundary residual at all. `MODE="vec"`, MLP $[16]\times4$, 7000 points, 500 epochs.

**Results.** None recorded; streamlines, vorticity and pressure are plotted.

---

## 3. Flow around a cylinder

`navier_stokes_2d_cylinder.py`

**Problem.** Channel $(0,2.2)\times(0,0.41)$, cylinder of radius $0.05$ centred at $(0.2,0.2)$, $\nu=2\cdot10^{-3}$; parabolic inflow $u=4u_0\,y(H-y)/H^2$, $u_0=0.3$; no-slip on the walls and the cylinder; $p=0$ at the outlet. Setting of arXiv:2402.03153.

**Method.**

* No-slip by multiplication by $(r-r_c)\,y\,(H-y)\,x$, inflow profile added, $p$ multiplied by $(L-x)$.
* The momentum and divergence residuals are scaled by $r-r_c$, $r$ the distance to the cylinder centre, as in the torch version; weights $[1,1,10]$.
* `MODE="field_scalar"`: MLP $[14]\times4$ for $\mathbf u$, $[12,12]$ for $p$; 7000 points, 500 epochs.

**Results.** None recorded; $u$, $v$, $p$ are plotted with contours.

---

## 4. Differentially heated cavity (Boussinesq)

`navier_stokes_2d_square.py`

**Problem.** $(-1,1)^2$, $\nu=\kappa=0.01$, $\alpha=0.1$, $T_{\text{ref}}=0$, $\mathbf g=(0,-9.81)$:

$$
(\mathbf u\cdot\nabla)\mathbf u-\nu\Delta\mathbf u+\nabla p=\alpha(T-T_{\text{ref}})\,\mathbf g,\qquad
\nabla\cdot\mathbf u=0,\qquad
\mathbf u\cdot\nabla T-\kappa\Delta T=0 ,
$$

with $\mathbf u=0$ on all walls, $T=1$ on the west wall, $T=-1$ on the east wall, $\partial_nT=0$ on south and north.

**Method.**

* $\mathbf u=\varphi\,N_{\mathbf u}$ with $\varphi=(1-x^2)(1-y^2)$, $T=(1-x^2)\,N_T-x$; the adiabatic walls are a weak residual (weight 20).
* `MODE="vec"`: MLP $[20,20,20]$ with output $(u,v,p,T)$; 5000 interior and 3000 boundary points, 100 epochs.

**Results.** None recorded; the four fields are plotted.

---

## 5. 3D fusiform aneurysm from wall and slice data (WS-PINN)

`navier_stokes_3d_aneurysm.py` (with `aneurysm_pinn.py`)

**Problem.** The vessel of `fem/solve/classical_approach/navier_stokes/` (case 5): $0<z<12$,
$|(x,y)|<R(z)=1+0.6\,e^{-((z-5)/(1.25\lambda))^2}$, $\lambda=1$, stationary Navier-Stokes with $\nu=0.02$
($Re=100$, a ring vortex in the bulge). The PINN is given neither the inflow nor the outflow: only

$$
\mathbf u=0\ \text{on the wall},\qquad \mathbf u(\mathbf x_i)=\mathbf u_i^{\text{obs}}\ \text{on slices } z=\text{const},
$$

the setting of a phase-contrast MRI. The measurements are the FEM reference (`--reference`, written by
`solve_aneurysm_3d.py`) on 23 planes $z=0.5,\dots,11.5$ (in-plane step 0.1, 9 211 points), a share
`--fraction` of each plane, Gaussian noise `--noise` relative to the peak speed (`noisy_subset`).

**Method.**

* One MLP $5\times16$ tanh $\mathbf x\mapsto(u,v,w,p)$, 1 220 parameters, its input mapped from the bounding box onto
  $[-1,1]^3$ (`embedding="box"`).
* Stage 1, data only: `Projector` (ENG) on `CollocComponentsDataResidual` (the velocity of the network).
* Stage 2, physics: `NavierStokesND` with `bc_residuals={"wall": VelocityDirichletResidual(...)}` (no other
  boundary term), plus the data; weights 1 (momentum, data), `--continuity-weight` (1), 10 (wall).
* Per epoch: 2 000 interior, 1 000 wall and 2 000 data points, redrawn.
* Errors: relative $L^2$ of the velocity on the reference's 20 000 validation points, and on the bulge
  $3<z<7$; pressure up to its mean (no outlet condition fixes its constant).

**Results** (reference `aneurysm_s6_l3.npz`, 51 764 DOFs; 300 + 1 000 ENG epochs; relative $L^2$; CPU, 12 cores,
2026-11-29; peak memory 0.64 GB):

| measurements | stage | epochs | time | velocity | bulge | pressure |
|---|---|---|---|---|---|---|
| 100 %, no noise (9 211 points) | data only | 300 | 16.7 s | 3.9e-3 | 6.6e-3 | 0.98 |
| | data + physics | 1 000 | 250 s | 2.7e-3 | 4.4e-3 | 5.3e-3 |
| 20 %, noise 15 % (1 836 points) | data only | 300 | 17.0 s | 0.62 | 0.59 | 1.3 |
| | data + physics | 1 000 | 246 s | 7.1e-2 | 7.6e-2 | 6.9e-2 |

Dense clean slices (0.5 apart) give the velocity to 0.4 % by themselves; the physics gains a factor 1.4 on it and
is the only source of the pressure. With 20 % of the points and 15 % noise (a standard deviation of 0.3 per
component, 52 % of the velocity in relative $L^2$) the data-only fit follows the noise; momentum, continuity and
the wall bring the velocity to 7 %. The other slice shares and noise levels are options (`--fraction 0.6`,
`--noise 0.05`...).

---

## 6. Transfer to a stretched aneurysm

`navier_stokes_3d_aneurysm_transfer.py`

**Problem.** The WS-PINN of case 5 (the source, $\lambda=1$) is moved to the bulge stretched by $\lambda=1.3$
(same tube length, inlet and outlet; a longer bulge and a weaker vortex), with a new FEM reference
(`solve_aneurysm_3d.py --stretch 1.3`) and its slices.

**Method.** Three `Projector` (ENG) stages on the target:

1. boundary warm-up: no-slip on the new wall and the old slices (all inside the larger vessel);
2. the new slices, with the wall;
3. physics: the WS-PINN of case 5 on the target.

Variants: `full` (every weight), `pissa` and `lora` (rank 4 adapters on every layer, `fine_tune`, base weights
frozen, ENG damped by `second_order_options("ENG")`), `scratch` (case 5 on the target from a new network).

**Results** (stretch 1.3, reference `aneurysm_stretch13_s6_l3.npz`; 100 % of the slices, no noise; source: the
network of case 5, velocity $2.7\cdot10^{-3}$ on its own geometry and $7.3\cdot10^{-2}$ on the target before any
transfer; 100 + 100 + 300 ENG epochs; times include compilation; CPU, 12 cores, 2026-11-29, peak memory 1.1 GB):

| variant | trainable | stage | time | velocity | bulge | pressure |
|---|---|---|---|---|---|---|
| full weights | 1 220 | new wall + old slices | 9.2 s | 5.9e-2 | 8.5e-2 | 0.53 |
| | | new wall + new slices | 8.8 s | 3.0e-3 | 4.7e-3 | 0.36 |
| | | physics | 80.3 s | 2.16e-3 | 3.19e-3 | 4.1e-3 |
| PiSSA, rank 4 | 649 | new wall + old slices | 4.7 s | 5.5e-2 | 7.7e-2 | 0.17 |
| | | new wall + new slices | 4.3 s | 3.4e-3 | 4.8e-3 | 0.14 |
| | | physics | 49.2 s | 2.23e-3 | 3.29e-3 | 3.9e-3 |
| LoRA, rank 4 | 649 | new wall + old slices | 4.7 s | 5.2e-2 | 7.2e-2 | 0.17 |
| | | new wall + new slices | 4.7 s | 3.6e-3 | 5.3e-3 | 0.19 |
| | | physics | 50.1 s | 2.26e-3 | 3.32e-3 | 3.8e-3 |
| from scratch (case 5 on the target) | 1 220 | 300 + 1 000 epochs | 266.9 s | 2.15e-3 | 3.16e-3 | 4.0e-3 |

All three transfers reach the accuracy of the training from scratch, in 98 s (full weights) and 58-60 s
(adapters) against 267 s; an ENG step costs about the square of the trainable count (the first layer, 3 inputs,
gets a rank 3 adapter). With clean dense slices the measurements fix the velocity after stage 2; the physics stage
brings the pressure. Sparse or noisy slices (`--fraction`, `--noise`), other ranks (`--rank`) and other stretches
(a new reference) are options.

---

## See also

* `../../time_dependent_pdes/parabolic_systems/navier_stokes_2d.py`: the unsteady flow around a cylinder.
* `fem/solve/classical_approach/navier_stokes/`, `dg/classical_approach/navier_stokes/`: the lid-driven cavity by FEM and DG.
