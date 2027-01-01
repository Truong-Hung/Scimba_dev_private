# Lagrangian PINNs (density flows)

Transport problems solved by learning the backward characteristic map instead of the solution: the density is then the initial density pulled back along that map. The time interval can be split into several flows, trained one after the other.

| file | problem | flows | compared with |
|---|---|---|---|
| `lagrangian_pinn_transport_multiflows.py` | single-vortex deformation, $(0,1)^2$ | 1 against 2 | each other (level set) |
| `lagrangian_pinn_transport_multiflows_rotating_transport.py` | rigid rotation, unit disk | 2 | exact solution, classical PINN |
| `lagrangian_pinn_diffusion_multiflow.py` | rotation with diffusion, unit disk | 1 | |
| `lagrangian_pinn_linear_vlasov.py` | Vlasov 1D1V, given field $\sin x$ | 4 (benchmark 1, 2, 4) | backward characteristics |
| `lagrangian_pinn_linear_vlasov_2d2v.py` | Vlasov 2D2V, given field | 8 | backward characteristics |
| `lagrangian_pinn_linear_vlasov_2d2v_postprocess.py` | post-processing of the previous one | | backward characteristics |

## Common setting

**Problem.** A density $\rho$ transported by a divergence-free field $\mathbf a$:

$$
\partial_t\rho+\mathbf a\cdot\nabla\rho=0,\qquad \rho(0,\cdot)=\rho_0 .
$$

**Lagrangian formulation.** Let $\Phi(t,\mathbf x)$ be the foot at time 0 of the characteristic through $\mathbf x$ at time $t$. It solves a transport equation of its own, and gives the density by a change of variables:

$$
\partial_t\Phi+(\mathbf a\cdot\nabla)\Phi=0,\quad \Phi(0,\mathbf x)=\mathbf x,
\qquad
\rho(t,\mathbf x)=\rho_0\big(\Phi(t,\mathbf x)\big)\,\big|\det\nabla_{\mathbf x}\Phi(t,\mathbf x)\big| .
$$

The network represents $\Phi$ (`DensityFlowApproximationSpace`), and the loss is either the residual of the equation on $\Phi$ (`type_loss="flow"`, the default except for diffusion) or the residual of the equation on $\rho$ (`type_loss="density"`). With the flow loss, $\Phi$ does not depend on $\rho_0$: one training serves every initial density.

**Several flows.** $[0,T]$ is split into intervals $[t_k,t_{k+1}]$, each with its own network $\Phi_k$, with $\Phi_k(t_k,\mathbf x)=\mathbf x$. For $t\in[t_k,t_{k+1}]$,

$$
\Phi(t,\cdot)=\Phi_0(t_1,\cdot)\circ\cdots\circ\Phi_{k-1}(t_k,\cdot)\circ\Phi_k(t,\cdot).
$$

The flows are trained in order, the previous ones frozen (`space.idx_current_flow = k`); `inference_mode` then picks the flow from $t$.

**Networks.** `type_net="MLP"`: an MLP on $(\mathbf x,t)$, optionally a perturbation of the identity $\Phi=\mathbf x+h\,N_\theta$ (`add_id=True`). `type_net="invertible"`: an invertible network (`DensityFlowInvertibleApproximationSpace`), coupling layers or, for Vlasov, a periodic symplectic network. All files train with ENG.

---

## 1. Single-vortex deformation, one flow against two

`lagrangian_pinn_transport_multiflows.py`

**Problem.** $(0,1)^2$, $T=8$, the deformation field reversed at $T/2$, so that the solution at $T$ is the initial one:

$$
\mathbf a(t,\mathbf x)=\cos(\pi t/T)\,\big(-\sin^2(\pi x)\sin(2\pi y),\ \sin^2(\pi y)\sin(2\pi x)\big).
$$

$\rho_0=|\mathbf x-(0.5,0.75)|^2-0.15^2$ is a level-set function: its zero level is a circle stretched into a thin filament, then brought back.

**Method.** Flow loss, MLP with sine activation, $\Phi=N_\theta$ (`add_id=False`); weights 0.3 (PDE) and 10 (initial condition); ENG with strong-Wolfe line search and Cholesky. One flow on $[0,8]$ (MLP $[16]\times4$, 800 epochs) against two flows on $[0,4]$ and $[4,8]$ (MLP $[20]\times4$, 400 epochs each).

**Results.** None recorded; the zero level set of both runs is plotted at $T/2$, $3T/4$ and $T$, and the range of the intermediate map is printed (outside $(0,1)^2$, the earlier flow is evaluated out of its training domain).

---

## 2. Rigid rotation, flow PINN against classical PINN

`lagrangian_pinn_transport_multiflows_rotating_transport.py`

**Problem.** Unit disk, $\mathbf a=2\pi(-y,x)$, $T=1$ (one turn); exact solution $\rho(t,\mathbf x)=\rho_0(R_{-2\pi t}\mathbf x)$. Three initial densities: a Gaussian centred at $(0.3,0)$ ($\sigma=0.08$), a cross, and a cone with a slotted cylinder (the Zalesak test).

**Method.**

* Lagrangian PINN: 2 flows on $[0,0.5]$ and $[0.5,1]$, MLP $[14]\times5$, flow loss, 100 epochs per flow. Trained once, then reused for the three densities by swapping `space.initial_density`.
* Classical PINN for each density: MLP $[20]\times4$ on $(\mathbf x,t)$ with the residual $\partial_t\rho+\mathbf a\cdot\nabla\rho$, 100 epochs.

**Results.** None recorded; for each density, both solutions and their errors to the exact solution are plotted.

⚠ Evaluate the last snapshot of the training loop: in an earlier one, the later flows are still random, and a compactly supported density (cross, slotted cylinder) gives an exact 0 after their time.

---

## 3. Rotation with diffusion

`lagrangian_pinn_diffusion_multiflow.py`

**Problem.** Unit disk, $\mathbf a=2\pi(-y,x)$, $D=0.08$, $T=0.2$, $\rho_0$ the Gaussian of section 2:

$$
\partial_t\rho+\mathbf a\cdot\nabla\rho-D\Delta\rho=0 .
$$

**Method.** One flow, MLP $[16]\times4$, `type_loss="density"`: the residual above on $\rho=\rho_0(\Phi)\,|\det\nabla\Phi|$; weights 1 and 8, 120 epochs. The flow loss is also coded: diffusion then enters as the extra velocity $-D\nabla\log\rho$.

**Results.** None recorded; the density and the components of the flow are plotted.

---

## 4. Vlasov 1D1V in a given field

`lagrangian_pinn_linear_vlasov.py`

**Problem.** Phase space $(x,v)\in[0,2\pi)\times(-6,6)$, periodic in $x$, $T=4.5$:

$$
\partial_tf+v\,\partial_xf+\sin x\,\partial_vf=0,\qquad f_0(x,v)=\frac1{\sqrt{2\pi}}e^{-v^2/2}.
$$

**Method.**

* Flow loss, $\Phi=\mathbf x+h\,N_\theta$; MLP with a periodic embedding of $x$, or `PeriodicGSymplecticNet` (`type_net="invertible"`); weights 0.3 and 5, `matrix_regularization=1e-7`.
* Reference: each grid point is traced back to $t=0$ by RK4 on the characteristics $\dot x=v$, $\dot v=\sin x$ (called SL in the file).
* Single run: 4 flows, MLP $[12]\times5$, $h=1$, 200 epochs per flow; figures in `fig/`.
* Benchmark (`bench=True`, on by default): MLP and symplectic networks with 1, 2 and 4 flows; $L^2$, $L^\infty$ and relative errors, mass and energy drift and training time, written to `benchmark_vlasov/` (in the working directory) as CSV and PDF.
* `compare=True` adds a comparison with the reference at three resolutions, in accuracy and time.

**Results.** None recorded in the file; the benchmark prints its summary table.

---

## 5. Vlasov 2D2V in a given field

`lagrangian_pinn_linear_vlasov_2d2v.py`, `lagrangian_pinn_linear_vlasov_2d2v_postprocess.py`

**Problem.** $(x_1,x_2,v_1,v_2)\in[0,2\pi)^2\times(-6,6)^2$, periodic in $x$, $T=4.5$, $f_0$ the 2D Maxwellian:

$$
\partial_tf+\mathbf v\cdot\nabla_{\mathbf x}f+\mathbf E\cdot\nabla_{\mathbf v}f=0,\qquad \mathbf E=(\sin x_1,\sin x_2).
$$

**Method.** 8 flows, MLP $[20]\times3$ with periodic embedding of $(x_1,x_2)$, $\Phi=\mathbf x+0.05\,N_\theta$, flow loss, 10 000 points, 500 epochs per flow. The trained space is pickled to `models/model.pkl`, next to the script. The post-processing script reloads it and plots the density, the reference and the error at $T$ on the plane $(x_1,v_1)$ (with $x_2=\pi$, $v_2=0$) or $(x_1,x_2)$.

**Results.** None recorded; the figures are written to `fig/`.
