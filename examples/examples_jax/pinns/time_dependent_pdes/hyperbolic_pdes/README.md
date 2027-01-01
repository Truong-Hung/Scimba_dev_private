# Hyperbolic PDEs, PINNs

Linear transport with a space-time PINN whose output is non-negative by construction, and scalar conservation laws with shocks, solved by shock fitting (one network per side of the shock, one for its position).

| file | problem | conditions (BC, IC) | network |
|---|---|---|---|
| `transport_2d.py` | Gaussian pulse, $(0,1)^2$ | weak, weak | MLP, $\mathrm{ReLU}^4$ output |
| `burgers_riemann_shock_fitting_1d.py` | Burgers, Riemann problem, one shock | weak, weak | 3 MLPs (NDNN) |
| `concave_flux_shock_rarefaction_1d.py` | $f(u)=4u(2-u)$, one shock, one rarefaction | weak, weak | 3 MLPs (NDNN) |
| `burgers_shock_formation_1d.py` | Burgers, one shock at $t=0$, one formed from smooth data, their merger | weak, weak | 5 MLPs (NDNN, 2 lines) |

---

## 1. Transport of a Gaussian pulse

`transport_2d.py`

**Problem.** $\Omega=(0,1)^2$, $t\in(0,0.5)$, $\mathbf v=(0.9,0.6)$, Dirichlet data from the exact solution on the whole boundary:

$$
\partial_t\rho+\mathbf v\cdot\nabla\rho=0,\qquad
\rho(t,\mathbf x)=\exp\Big(-\frac{|\mathbf x-\mathbf x_0-\mathbf vt|^2}{2\sigma^2}\Big),\quad \mathbf x_0=(0.3,0.3),\ \sigma=0.08 .
$$

**Method.**

* `AdvectionND`, boundary and initial conditions weak.
* MLP $[16]\times3$ (tanh) with output activation $\mathrm{ReLU}(x)^4$: the approximation is non-negative everywhere, like the exact density.
* 2500 interior, 2000 boundary and 2000 initial points, 100 ENG epochs.

**Results.** None recorded; the solution is plotted against the exact one.

---

## 2. Shock fitting (NDNN): the method

Both shock examples use the non-diffusive neural network (NDNN) method of Lorin and Novruzi (J. Comput. Phys. 513, 2024), in the "modified" form of Pascal, Duvigneau and Monasse (Inria research report RR-9605, 2025, [hal-05405130](https://inria.hal.science/hal-05405130/)). Three networks are trained together: $N_-(t,x)$ left of the shock, $N_+(t,x)$ right of it, and $s(t)$ for the shock position. Each collocation point goes to the network of its side of $s(t)$, and the Rankine-Hugoniot condition ties them together:

$$
s'(t)\,\big[N_+-N_-\big](t,s(t))=\big[f(N_+)-f(N_-)\big](t,s(t)).
$$

The solution stays sharp across the shock. The method is in the library, for $K$ shock lines ($K+1$ networks in the cells):

* `ShockFittingApproximationSpace` (`approximation_spaces/shock_fitting_approximation_spaces.py`): an `ApproximationSpace` with the state networks and the shock networks. Its first variable is the composite solution $u=\chi N_-+(1-\chi)N_+$, $\chi=H(s(t)-x)$, so the existing `ProjectionResidual` and `DirichletResidual` apply to $u$ unchanged. A shock network sees $t$ only, and $s(T_0)=s_0$ is imposed exactly (`s0=None` leaves it free).
* `ShockFittingResidual` (`physical_models/temporal_pde/shock_fitting.py`): the PDE residual of the network of each cell, the RH residual of each line, evaluated at $x=s(t)$ by `ParamFunction` substitution (`<< {"x": s}`), and optional attraction terms (section 5).
* `ShockFittingConservationLaw1D`: the physical model. The flux comes from an `AbstractConservativePDE`, the conservation law the finite-volume schemes use; `ConservationLawPDE(flux)` wraps a pointwise flux.

---

## 3. Riemann problem for Burgers

`burgers_riemann_shock_fitting_1d.py`

**Problem.** $\partial_t u+\partial_x(u^2/2)=0$, $\Omega=(-1,1)$, $t\in(0,1)$, $u_0=1$ for $x<0$ and $0$ otherwise. The shock moves at speed $1/2$.

**Method.** Section 2. MLPs $[10]$, $[10]$, $[5]$ (98 parameters), 400 interior, 100 boundary and 200 initial points, 300 ENG epochs.

**Results.** About 1 s of training on a laptop CPU. Final loss 2.9e-11, $\max_t|s-s_{\rm exact}|=2.6\times10^{-7}$.

---

## 4. One shock, one rarefaction, concave flux

`concave_flux_shock_rarefaction_1d.py`

**Problem.** Experiment 1 of Lorin and Novruzi. $f(u)=4u(2-u)$, $\Omega=(-4,3)$, $T=0.75$, $u=1,\ 0.5,\ 1.5$ on $x<-2$, $-2<x<0$, $x>0$ at $t=0$. A rarefaction leaves $x=-2$. The shock at $x=0$ is at rest until the rarefaction reaches it at $t=0.5$, then $s(t)=4\sqrt{2t}-4t-2$. Dirichlet data from the exact solution.

**Method.** Section 2. MLPs $[20]\times2$ for all three networks (1483 parameters), 2000 interior, 200 boundary and 500 initial points. The computation starts at $T_0=0.1$ from the exact solution, which removes the singularity of the fan at $(0,-2)$ (the "shifted domain" of RR-9605). The last layers of $N_\pm$ are scaled by 0.1 at initialisation, so both start close to 0. Training: 100 Adam epochs (learning rate 2e-3), then 500 ENG epochs.

**Results.** About 33 s on a laptop CPU. Final loss 2.6e-7, $\max_t|s-s_{\rm exact}|=7.4\times10^{-5}$, MSE 5.7e-8 on a $131\times701$ grid, leaving out points within 0.02 of the shock (they compare the two sides of the jump). For comparison, RR-9605 reports an MSE of 6.2e-5 on this case.

* **ENG alone failed** in an earlier version (weak conditions, no output scaling): from a random initialisation it placed the shock in a wrong position early and did not recover (shock error 0.49 at $T_0=0.1$, 2.3 at $T_0=0$, after 500 epochs). A short Adam phase is enough: 100 epochs did better than 750 (shock error 7.4e-5 against 1.7e-4).
* **$T_0=0$ also works** (set `T0 = 0.0`): with 3000 Adam and 300 ENG epochs, shock error 6.2e-3, off-shock MSE 5.2e-5. The ENG phase then oscillates, and the error concentrates in the fan near $(0,-2)$.

---

## 5. Shock formed from smooth data, and shock merger

`burgers_shock_formation_1d.py`

**Problem.** Experiment 4 of Lorin and Novruzi, on which the modified method of RR-9605 failed. Burgers on $\Omega=(-1,2)$, $u_0=3/4-\tanh(2x)$ for $x<1.5$ and $-1/2$ for $x>1.5$. The jump at $x=1.5$ is a shock from $t=0$, moving left to $x=1.277$ at $t=0.6$. Characteristics of the smooth part first cross at $t=1/\max(-u_0')=0.5$, at $x=0.375$; since $u_0-3/4$ is odd, the solution is odd around $x=3t/4$ and the second shock sits at $s(t)=3t/4$, with a jump of 1.32 at $t=0.6$. The two shocks merge at $t\approx1.32$, $x\approx1.0$, into one shock moving right, at $x=1.416$ with a jump of 2.25 at $t=2$. The example trains two versions: $T=0.6$ (as in RR-9605) and $T=2$ (with the merger). The reference is the exact entropy solution, from the Hopf-Lax formula, jitted. Dirichlet data from it.

**Method.** Section 2 with two lines: networks $N_0,N_1,N_2$ and lines $s_1,s_2$, one RH residual per line, $s_2(0)=1.5$ imposed.

* **Formation.** Before $t=0.5$ the solution is continuous and the RH residual of $s_1$ vanishes wherever the line is, so nothing places it. The attraction term proposed in the conclusion of RR-9605 does, as one more residual component: $(x-s_1(t))\,|\partial_x u|$, with $|\partial_x u|$ frozen (`ParamFunction.freeze`) and restricted to the two cells next to $s_1$. It pulls the line to the gradient-weighted mean position of the steep region. $s_1(0)$ is then free.
* **Merger.** Nothing tells the method when or where the shocks meet. The cells tolerate crossing lines ($N_0$ left of $\min(s_1,s_2)$, $N_2$ right of $\max(s_1,s_2)$, $N_1$ between them in either order), and the RH residual of a line crossed by its neighbour uses the network beyond that neighbour (gate $H(s_2-s_1)$). Once $s_1\ge s_2$, both lines satisfy the RH condition of the merged shock, between $N_0$ and $N_2$, and move together. Before the crossing nothing changes: the $T=0.6$ version gives the same losses as without this logic.
* MLPs $[20]\times2$ (2465 parameters), 200 boundary and 500 initial points, 100 Adam epochs (learning rate 2e-3), then 300 ENG epochs; 3000 interior points for $T=0.6$, 6000 for $T=2$. The trained projectors are saved with `Projector.save` and loaded on the next run with the same settings (final time, points and epochs are part of the checkpoint name).

**Results.** Training on a laptop CPU: about 2 min for $T=0.6$, 3.6 min for $T=2$; 13 s for both when loaded. Line errors: largest distance to the nearest exact shock (for $s_1$, once its shock has formed).

| version | $s_1$ | $s_2$ | MSE off the shocks |
|---|---|---|---|
| $T=0.6$ | 3.2e-3 ($t=0.51$) | 2.9e-4 | 2.0e-5 |
| $T=2$ | 1.8e-2 ($t=1.40$) | 6.5e-2 ($t=1.33$) | 9.4e-5 |

* At $T=2$ the lines meet and move together along the merged shock, which they follow to $x=1.416$. The largest errors are at the merger: $s_2$ arrives a little late, by up to 0.065, as the middle cell closes. 600 ENG epochs instead of 300 give the same line errors (1.8e-2, 6.8e-2) and a larger MSE (1.7e-4).
* With the attraction term, $s_1$ follows the steepening front $3t/4$ from $t=0$ and is the shock once it forms.
* Without it ($s_1(0)=0.5$ imposed as in RR-9605, `ATTRACTION = False`, $T=0.6$; line error 1.1e-1, MSE 2.6e-4 with the previous version of the script), $s_1$ stays at $x=0.5$ for the whole run: the failure reported in RR-9605 (a line "almost constant over time"). A prototype run (3000 Adam epochs, 300 ENG epochs, constant Dirichlet data) did reach the shock after $t=0.5$, from a line that wandered before: without the attraction term, the outcome depends on the run.
* The attraction residual does not vanish at the optimum (it measures the spread of the steep region around the line), so the total loss stays near 0.03 ($T=0.6$) or 0.01 ($T=2$); the other components end below 2e-4.
* **Training schedule** ($T=0.6$). One run each, attraction term on:

  | Adam + ENG epochs | $\max_{t\ge0.5}\lvert s_1-3t/4\rvert$ | MSE off the shocks | time |
  |---|---|---|---|
  | 3000 + 100 | 2.1e-3 | 2.6e-5 | 92 s |
  | 300 + 300 | 3.4e-4 | 2.1e-5 | 114 s |
  | 100 + 300 (the example) | 3.1e-3 | 2.3e-5 | 115 s |
  | 0 + 300 (ENG alone) | 6.5e-4 | 2.5e-6 | 113 s |

  The differences between schedules are of the order of the differences between runs. ENG alone works here; in section 4 it failed, in an earlier version of that example.
* **ENG oscillations.** After 100 Adam epochs, ENG reaches its plateau in about 10 epochs without oscillating. ENG alone oscillates while the lines find their place (first ~150 epochs), then settles; `project` keeps the best space. So does ENG in the `ATTRACTION = False` variant, where nothing constrains $s_1$. They come from the new collocation points drawn at each epoch: a Gauss-Newton step that moves a line reassigns points between networks, and the next sample lands where the receiving network was not trained. `linesearch_keep_current=True` changes nothing (every step lowers the loss on its own sample), and neither does `linesearch="strong-wolfe"` with `adaptive_matrix_regularization=True` (initial regularization 1e-6, 1e-3 or 1e-2: it shrinks back to about 1e-5). Fixed points (`project(..., resample=False)`) remove the oscillations and converge in about 100 ENG epochs, but on one set of points: line error 3.0e-3 and MSE 3.3e-6 against 6.5e-4 and 2.5e-6 with resampling (ENG alone, 300 epochs). Pre-sampling only the space points (`DomainSampler(..., pre_sampling=True)`, times still drawn at each epoch) gave 7.3e-3 and 4.5e-5.

---

## See also

* `../hyperbolic_systems/`: linearized Euler and the wave equation.
* `dg/time_dependent/`: transport by DG with explicit time stepping.
