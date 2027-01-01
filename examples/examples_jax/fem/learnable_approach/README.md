# Learned FEM

Continuous FEM with a trained part, trained through a differentiable Galerkin solve (implicit differentiation, ENG): a basis carrying a trained factor, $\varphi_k(x)=m_\theta(x)\,L_k(x)$, or a trained closure $u=u_h+g_\theta$ added to the FE solution.

| file | problem | what is learned |
|---|---|---|
| `advection_3D_fem_patchwise.py` | 3D advection-diffusion with a corner layer, fixed $\mu$; compared in three families: classical linear spaces (FEM with FGMRES + Jacobi or multigrid; random features of the Random Feature Method, `RandomFeaturePOUBasis`, collocation least squares), a learned space without projection (PINN, MLP [12, 12, 12, 12], weak Dirichlet, ENG) and learned spaces with a projection (this learned FEM basis, Galerkin; a trained `DeepBasis`, collocation least squares inside the ENG loss) | the multiplier $m_\theta$ of a Q2 basis |
| `nonlinear_elliptic_learned_basis.py` | 3D $-\varepsilon\Delta u+b\cdot\nabla u+u^3=f$ with a corner layer | the multiplier $m_\theta$ of a Q2 basis, Newton inside the loss |
| `advection_3D_pinn_bc_study.py` | the PINN of `advection_3D_fem_patchwise.py`, Dirichlet imposed strongly (multiplier $\prod_i x_i(1-x_i)$) or weakly (boundary loss of weight $w$); weak, MLP $[20,20,20]$, 600 ENG epochs, $w=100$: $L^2$ error 7.8e-05 in 47 s, against 1.4e-03 in 62 s for the strong default | nothing (a PINN study) |
| `cubic_reaction_trained_closure.py` | 2D $-\Delta u+3u^3=f$, a manufactured solution with a fine mode, Q1 on $8^2$ cells | a closure $g_\theta$ on Q2 added to the Q1 solution, $u=u_h+g_\theta$, the residual tested on Q1 (`ClosedScheme`) |
| `supg_learned_tau_closure.py` | 2D $-\varepsilon\Delta u+b\cdot\nabla u=1$, a family over the flow direction $\theta$ and $\varepsilon$, Q1 on $16^2$ cells stabilised by SUPG | the SUPG coefficient $\tau_\theta$, a network of the cell Peclet number and the flow direction, fitted offline then fine-tuned through the solve (neural operator API); `--tau nonlinear`: $\tau$ also a function of $u,\nabla u$ (nonlinear SUPG, Newton); `--oracle`: a free $\tau$ per cell fitted to one problem |

Every timed measurement (classical solves, each learned seed) runs cold in its own process.

## Common setting

**The basis.** $L_k$ the Lagrange functions of a coarse mesh, $N_\theta$ one MLP for the whole domain
(`PatchwiseParametricBasis`); the DOF count and the sparsity are the classical ones:

$$\varphi_k(x)=m_\theta(x)\,L_k(x),\qquad m_\theta=\exp\big(A\tanh N_\theta\big).$$

**The solve as a map** (`GalerkinEllipticApproximationSpace`): $\theta\mapsto u_h(\theta)$ with $F\big(\theta,u_h(\theta)\big)=0$,
one Newton solve per loss evaluation.

**The loss** (`Projector`): the strong residual $R$ of the PDE at sampled points,
$J(\theta)=\frac1N\sum_i|R(u_h(\theta))(x_i)|^2$, minimised by dense ENG.

**Implicit differentiation** at the root, with the Newton Jacobian:

$$\frac{du_h}{d\theta}=-\Big(\frac{\partial F}{\partial u}\Big)^{-1}\frac{\partial F}{\partial\theta}.$$

---

## Nonlinear elliptic problem, 3D

**Problem.** $\varepsilon=0.05$, $b=(1,1,1)$, a corner layer of width $\varepsilon$ at $(1,1,1)$; $u^3$ reaches 8, so Newton takes 4 steps from zero:

$$
\left\{\begin{aligned}
-\varepsilon\Delta u+b\cdot\nabla u+u^3&=f &&\text{in }(0,1)^3,\\
u&=0 &&\text{on }\partial\Omega,
\end{aligned}\right.
\qquad u=2\prod_{i=1}^3 x_i\big(1-e^{-(1-x_i)/\varepsilon}\big).
$$

**Method.** `NLEllipticWeakForm` ($c(u)=u^2$), Q2 on $4^3$ cells (729 DOFs), MLP $[10,10,10]$ (271 parameters) with
a zero last layer (training starts from the classical space), $A=6$, 300 ENG epochs ($\lambda=10^{-2}$, a line-search grid of 5 steps) on 6000 points, 3 seeds.
In the loss: Newton with the assembled Jacobian and a dense LU, warm-started from the previous epoch, tolerance $10^{-8}$; the final solve is tight ($10^{-10}$).
Reference: the classical Q2 FEM, Newton-FGMRES preconditioned by multigrid set up again on every Newton Jacobian
(`per_solve(MG(..., setup=False))`, `rebuild_preconditioner=True`, Galerkin coarse levels down to at least $4^3$), and by Jacobi,
on $8^3$, $16^3$ and $24^3$ cells ($32^3$ would need about 13 GB).

**Results** (measured 2026-10-29, laptop CPU, 2 threads; time = set-up + solve, cold, compilation included; memory = peak of the process):

| method | mesh | DOFs | $L^2$ error | time (s) | Krylov / Newton step | memory (GB) |
|---|---|---|---|---|---|---|
| learned basis (3 seeds) | $4^3$ | 729 | 4.6e-04 to 7.7e-04 | 77 | - | 1.7 |
| classical, LU | $4^3$ | 729 | 1.6e-01 | 1.1 | - | 0.5 |
| classical, MG | $8^3$ | 4913 | 3.7e-02 | 2.0 | 6 | 0.9 |
| classical, MG | $16^3$ | 35937 | 6.0e-03 | 4.4 | 6.5 | 2.6 |
| classical, MG | $24^3$ | 117649 | 1.9e-03 | 10.3 | 6.5 | 6.1 |
| classical, Jacobi | $24^3$ | 117649 | 1.9e-03 | 10.7 | 83 | 5.8 |

A gain of about 350 on the same mesh (lowest training loss kept). No measured classical mesh reaches the learned error; from the measured rate
($h^{2.9}$ between $16^3$ and $24^3$) and memory (0.35 MB per cell), the classical FEM would need about $39^3$ cells, $5\cdot10^5$ DOFs,
23 GB and 30 s. In the 77 s of the learned basis the classical FEM reaches 1.9e-03 on $24^3$ cells, the finest mesh that fits here.
For one solve the classical multigrid would be faster on a machine with the memory; the learned basis reaches the error in 1.7 GB. The full run takes 4.7 min, 6.1 GB at most.

**Measured choices.** $\varepsilon=0.02$ (the 2D value) does not train on $4^3$ cells: a cell is 12 layer widths, the multiplier plateaus at 1.2e-02
or falls into a wrong minimum (4.3e-01, worse than the classical 3.6e-01) depending on the seed; on $6^3$ cells it trains (2.2e-03 after 100 epochs)
at 270 s per seed. Coarsest multigrid level: at $\varepsilon=0.05$ every coarsening works down to $2^3$ (6 to 7 Krylov iterations per Newton step);
at $\varepsilon=0.02$ it needs at least 6 cells per direction (7 iterations against 23 to 27 with 3 or 4 cells), against 16 cells in 2D.

In 2D ($8^2$ cells, $\varepsilon=0.02$, MLP $[16,16]$), the same method gave a gain of 560 on the same mesh; the classical FEM needed $128^2$ cells (3.5 s with multigrid) for the same error.
Measured choices for the solve inside the loss (2D, same seed, 100 to 300 epochs): Newton-Krylov (BiCGSTAB or GMRES, Jacobi)
trains identically at 94 to 114 ms per epoch against 50 ms for the LU; a loose tolerance $10^{-6}$ changes nothing;
Eisenstat-Walker forcing makes Newton diverge as the basis moves; one warm Newton step per epoch stalls (biased gradient),
two are 20 % faster than the default with the same final error. A line-search grid of 5 steps instead of 10
(each is a Newton solve) brings an epoch from 42 to 30 ms, same errors.

---

## Trained closure of a nonlinear solve, 2D

`cubic_reaction_trained_closure.py`. The FE space stays Q1; a trained function $g_\theta$, outside that space, is added to its solution, and the Galerkin solve sees the sum. The closure is trained from data through the solve.

**Problem.** A manufactured solution with a mode the Q1 mesh resolves badly:

$$
\left\{\begin{aligned}
-\Delta u+3u^3&=f &&\text{in }(0,1)^2,\\
u&=0 &&\text{on }\partial\Omega,
\end{aligned}\right.
\qquad u=\sin\pi x\,\sin\pi y+0.3\,\sin3\pi x\,\sin2\pi y .
$$

**The closed solution.** $V_h$ is Q1 on $8^2$ cells (81 DOFs $\alpha$). The closure lives in $W$, Q2 on the same mesh, restricted to its hierarchical surplus: the coefficients of $W$ at the nodes of $V_h$ and on the boundary are masked, so $g$ holds only what Q1 cannot, and vanishes on $\partial\Omega$:

$$
u=u_h+g,\qquad u_h=\sum_j\alpha_j\varphi_j\in V_h,\qquad g=\sum_k\gamma_k\psi_k\in W,\qquad \gamma=M\,G_\theta(\alpha),
$$

with $M$ the mask. Here $G_\theta(\alpha)=N_\theta(x_k)$, an MLP $[16,16]$ of $x$ (337 parameters) read at the nodes of $W$ (`FieldClosure`); $G_\theta$ may also be non-local, any network of all of $\alpha$. In the code, `ClosureOp(W)` makes the space evaluate $u_h+g$ in every cell (the post-processing channel), and `ClosedScheme(scheme, closure)` holds $G_\theta$.

**The equation is tested on $V_h$ only:**

$$
R_i(\alpha)=\int_\Omega\nabla(u_h+g)\cdot\nabla\varphi_i+3(u_h+g)^3\varphi_i-f\varphi_i=0,\qquad i=1,\dots,\dim V_h .
$$

What this can change. For a linear symmetric operator $a$, $a(u_h+g,v)=a(u_{FE},v)$ for every $v\in V_h$, so $P(u_h+g)=u_{FE}$ ($P$ the Ritz projection on $V_h$), whatever $g$:

$$
u=u_{FE}+(I-P)\,g .
$$

The closure adds fine scales and leaves the resolved part optimal ($u_{FE}=P\,u$ exactly); $u_h$ adjusts by $-Pg$ so that the coarse part is not counted twice. Through a nonlinear or non-symmetric term ($3u^3$ here) $g$ also feeds back into the coarse equation and moves $u_h$ itself. The test space being $V_h$, the equation says nothing of $(I-P)g$: the fine scales are learned from data (or from a strong residual, below), not from the Galerkin residual.

**The solve.** A fixed point first: with $\gamma_k=MG_\theta(\alpha_k)$ frozen, one solve of the plain scheme with $g$ known; stop on the closed residual, switch to the composite Newton if it does not contract. The composite Newton linearises the closed residual as

$$
v\mapsto J_u\,v+J_g\big(M\,dG_\theta(\alpha)[v]\big),
$$

the FE part with its element blocks, the network linearised alone; it is not symmetric (BiCGSTAB or GMRES), preconditioned by the multigrid of the FE part $J_u$. The adjoint goes through the whole composite operator, never through $J_u^T$ alone (wrong by more than $10^{-3}$, measured).

**Training.** The closed solve is a map $\theta\mapsto u_\theta=u_h(\theta)+g_\theta$ (`GalerkinEllipticApproximationSpace` with the `ClosedScheme` as its assembler, as a learned basis is), fitted by the `Projector` to 400 values of the exact solution at random points:

$$
J(\theta)=\frac1N\sum_{n=1}^N\big|u_\theta(x_n)-u(x_n)\big|^2,\qquad
\frac{du_\theta}{d\theta}=\frac{\partial g}{\partial\theta}+\Big(\varphi+\frac{\partial g}{\partial\alpha}\Big)\frac{d\alpha}{d\theta},\qquad
\frac{d\alpha}{d\theta}=-\Big(\frac{\partial R}{\partial\alpha}\Big)^{-1}\frac{\partial R}{\partial\theta},
$$

minimised by ENG. $\theta$ reaches $u$ twice: through $g$ directly and through the solve; the Jacobian of ENG equals `jacrev` through the solve to 7.5e-16.

**Results** (measured 2026-11-20, laptop CPU; relative $L^2$ error of $u$ on a $41\times41$ grid):

| method | parameters | data | epochs | $L^2$ error | ms per epoch |
|---|---|---|---|---|---|
| plain Q1 FE (the corrected space) | - | - | - | 3.4e-02 | - |
| plain Q2 FE (reference: $W$ solved) | - | - | - | 2.7e-03 | - |
| closure $g_\theta(x)$, untrained | 337 | - | 0 | 8.3e-02 | - |
| closure $g_\theta(x)$, data loss (this example) | 337 | 400 values | 200 / 1000 | 1.5e-02 / **5.2e-03** | 25 |
| closure $G_\theta(\alpha)$ non-local, MLP $81\to16\to289$, data loss | 6225 | 400 values | 50 | 5.3e-03 | 360 |
| closure $g_\theta(x)$, strong residual at 2000 points, no data | 337 | - | 200 | 1.4e-02 | 66 |

With data the closure divides the Q1 error by 6.5 and comes within a factor 2 of Q2. The strong residual trains without data but less well: $\Delta u_h=0$ inside each Q1 cell and the jumps of $\nabla u_h$ between cells are not seen. On one problem the non-local $G_\theta(\alpha)$ learns one $\gamma$ only (6225 parameters for 400 values); its point is a family of problems (sources, coefficients), not measured yet. The last two rows are measured with the same model outside the example (`tests/test_jax/linear_approximation/test_closed_scheme_training.py` covers the non-local Jacobian).

**Cost.** One compiled training program, no compilation between epochs; the whole run takes 31 s (0.75 GB). A closed solve costs 4 to 5 times the plain Q1 solve (23 ms against 5 ms on $32^2$ cells): the time is the point-by-point read of $W$, not the network (0.17 ms); tabulating $W$ in the fast assembly is the open lever (`notes/post_processing_closures_plan.md`, section 9.9).

---

## Learned SUPG coefficient, 2D

`supg_learned_tau_closure.py`. The FE space stays Q1; what is learned is the stabilisation coefficient of the weak form, over a family of problems.

**Problem.** For $\mu=(\theta,\varepsilon)$, $\theta\sim U[0,\pi/2]$, $\varepsilon$ log-uniform in $[0.004,0.04]$ (cell Peclet numbers 0.8 to 7.8 on $16^2$ cells):

$$
\left\{\begin{aligned}
-\varepsilon\Delta u+b\cdot\nabla u&=1 &&\text{in }(0,1)^2,\\
u&=0 &&\text{on }\partial\Omega,
\end{aligned}\right.
\qquad b=(\cos\theta,\sin\theta).
$$

**The stabilised scheme** (`SUPGEllipticWeakForm`): Galerkin plus $\sum_K\int_K\tau_K\,(b\cdot\nabla u-f)\,(b\cdot\nabla v)$ with

$$
\tau_K=\frac{h_K}{2|b|}\,\xi,\qquad \mathrm{Pe}_K=\frac{|b|h_K}{2\varepsilon},\qquad
\xi_{\text{classical}}=\coth\mathrm{Pe}_K-\frac1{\mathrm{Pe}_K},\qquad
\xi_\theta=\mathrm{softplus}\,N_\theta\big(\log\mathrm{Pe}_K,\ \mathrm{sort}(|b_1|,|b_2|)/|b|\big)
$$

(`ClassicalSUPGTau`, `LearnedSUPGTau`, MLP $[16,16]$, 353 parameters).

**Stage 1, offline.** $\xi_\theta$ is fitted by the `Projector` (ENG, `project_values` on the network's `feature_space`) to the classical formula at 2000 points of the feature space: no solve, and stage 2 starts from the classical scheme.

**Stage 2, through the solve.** `FEMClosureOperator` is the coarse scheme closed by $\tau_\theta$ as a neural operator (encoder: the PDE closed by the current $\tau$; propagator: the FEM solve, differentiated by the implicit function theorem; decoder: the Q1 expansion), in a `PhysicNOApproximationSpace`, trained by the `ContinuousBatchedProjector` (ENG, the 24 training problems per step) on the squared error at the $17^2$ coarse nodes against reference solutions (Q2 on $128^2$ cells, Galerkin, GMRES with a multigrid built per problem, one batched solve).

**Nonlinear SUPG** (`--tau nonlinear`, `NonlinearSUPGTau`). $\tau$ also reads the discrete solution:

$$
\xi=\mathrm{softplus}\Big(N_\theta(f)+2\tanh\big(N_\phi(f,s(u))/2\big)\Big),\qquad
s(u)=\Big(\frac{|\nabla u|\,h}{U},\ \cos(\nabla u,b),\ \frac{h\,|b\cdot\nabla u-f|}{|b|\,U}\Big),\quad U=1,
$$

the features written as `ParamFunction` expressions of the trial expansion and evaluated by the assembly at its quadrature points. $N_\phi$ (MLP $[16,16]$) starts with a zero output layer (the scheme starts exactly at stage 1); the scheme is nonlinear, solved by Newton from the classical-SUPG solution (`FEMClosureOperator(..., warm_start=ClassicalSUPGTau())`) and differentiated by the implicit function theorem. Trained with 12 of the 24 problems per ENG step (all 24: 7.4 GB), 100 epochs.

**The oracle** (`--oracle`, `FreeSUPGTau`). On 4 held-out problems, $\tau$ fitted freely to that problem's reference through the solve by the same projector: one $\xi$ for the mesh, then one per cell (256 values).

**Results** (measured 2026-11-29, laptop CPU; relative $\ell^2$ error at the coarse nodes, mean over the problems):

| $\tau$ | train (24) | held out (16) |
|---|---|---|
| classical, $\coth\mathrm{Pe}-1/\mathrm{Pe}$ | 1.99e-02 | 1.57e-02 |
| learned $\tau(\mathrm{Pe},b)$, stage 1 (offline) | 1.99e-02 | 1.57e-02 |
| learned $\tau(\mathrm{Pe},b)$, stage 2 (50 ENG epochs, 19 s) | 1.35e-02 | 1.06e-02 |
| learned $\tau(\mathrm{Pe},b,u,\nabla u)$ (100 epochs of 12 problems, 96 s) | 2.64e-03 | 2.85e-03 |

On the held-out flows within $\pi/8$ of an axis: 4.4e-03, 3.8e-03, 1.9e-03; on the oblique ones: 2.1e-02, 1.4e-02, 3.3e-03. Every held-out problem is better than classical with $\tau(u)$; Newton takes 2 to 5 iterations. The fine-tuned linear $\xi$ stays on the classical curve for a flow along an axis and grows by a factor close to $\sqrt2$ at high Pe for a diagonal flow, the ratio of the streamline length across a square cell to its side (the $h_b$ of the multi-dimensional SUPG formulas).

| $\theta$, $\varepsilon$ | classical | $\tau(\mathrm{Pe},b)$ | $\tau(u)$ | one $\xi$ | $\xi$ per cell |
|---|---|---|---|---|---|
| 1.57, 0.0063 | 6.2e-03 | 6.0e-03 | 1.5e-03 | 6.0e-03 | 4.6e-04 |
| 1.54, 0.0350 | 2.0e-03 | 1.4e-03 | 1.3e-03 | 1.4e-03 | 3.2e-04 |
| 0.76, 0.0167 | 1.4e-02 | 1.0e-02 | 4.2e-03 | 1.0e-02 | 9.2e-05 |
| 0.83, 0.0126 | 2.2e-02 | 1.3e-02 | 5.0e-03 | 1.3e-02 | 5.7e-05 |

One $\xi$ per problem is exactly what $\tau(\mathrm{Pe},b)$ reaches (its features are constant over a problem): the linear closure is at its bound. One $\xi$ per cell is 10 to 200 times below classical and 3 to 90 times below $\tau(u)$, so a local closure of $\tau$ still has room on this mesh; a crosswind (SOLD) term is not what limits it yet.

The direction enters sorted (`supg_features_square_cells`): with the plain $|b_i|/|b|$, the nonlinear closure was 5 times worse than classical on a held-out flow along $y$ at high Pe, a corner the training set only covered along $x$. Run times: reference 42 s, the whole `--tau nonlinear --oracle` run 202 s at 4.3 GB; the default (linear only) 75 s.
