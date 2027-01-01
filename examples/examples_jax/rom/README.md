# Reduced-order models

## Quick examples

Each script is the minimal workflow of the reduced model of a problem linear in $u$ (`LinearROM`, `src/scimba_jax/rom/linear.py`), readable top to bottom in five steps: (1) the PDE, written as `build(space, mu)` returning an unsolved scimba scheme, with $\mu$ a `jnp` leaf of the model; (2) the space (mesh, basis, variables), the FOM solver and the `ParametricProblem`; (3) the snapshot matrix $S$ from one batched FOM solve over the training parameters; (4) one basis built from $S$ and one `LinearROM`; (5) one batched reduced solve over new parameters, compared with a batched FOM solve on the same parameters. Every mesh has 20x20 cells (20x10 for the Stokes channel); the FOM solver is a matrix-free Krylov method (`LinearKrylov`) whose preconditioner is set up in each solve on that parameter's own scheme (`per_solve(...)`, inside the batched program): CG with a multigrid V-cycle (3 levels, Galerkin coarse operators of each $\mu$) for the thermal block and the elasticity, BiCGStab with a DG multigrid (rediscretised coarse levels of each $\mu$, cell block-Jacobi smoother) for the advection-diffusion, MINRES with the block-diagonal $\mathrm{diag}(K_\nu^{-1},\nu M_p^{-1})$ (a V-cycle on each $\mu$'s velocity block, the pressure mass scaled by each viscosity) for the Stokes saddle point; CG with the Jacobi diagonal of one scheme for the non-affine reaction. The hyper-reduction is an argument of `LinearROM.build` (`hyper_reduction=`): `None` for the exact affine decomposition, `OperatorEIM(m=...)` (what the default `"auto"` builds when the problem is not affine in $\mu$; `"auto"` itself is the exact decomposition when it is affine), `EmpiricalQuadrature(n_entities=...)` for a weighted subset of the cells and faces (ECSW).

| file | problem | what it shows |
|---|---|---|
| `thermal_block.py` | thermal block, 3x3 conductivities, $\mathbb Q_2$ FEM (1681 DOFs) | POD of 16 modes, Galerkin ROM, online time, figure |
| `elasticity.py` | plane elasticity, $(E,\nu)$, $\mathbb Q_1$ vector FEM (882 DOFs) | shared basis (one scalar basis for both components; `structure="monolithic"` gives vector modes), figure |
| `stokes_supremizers.py` | Stokes channel, Taylor-Hood $\mathbb Q_2/\mathbb Q_1$, $(\nu,U,c)$ (1953 DOFs) | one POD block per space, velocity enriched with supremizers |
| `dg_advection_diffusion.py` | DG $\mathbb P_1$ advection-diffusion, velocity angle and speed (1600 DOFs) | LSPG projection (`projection="lspg"`) |
| `nonaffine_reaction_eim.py` | reaction $1/\lvert x-\mu\rvert$, $\mathbb Q_1$ FEM (441 DOFs) | non-affine coefficient, operator EIM with `m=` terms |
| `nonlinear_diffusion.py` | $-\nabla\cdot((1+\mu_0u^2)\nabla u)=f_{\mu_1}$, parametric Dirichlet data, $\mathbb Q_1$ FEM (441 DOFs) | `NonlinearROM`: reduced Newton on a few cells, ECSW against DEIM of the residual |
| `tp_closure_preconditioned_residual.py` | the TP's nonlinear 1D diffusion with a moving source, closure manifold $u=\Psi_r a+\Psi_s g(a)$, P1 FEM (257 cells) | LSPG in a residual metric (`residual_metric=`): $Y=I$ against $P=L_0^{-1}$, with and without DEIM, $P$ applied offline |
| `continuous_decoder_{poisson,anisotropic,annulus}.py` | the three benchmarks of phase C1 (Poisson, anisotropic diffusion, annulus with Robin), $\mathbb Q_1$ FEM | continuous decoder $D(z,x)$ at $r=p$ against POD-Galerkin / POD-LSPG $r=1..16$; outputs in `outputs/` (shared driver `continuous_decoder_common.py`, ~40 min each on 2 CPUs) |

The last script is a problem nonlinear in $u$ (`NonlinearROM`, `src/scimba_jax/rom/nonlinear.py`): the same five steps, the snapshots passed to `NonlinearROM.build(problem, basis, train_mus, snapshots=S, hyper_reduction=...)`, where the hyper-reduction is `EmpiricalQuadrature(n_entities=...)` (ECSW: nonnegative weights on cells and faces fitted by NNLS on the contributions to the reduced residual and Jacobian at training states) or `ResidualDEIM(m=..., method="deim" | "qdeim")` (the residual interpolated at $m$ magic DOFs, computed from the cells and faces around them). Every Newton iterate reads the sampled cells only (their DOFs from $\Phi$ and the Dirichlet data of $\mu$). Its FOM is Newton with matrix-free BiCGStab steps (`NewtonKrylov`) preconditioned by a multigrid V-cycle set up on each parameter's scheme and rebuilt at every Newton iterate (`per_solve(MG(...))`, `rebuild_preconditioner=True`): 17 BiCGStab iterations per Newton solve on average, against 295 without preconditioner. A third DEIM, `NonlinearTermDEIM(m=...)` (the classical one: the nonlinear term interpolated from its values at the FOM solutions, the linearisation at the lifting kept exact), is compared in the validation. Shortcuts: `hyper_reduction="ecsw"` (or None, the default) is `EmpiricalQuadrature()`; `"deim"` is `NonlinearTermDEIM()` for Galerkin and `ResidualDEIM(oversampling=2.0)` (oversampled points) for LSPG.

The typical flow (from `thermal_block.py`):

```python
hierarchy = build_hierarchy_structured(lambda n: build(q2_space(n), mu_ref), (20, 20), 3)
solver = LinearKrylov(tol=1e-12, preconditioner=per_solve(MG(hierarchy, setup=False)))
problem = ParametricProblem(build, shared=space, solver=solver)
S = problem.snapshots(train_mus)                    # one batched FOM solve
basis = POD(r=16, space=space).build(S)             # orthonormal in the L2 mass
rom = LinearROM.build(problem, basis, train_mus)    # offline: reduced terms

u_rom = rom.field(rom.solve_batch(test_mus), test_mus).dofs()   # online
u_fom, report = problem.solve_batch(test_mus)
l2 = basis.full_inner_product()
error = l2.norm((u_rom - u_fom).T) / l2.norm(u_fom.T)
```

`rom.field(...)` is a `ReducedField` ($\Phi\mathbf a$ plus the Dirichlet lifting): `.dofs()` gives the FOM DOFs, `.evaluate(points)` and `.gradient(points)` the values at points, `.variables()` a copy of the space holding the DOFs (unbatched field). The error is the $L^2$ norm of the difference of the two finite-element fields (consistent mass).

Printed output (CPU, two threads, `nice -n 19`; wall time of the whole script, compilation included):

| file | output | time |
|---|---|---|
| `thermal_block.py` | `ROM solutions (20, 1681), max relative L2 error 1.09e-01`<br>`20 solves: FOM 41.0 ms, ROM 0.37 ms` | 12 s |
| `elasticity.py` | `ROM solutions (10, 882), max relative L2 error 1.24e-03` | 10 s |
| `stokes_supremizers.py` | `ROM solutions (8, 1953), max relative L2 error velocity 6.15e-04, pressure 2.32e-04` | 25 s |
| `dg_advection_diffusion.py` | `ROM solutions (10, 1600), max relative L2 error 2.44e-02` | 14 s |
| `nonaffine_reaction_eim.py` | `ROM solutions (10, 441), max relative L2 error 6.75e-04` | 7 s |
| `nonlinear_diffusion.py` | `ECSW: ROM solutions (20, 441), 48 cells, max Newton iterations 6, max relative L2 error 1.37e-03`<br>`DEIM: ROM solutions (20, 441), 86 cells, max Newton iterations 6, max relative L2 error 8.57e-04`<br>`20 solves: FOM 66.72 ms, ECSW 2.14 ms, DEIM 2.78 ms` (first line: `FOM: Newton iterations max 7, BiCGStab iterations per solve mean 17`) | 12 s |

The times compare a batch of 20 compiled solves, after a warm-up call: the FOM (multigrid-preconditioned CG under `vmap`, 12 iterations on average) against the reduced model (9 magic cells and a $16\times16$ system per parameter). The thermal block error is that of 16 modes for 9 independent conductivities with a contrast up to 100 (the validation below gives it against $r$).

Thermal block, first test parameter (`thermal_block.png`): conductivity, FOM, ROM and pointwise error.

![thermal block](thermal_block.png)

Elasticity, first test parameter (`elasticity.png`): FOM and ROM on the deformed domain, coloured by $|u|$, and the pointwise error.

![elasticity](elasticity.png)

## Time-dependent reduced models

Four scripts for the time-dependent models of `src/scimba_jax/rom/` (`TimeProblem`, `TimeSnapshots`, `ReducedModel`; notes in `src/scimba_jax/rom/notes/time_roms_t1.md` and `time_roms_t2.md`). Time is one more entry of the parameter: the snapshots are FOM trajectories (a batched program, the FOM stepped by an `ode_approx` flow), the reduced field $\mathbf z'=f(t,\mathbf z,\mu)$ is stepped by the same flows (`rom.flow(flow_cls, dt)`, `rom.trajectories(flow, mus, t0, dt, n)`): no integrator is written in the scripts. Each script prints a short table and saves a PNG next to it; the FOM and the ROM use the same flow, so the error is the reduction's.

| file | problem | what it shows | time |
|---|---|---|---|
| `heat_time_pod.py` | 2D heat, $\mu=(\kappa,s)$, $\mathbb Q_1$ (81 DOFs) | `TimePOD`, `PODGreedy`, `NestedPOD`: error vs $r$ on unseen $\mu$, ROM = projection, vmap = loop | 12 s |
| `allen_cahn_gradient_flow.py` | Allen-Cahn 2D, $\mu=(\varepsilon,a)$ | `structure="gradient_flow"`: reduced energy decreasing at every step, error vs $r$ | 14 s |
| `wave_symplectic.py` | nonlinear wave $(q,p)$ 1D, $\mu=(c,a)$ | `SymplecticPOD` + Verlet: bounded energy drift; plain POD + RK4; non-canonical = Hamiltonian | 13 s |
| `burgers_reduced_time_scheme.py` | viscous Burgers 1D, $\mu=(a,\nu)$ | `ReducedTimeScheme` Galerkin = continuous ROM + implicit Euler; LSPG vs Galerkin | 12 s |

Printed output (CPU, `MPLBACKEND=Agg`; wall time includes compilation):

| file | output |
|---|---|
| `heat_time_pod.py` | `TimePOD` error at $r=2,4,6,8$: 1.46e-02, 1.29e-03, 1.53e-04, 3.58e-05 (greedy 9.57e-03 ... 4.09e-05, nested 1.46e-02 ... 3.83e-05); $r=6$: ROM 1.53e-04, projection 1.15e-04; vmap against loop 6.9e-18 |
| `allen_cahn_gradient_flow.py` | error at $r=2,4,6$: 2.56e-03, 1.29e-04, 8.83e-06 (10 entities); largest energy increment per step -1.32e-05 (explicit Euler and RK4: always negative); $-\nabla E_r$ against the Galerkin field 6.3e-16 |
| `wave_symplectic.py` | drift $\max\lvert H-H_0\rvert/H_0$ over $T=10$, first / last quarter: symplectic + Verlet 1.44e-03 / 1.65e-03; symplectic + RK4 3.23e-06 / 1.47e-05; plain POD + RK4 4.33e-03 / 1.11e-02 (x760 the symplectic basis, same flow); non-canonical vs Hamiltonian 0.0; error at $r=2,4,6$: 7.46e-01, 1.38e-02, 9.53e-03 |
| `burgers_reduced_time_scheme.py` | Galerkin scheme vs continuous ROM: 1.0e-15 (1 Newton), 1.1e-16 (5); error at $r=3,6,9$: LSPG (1 Gauss-Newton) 3.31e-03, 3.00e-05, 1.31e-05, Galerkin ECSW 3.29e-03, 2.81e-05, 3.26e-07; vmap against loop 1.1e-16 |

The LSPG floor at $r=9$ is the DEIM of the residual (`ResidualDEIM`), not the basis. The validation scripts add a finer sweep in $r$, the energy decrease check and the compilation counter (0 compilation for a new $\mu$, $dt$, $t_0$ or new ECSW weights): `validation/heat_time_pod.py` (17 s) and `validation/allen_cahn_gradient_flow.py` (16 s), PASS / FAIL lines, exit code 1 on a failure.

Heat (`heat_time_pod.png`), Allen-Cahn (`allen_cahn_gradient_flow.png`), wave (`wave_symplectic.png`), Burgers (`burgers_reduced_time_scheme.png`):

![heat](heat_time_pod.png)
![Allen-Cahn](allen_cahn_gradient_flow.png)
![wave](wave_symplectic.png)
![Burgers](burgers_reduced_time_scheme.png)

## A trained autoencoder against POD

`burgers_trained_autoencoder.py` (phase L, notes `src/scimba_jax/rom/notes/training_l.md`): the Burgers problem above, $r=3$ (the solution set has three coordinates $a,\nu,t$). The manifold is $\mathbf u=\mathbf B\,\phi(\mathbf z)$ with $\mathbf B$ the first 12 POD modes (fixed), $\phi:\mathbb R^3\to\mathbb R^{12}$ and the encoder $E:\mathbb R^{12}\to\mathbb R^3$ two tanh MLPs of one hidden layer of 32 (`FeatureManifold(decoder, modes, r=3, encoder=encoder)`). Both networks are trained together by the `Projector` (ENG), on the reconstruction of the 808 training states in POD coefficients, $\sum_j\|\phi(E(\mathbf c_j))-\mathbf c_j\|^2$, $\mathbf c_j=\mathbf B^T\mathbf X\mathbf u_j$ (the $\mathbf X$-norm of the decoded error):

```python
manifold = FeatureManifold(decoder, modes, r=3, encoder=encoder)
projector = coder_projector(manifold, coder_data(manifold, train))   # rom/training.py
trained, projector = project_learned(projector, 200)                 # ENG, one compiled scan
rom = ReducedModel.build(problem, None, train, manifold=trained, time_stride=2)   # ECSW on B
z = ReducedTimeScheme(rom, dt, "galerkin", 3).trajectories(test_mus, 0.0, 100)
```

The time model is the projected one of the manifold (Galerkin implicit Euler, 3 Newton iterations, ECSW fitted on $\mathbf B$); the POD ROM of 3 modes uses the same scheme and hyper-reduction. Output (CPU, `MPLBACKEND=Agg`, 29 s wall in all):

| | value |
|---|---|
| training | 1039 weights, 200 ENG epochs in 10.4 s (52 ms/epoch), loss 8.28e-01 -> 2.55e-08; 3 programs compiled at the first call (10.8 s), 0 at the second |
| error on unseen $\mu$, $r=3$ | POD 3.29e-03, autoencoder 4.93e-04 (6.7 times smaller) |
| online, 3 $\mu$ x 100 steps + decode | POD 1.73 ms, autoencoder 9.50 ms |

The online cost of this route is that of a POD of $n=12$ modes (4.74 ms for one Newton iteration, against 0.68 ms at $r=3$): the hyper-reduced system is assembled in the 12 features and pulled back by $\mathbf T=\partial\phi/\partial\mathbf z$; the network itself costs little (the same at 4 or 128 hidden units). The notes give the lever.

![autoencoder](burgers_trained_autoencoder.png)

## Training through the neural operator: a learned closure, an autoencoder ROM

Two scripts train a reduced model over several simulations as a neural operator: `ReducedPhysicNO` (`src/scimba_jax/rom/physic_no.py`; encoder = FOM initial state then ROM encode, propagator = the reduced flow, decoder = ROM decode then the FE space), whose `discrete_operator(keep="all")` returns the decoded rollout, trained by the `DiscreteBatchedProjector` on FOM trajectories: the loss is the error of the whole decoded ROM trajectory, and its gradient goes through the reduced time integration. The stages switch the `trainable=` gate of the slots (`encoder`, `propagator`, `decoder`); the stages outside the operator go through the `Projector` of `learned_rom_projector`. Both use the Burgers problem above with $\nu\in[0.003,0.01]$ (a steepening front), P1 on 128 cells, 10 training and 4 held-out $\mu$, the FOM by implicit Euler ($\Delta t=0.005$, 160 steps), the ROM with a step four times larger ($0.02$, 40 steps). Notes: `src/scimba_jax/rom/notes/training_l.md` (last section); doc_math page 12, section 2.

| file | model | stages | time |
|---|---|---|---|
| `burgers_learned_closure.py` | POD $r=4$ (ECSW), Galerkin field $F_r$ + MLP closure $c_\theta(\mathbf z,\mu)$ (`LearnedClosure`), implicit Euler | (1) offline: $c_\theta$ on the projected missing term $E(F(\mathbf u_j))-F_r(E(\mathbf u_j))$ (`"derivative"` loss, ENG); (2) end to end in the NO, `trainable={"propagator": True}` (ENG) | 80 s |
| `burgers_cnn_autoencoder_rom.py` | convolutional autoencoder on the 129 nodes, $r=3$ (`conv_autoencoder`), MLP latent field $F_\theta(\mathbf z,\mu)$ + RK4 (`LearnedReducedField`) | (1) autoencoder in the NO, `use_propagator=False`, encoder + decoder open (Adam); (2) latent field outside, coders frozen, $k$-step latent rollouts, $k=4,10,20$ (ENG); (3) end to end in the NO, every slot open (Adam) | 3.5 min |

Relative $L^2$ error over the trajectories, worst $\mu$ (CPU, `MPLBACKEND=Agg`; `--quick` runs a smaller case):

| `burgers_learned_closure.py` | train | held-out |
|---|---|---|
| POD-Galerkin | 3.89e-02 | 3.91e-02 |
| offline closure (stage 1) | 1.46e-02 | 1.70e-02 |
| fine-tuned closure (stage 2) | 9.40e-03 | 1.63e-02 |
| POD projection (floor) | 1.00e-02 | 1.64e-02 |

Stage 1: 356 weights, 200 ENG epochs, loss 7.36e-01 -> 1.33e-05, 1.0 s; stage 2: 100 ENG epochs on the decoded trajectories, loss 5.50e-05 -> 3.75e-05, 65 s.

| `burgers_cnn_autoencoder_rom.py` | train | held-out |
|---|---|---|
| autoencoder reconstruction (stage 1) | 1.04e-02 | 1.66e-02 |
| latent rollout against the encoded data (stage 2) | 1.91e-05 | 4.16e-03 |
| decoded rollout (stage 2) | 1.04e-02 | 1.70e-02 |
| decoded rollout (stage 3) | 7.59e-03 | 1.33e-02 |

Stage 1: 6040 weights, 8000 Adam epochs (cosine decay), loss 4.17e-01 -> 2.75e-05, 110 s; stage 2: 1347 weights, 3 x 100 ENG epochs, 44 s; stage 3: 7387 weights, 3000 Adam epochs, loss 1.60e-04 -> 1.22e-05, 38 s.

The offline closure closes the continuous reduced dynamics on the true reduced states: it cannot see the reduced time step. The end-to-end stage sees it, and on the training parameters it reaches the projection error of the basis, the floor of any model in that subspace. With the ROM step equal to the FOM step the offline closure is already at that floor and the end-to-end stage has nothing to gain (measured). Each script saves a figure next to it (error against time; snapshots of the FOM and of the ROM rollout).

For the autoencoder ROM, a discrete learned step (`LearnedReducedFlow`, an MLP increment) fitted on 4-step windows drifted over the 40 steps (decoded error 1.06e-01 on the training $\mu$), and ENG diverged on 10- or 20-step windows started from an untrained step. The continuous latent field advanced by RK4, fitted on growing windows, is the setting kept.

---

## Validation

The scripts in `validation/` validate the reduced model of problems linear in $u$ (`LinearROM`, `src/scimba_jax/rom/linear.py`), and `validation/nonlinear_diffusion.py` the hyper-reduced model of a nonlinear problem (`NonlinearROM`, section 7). Each script builds a `ParametricProblem` from a scimba scheme, runs `detect`, builds a POD (or greedy) basis from batched FOM solves, builds the reduced model offline and solves it online, then prints its measured tables and PASS/FAIL lines (exit code 1 on a failure). The numbers below are copied from the scripts' output (CPU, two threads, `nice -n 19`). The meshes are those of the quick examples (20x20 cells, 20x10 for Stokes), with the same matrix-free FOM solvers; the 1D case keeps its own constants.

| file | problem | what it validates | time |
|---|---|---|---|
| `validation/thermal_block.py` | thermal block, 3x3 conductivities, $\mathbb Q_2$ FEM | detect, POD decay, Galerkin vs projection, full basis, online time, weak greedy vs POD | 55 s |
| `validation/elasticity.py` | plane elasticity, $(E,\nu)$, $\mathbb Q_1$ FEM | shared vs monolithic bases at equal reduced unknowns | 19 s |
| `validation/stokes_supremizers.py` | Stokes channel, Taylor-Hood, $(\nu,U,c)$ | supremizers, reduced inf-sup constant | 70 s |
| `validation/dg_advection_diffusion.py` | DG advection-diffusion, velocity angle and speed | Galerkin vs LSPG, residual norms | 47 s |
| `validation/nonaffine_reaction_eim.py` | reaction $1/\lvert x-\mu\rvert$, $\mathbb Q_1$ FEM | detect (not affine), operator EIM error vs $(r,m)$ | 40 s |
| `validation/nonlinear_diffusion.py` | nonlinear diffusion, $\mathbb Q_1$ FEM | `NonlinearROM`: error vs $r$ and sample size (ECSW, DEIM, Q-DEIM, oversampled points, nonlinear-term DEIM), LSPG, online time vs $N$, learned weights, `tol` + `r_max` | 260 s |
| `validation/1d_diffusion_advection_prom.py` | 1D $-\mu u''+u'=\sin\pi x$ | converged FOM, `LinearROM` = reduced Galerkin solve | 16 s |

### Common setting

**Parametric problem.** `build(shared, mu)` returns an unsolved scheme (`EllipticFEscheme`, `EllipticSaddleScheme`, `EllipticDGscheme`) whose model carries $\mu$ as a `jnp` leaf, so a batch of parameters is one traced program. The residual is affine in the DOFs:

$$
\mathbf R_\mu(\mathbf u)=\mathbf A(\mu)\,\mathbf u+\mathbf r(\mu),
$$

with $\mathbf A$ assembled from the pointwise tangent $\mathbf D(\mu)$ and $\mathbf r$ from the flux $\mathbf N_0(\mu)$ at the zero DOFs (the Dirichlet lifting inside), both read at the quadrature points of the cells and faces.

**Detection.** `detect(problem, mus)` decides, and verifies by exact identities: linear in $u$ ($\mathbf D$ does not move with $\mathbf u$), $\mu$ in the operator, the right-hand side or the lifting, and per entity kind whether $\mathbf D$ and $\mathbf N_0$ are affine in $\mu$ (spectrum at round-off, held-out parameter interpolated to $10^{-8}$).

**Reduced model.** Snapshots $\mathbf u(\mu_j)-\mathbf u_g(\mu_j)$, a basis $\Phi$ orthonormal in the $L^2$ mass. Kind by kind the tangents are interpolated, exactly when affine:

$$
\mathbf D(\mu)\approx\mathbf D^0+\sum_{q=1}^{m}\theta_q(\mu)\,\Xi_q,\qquad
\mathbf N_0(\mu)\approx\mathbf N^0+\sum_{l=1}^{m'}\eta_l(\mu)\,Z_l ,
$$

so offline $\mathbf A_q^r=\Phi^T\mathbf A(\Xi_q)\Phi$ and $\mathbf b_l^r=\Phi^T\mathbf r(Z_l)$, and online $\theta(\mu)$, $\eta(\mu)$ are read at the magic points and

$$
\Big(\sum_q\theta_q(\mu)\mathbf A_q^r\Big)\mathbf a=-\sum_l\eta_l(\mu)\,\mathbf b_l^r
$$

is solved (Galerkin). LSPG minimises $\|\mathbf R(\Phi\mathbf a)\|_{\mathbf M^{-1}}$ through reduced normal equations summed from offline Gram tensors. The reduced field is $\mathbf u_g(\mu)+\Phi\mathbf a$.

**Errors.** "ROM" is $\max_\mu\|\mathbf u_{\mathrm{rom}}-\mathbf u\|_{L^2}/\|\mathbf u\|_{L^2}$ over the test parameters (FOM $\mathbf u$), "projection" the same for the $L^2$ projection of $\mathbf u$ on the span (the best possible). For a symmetric coercive problem the Galerkin solution is the best approximation of the span in the energy norm $\|\cdot\|_\mu$ of each parameter, so the "energy ratio" $\|\mathbf u-\mathbf u_{\mathrm{rom}}\|_\mu/\|\mathbf u-P\mathbf u\|_\mu$ is at most 1 by theory: the scripts check it.

Mathematical documentation: [reduced bases](../../../src/scimba_jax/rom/doc_math/01_reduced_bases.html), [basis construction](../../../src/scimba_jax/rom/doc_math/02_basis_construction.html), [hyper-reduction](../../../src/scimba_jax/rom/doc_math/03_hyper_reduction.html), [reduced models](../../../src/scimba_jax/rom/doc_math/04_reduced_models.html).

---

### 1. Thermal block

**Problem.** The classical thermal block on $(0,1)^2$ split into $3\times3$ subdomains $\Omega_b$:

$$
-\nabla\cdot(\mu_b\nabla u)=0\ \text{in }\Omega_b,\qquad \mu\,\partial_n u=1\ \text{(south)},\qquad u=0\ \text{(north)},\qquad \mu\,\partial_n u=0\ \text{(east, west)},
$$

with the 9 conductivities $\mu_b\in[0.1,10]$, log-uniform; 60 training and 20 test parameters.

**Method.** $\mathbb Q_2$ Lagrange on $20\times20$ cells (1681 DOFs, 1640 free), `EllipticFEscheme`, `LinearKrylov` (CG preconditioned by a multigrid V-cycle on $20\times20$, $10\times10$, $5\times5$ cells set up in each solve on that parameter's scheme, `per_solve(MG(hierarchy, setup=False))`: 12 iterations on average; 241 with the Jacobi diagonal of each scheme, 673 with the diagonal at $\mu_b=1$, and the multigrid of $\mu_b=1$ for every parameter does not converge). POD in the $L^2$ mass up to $r=24$; Galerkin `LinearROM`; a weak greedy (`WeakGreedy`, estimator $\|\mathbf R(\Phi\mathbf a)\|_{\mathbf M^{-1}}$ from the FOM residuals) of 16 modes.

**Results.** `detect`: linear, $\mu$ in the operator only, the cells' tangent affine with 9 terms (20000 of 90000 entries move, held-out parameter $2.0\cdot10^{-12}$, exact checks $3.9\cdot10^{-15}$). POD $s_i/s_0$: 1, 0.15, 0.13, 0.091, ..., $2.9\cdot10^{-3}$ ($i=16$), $9.8\cdot10^{-4}$ ($i=23$).

| $r$ | ROM | projection | $L^2$ ratio | energy ratio |
|---|---|---|---|---|
| 1 | 7.89e-01 | 4.70e-01 | 1.68 | 0.903 |
| 2 | 7.68e-01 | 4.40e-01 | 1.75 | 0.898 |
| 4 | 5.62e-01 | 2.00e-01 | 2.81 | 0.926 |
| 8 | 2.20e-01 | 7.12e-02 | 3.10 | 0.919 |
| 12 | 9.78e-02 | 2.56e-02 | 3.82 | 0.964 |
| 16 | 7.84e-02 | 1.67e-02 | 4.70 | 0.937 |
| 24 | 3.75e-02 | 6.92e-03 | 5.42 | 0.946 |

The energy ratio stays below 1 (Galerkin is the energy projection); the $L^2$ ratio is a constant of the contrast (up to 100). A full basis ($r=1640$) reproduces the FOM to $8.8\cdot10^{-12}$.

Online, $r=16$, $N=1681$, compiled, best of 5: one FOM solve (CG) 2.95 ms, one ROM solve 0.141 ms (21 times faster); a batch of 20, FOM 35.1 ms, ROM 0.139 ms (252 times faster). With the Jacobi diagonal of each scheme: FOM 3.76 ms and 72.4 ms; before it and the light online pytree: FOM 7.11 ms and 227 ms, ROM 0.236 ms and 0.211 ms. The ROM cost (9 magic cells and a $16\times16$ system) does not grow with $N$; under `vmap` the batched CG runs until its slowest member has converged.

| $r$ | greedy ROM | greedy projection | POD ROM |
|---|---|---|---|
| 1 | 9.73e-01 | 5.70e-01 | 7.89e-01 |
| 2 | 9.69e-01 | 5.21e-01 | 7.68e-01 |
| 4 | 8.26e-01 | 3.43e-01 | 5.62e-01 |
| 8 | 4.63e-01 | 1.39e-01 | 2.20e-01 |
| 12 | 1.87e-01 | 5.04e-02 | 9.78e-02 |
| 16 | 1.32e-01 | 4.08e-02 | 7.84e-02 |

The weak greedy (16 distinct picks, no FOM solve beyond the candidates') stays within a factor 2 of POD. 8/8 checks pass.

---

### 2. Linear elasticity: shared against monolithic bases

**Problem.** A cantilever, $-\nabla\cdot\sigma(\mathbf u)=\mathbf f$, $\sigma=2\mu_L\varepsilon(\mathbf u)+\lambda_L\operatorname{tr}\varepsilon(\mathbf u)I$, clamped on the west side, traction $(0.2,-1)$ on the east side, free elsewhere, $\mathbf f=(0,-0.5)$; $E\in[1,10]$, $\nu\in[0.05,0.45]$, 20 training and 10 test parameters.

**Method.** $\mathbb Q_1$ "field" space on $20\times20$ cells (882 DOFs, 840 free), `LinearKrylov` (CG preconditioned by a multigrid V-cycle set up in each solve on that parameter's scheme: 16 iterations on average, 222 with the Jacobi diagonal at $(E,\nu)=(5,0.25)$). Shared basis (default for a vector space): one scalar basis of $r$ modes for both components, $n=2r$ unknowns; monolithic (`structure="monolithic"`): $n$ vector modes.

**Results.** `detect`: affine with 2 terms ($\mu_L$, $\lambda_L$), held-out $7.2\cdot10^{-12}$, fixed right-hand side. The monolithic POD has numerical rank 7 ($s_6/s_0=4.6\cdot10^{-8}$, then at the $\sqrt{\varepsilon}$ floor): $\mathbf u=E^{-1}g(\nu)$ up to the FOM accuracy.

| $n$ | shared ROM | shared proj. | E ratio | mono ROM | mono proj. | E ratio | training energy left, shared / mono |
|---|---|---|---|---|---|---|---|
| 2 | 7.30e-01 | 3.36e-01 | 0.643 | 2.49e-03 | 2.40e-03 | 0.998 | 2.9e+05 |
| 4 | 2.17e-01 | 3.51e-02 | 0.999 | 1.26e-05 | 6.29e-06 | 0.846 | 9.0e+06 |
| 6 | 3.49e-02 | 1.17e-02 | 0.980 | 9.22e-07 | 3.06e-07 | 0.717 | 6.1e+09 |
| 8 | 2.55e-03 | 1.64e-03 | 0.949 | not built ($n>7$) | | | |
| 12 | 1.45e-04 | 8.74e-05 | 0.969 | not built | | | |

At equal $n$ the monolithic basis is the optimal $n$-dimensional space of the training set (Eckart-Young) and is orders of magnitude better here; the shared one keeps the component structure and costs half the modes. Galerkin is optimal in the energy norm for both (ratio $\le0.999$), within 6.2 of the projection in $L^2$ ($\nu$ up to 0.45). A full monolithic basis ($n=840$) reproduces the FOM to $3.3\cdot10^{-13}$. 6/6 checks pass.

---

### 3. Stokes channel: supremizers

**Problem.**

$$
-\nu\Delta\mathbf u+\nabla p=\mathbf f,\quad\nabla\cdot\mathbf u=0,\qquad \mathbf u=(4Uy(1-y),0)\ \text{(west)},\quad\mathbf u=0\ \text{(south, north)},\quad(\nu\nabla\mathbf u-pI)\mathbf n=0\ \text{(east)},
$$

$\mathbf f=(0,5e^{-((x-c)^2+(y-1/2)^2)/0.02})$, $(\nu,U,c)\in[0.5,2]\times[0.5,2]\times[0.2,0.8]$, 24 training and 8 test parameters.

**Method.** Taylor-Hood $\mathbb Q_2/\mathbb Q_1$ on $20\times10$ cells (1722 velocity and 231 pressure DOFs), `EllipticSaddleScheme`, `LinearKrylov` (MINRES with the block-diagonal preconditioner $\mathrm{diag}((\nu K)^{-1},\nu M_p^{-1})$: set up in each solve on that parameter's scheme, `per_solve(BlockSchurPreconditioner(...))`: one multigrid V-cycle on that parameter's velocity block, read off the solved operator, and eight Chebyshev steps on the pressure mass scaled by its viscosity; 92 iterations on average, 2204 without preconditioner). One POD block per space $(r_u,r_p)$; enrichment of the velocity block with the components of the supremizers $\mathbf X^{-1}B^T\psi$ of the pressure modes (`supremizer_enrichment`, $\mathbf X$ the energy product of the velocity block); reduced inf-sup constant $\beta_r$ (`inf_sup_constant`, minimum over 3 test parameters).

**Results.** `detect`: viscosity 1 affine operator term, inflow in the lifting, bump in the right-hand side; the bump's quadrature-point values span 18 dimensions to round-off over the training set (held-out verified), so the right-hand side takes 19 exact terms (with its constant part).

| pair | basis | $n_u$ | $\beta_r$ | error $u$ | error $p$ | proj. $u$ | proj. $p$ |
|---|---|---|---|---|---|---|---|
| (2, 4) | plain | 2 | 2.35e-04 | 2.67e+00 | 8.68e+03 | 2.77e-02 | 6.37e-03 |
| (2, 4) | supremizers | 10 | 2.98e-01 | 6.15e-03 | 6.47e-03 | 5.56e-03 | 6.37e-03 |
| (4, 4) | plain | 4 | 1.83e-01 | 2.37e-02 | 2.38e-02 | 1.99e-02 | 6.37e-03 |
| (4, 4) | supremizers | 12 | 2.98e-01 | 5.86e-03 | 6.47e-03 | 4.72e-03 | 6.37e-03 |
| (6, 6) | plain | 6 | 1.04e-02 | 2.27e-02 | 9.25e-01 | 8.82e-03 | 3.23e-04 |
| (6, 6) | supremizers | 18 | 2.98e-01 | 3.02e-03 | 3.26e-04 | 2.56e-03 | 3.23e-04 |
| (8, 8) | plain | 8 | 5.72e-04 | 2.10e-02 | 1.70e+01 | 2.74e-03 | 6.91e-05 |
| (8, 8) | supremizers | 24 | 2.98e-01 | 8.45e-04 | 6.94e-05 | 7.12e-04 | 6.91e-05 |

Without supremizers $\beta_r$ collapses for most pairs and the pressure error explodes; with them $\beta_r=0.30$ for every pair and the errors are within 1.24 of the projection errors. 4/4 checks pass.

---

### 4. DG advection-diffusion: Galerkin against LSPG

**Problem.** $-\nabla\cdot(0.05\nabla u)+\mathbf b\cdot\nabla u=1$, $u=0$ weakly on the boundary, $\mathbf b=s(\cos\theta,\sin\theta)$, $\theta\in[0,\pi]$, $s\in[0.2,1]$; 32 training and 10 test parameters.

**Method.** DG $\mathbb P_1$ on $20\times20$ cells (1600 DOFs), SIPG ($\sigma=6$) plus upwind flux, `EllipticDGscheme`, `LinearKrylov` (BiCGStab preconditioned by a DG multigrid V-cycle set up in each solve on that parameter's scheme, rediscretised coarse levels, cell block-Jacobi smoother: 10 iterations on average, 118 with the uniform block Jacobi, 16 with the multigrid of one parameter; BiCGStab is three times faster than GMRES with restart 30 on a batch). The same POD basis for Galerkin and LSPG ($\min\|\mathbf R(\Phi\mathbf a)\|_{\mathbf M^{-1}}$); the residual norm of both read online from the Gram tensors.

**Results.** `detect`: affine on every kind, cells 2 terms, interior faces 3, boundary faces 3 (the upwind $\tfrac12|\mathbf b\cdot\mathbf n|$ is affine in $s\cos\theta$, $s\sin\theta$, $s|\cos\theta|$ on a Cartesian mesh).

| $r$ | Galerkin | LSPG | projection | residual, Galerkin | residual, LSPG |
|---|---|---|---|---|---|
| 1 | 8.64e-01 | 7.66e-01 | 4.72e-01 | 1.51e+00 | 7.46e-01 |
| 2 | 5.68e-01 | 5.39e-01 | 2.65e-01 | 8.96e-01 | 6.08e-01 |
| 4 | 1.98e-01 | 3.29e-01 | 1.34e-01 | 4.51e-01 | 3.46e-01 |
| 8 | 5.21e-02 | 9.41e-02 | 3.50e-02 | 1.71e-01 | 1.22e-01 |
| 12 | 1.75e-02 | 4.55e-02 | 1.35e-02 | 7.49e-02 | 5.41e-02 |
| 16 | 1.02e-02 | 1.88e-02 | 7.70e-03 | 3.83e-02 | 3.01e-02 |
| 24 | 2.10e-03 | 4.60e-03 | 1.65e-03 | 1.22e-02 | 9.24e-03 |

(errors: max over the test parameters; residuals: mean.) LSPG has the smaller residual norm at every $r$ and every test parameter (70 pairs), as it minimises it; it minimises the residual, so from $r=4$ on its $L^2$ error is above Galerkin's (up to a factor 2.6). A full basis ($r=1600$) reproduces the FOM to $9.2\cdot10^{-11}$ with both, close to the $10^{-10}$ threshold (it was $7.4\cdot10^{-13}$ at $8\times8$ against a dense FOM solve). 4/4 checks pass.

---

### 5. Non-affine coefficient: operator EIM and empirical quadrature

**Problem.** $-\nabla\cdot((1+0.3y)\nabla u)+c(\mathbf x;\mu)u=1$, $u=0$ on the boundary, with the EIM benchmark coefficient (Grepl, Maday, Nguyen and Patera, 2007)

$$
c(\mathbf x;\mu)=\frac{1}{\sqrt{(x-\mu_0)^2+(y-\mu_1)^2}},\qquad\mu\in[-1,-0.01]^2,
$$

40 training and 10 test parameters.

**Method.** $\mathbb Q_1$ on $20\times20$ cells (441 DOFs, 361 free), `LinearKrylov` (CG, Jacobi diagonal at $\mu=(-0.5,-0.5)$). The cells' tangent is interpolated with $m$ terms (`hyper_reduction=OperatorEIM(m=m)`: POD of the training tangents, DEIM points, $m$ cells evaluated online). The empirical quadrature (`EmpiricalQuadrature(n_entities=...)`, ECSW): a subset of the cells with weights $w_e\ge0$ from a nonnegative least-squares fit of the reduced operator and right-hand side over the training parameters, the sampled cells evaluated online. Reference: the Galerkin ROM on the exact operator (`reduced_galerkin_solve`, no interpolation). "ROM" is the error against the FOM, "EIM" the distance to that reference.

**Results.** `detect`: linear, the cells' tangent not affine ($s_i/s_0$: 1, 0.19, 0.047, 0.026, ..., $3.1\cdot10^{-5}$ at $i=11$).

ROM error against the FOM:

| $r$ | exact operator | $m=1$ | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 6.46e-04 | 1.65e-02 | 6.65e-03 | 8.92e-04 | 6.45e-04 | 6.47e-04 | 6.46e-04 | 6.46e-04 | 6.46e-04 |
| 4 | 3.55e-05 | 1.68e-02 | 6.87e-03 | 6.87e-04 | 1.02e-04 | 3.52e-05 | 3.55e-05 | 3.55e-05 | 3.55e-05 |
| 8 | 7.30e-07 | 1.68e-02 | 6.89e-03 | 6.98e-04 | 9.76e-05 | 2.79e-06 | 7.38e-07 | 7.31e-07 | 7.30e-07 |
| 12 | 4.80e-08 | 1.68e-02 | 6.89e-03 | 6.99e-04 | 9.76e-05 | 2.69e-06 | 1.76e-07 | 4.79e-08 | 4.80e-08 |

Interpolation error (against the exact-operator ROM):

| $r$ | $m=1$ | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| 2 | 1.65e-02 | 6.66e-03 | 6.57e-04 | 9.63e-05 | 1.68e-06 | 1.53e-07 | 1.56e-08 | 8.91e-10 |
| 4 | 1.68e-02 | 6.87e-03 | 6.90e-04 | 9.76e-05 | 2.56e-06 | 1.61e-07 | 1.64e-08 | 9.43e-10 |
| 8 | 1.68e-02 | 6.89e-03 | 6.98e-04 | 9.76e-05 | 2.65e-06 | 1.65e-07 | 1.68e-08 | 9.54e-10 |
| 12 | 1.68e-02 | 6.89e-03 | 6.99e-04 | 9.76e-05 | 2.69e-06 | 1.67e-07 | 1.70e-08 | 9.78e-10 |

The interpolation error decreases with $m$ for every $r$ and hardly depends on $r$; the ROM error is the larger of the basis and interpolation errors, so $m$ has to grow with $r$.

Empirical quadrature, $r=8$, distance to the exact-operator ROM (one entity program per sampled cell, as one per magic point for the EIM):

| sampled cells | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| ECSW | 5.81e-01 | 2.09e-02 | 2.33e-06 | 3.15e-09 | 3.52e-09 |

The fit stops at about 120 cells (relative residual $2\cdot10^{-9}$). At the same number of entity programs the operator EIM is more accurate here ($1.7\cdot10^{-7}$ with 16, $9.5\cdot10^{-10}$ with 32): it interpolates one field, whereas the quadrature reproduces the 72 entries of the reduced operator and right-hand side; the quadrature needs no interpolable dependence on $\mu$, which a nonlinear problem requires. 4/4 checks pass.

⚠ A smooth coefficient such as $e^{\mu(x+y)}$, $\mu\in[0,3]$, is found numerically affine by `detect` (measured on $8\times8$ cells: spectrum at $10^{-10}$ after 9 terms over 20 parameters, held-out verified): it does not exercise the truncated interpolation.

---

### 6. 1D diffusion-advection

**Problem.** $-\mu u''+u'=\sin(\pi x)$ on $(0,1)$, $u(0)=u(1)=0$, exact solution known; $\mu_{\mathrm{train}}=\{0.01,0.05,0.1,0.2,0.5,1\}$, $\mu_{\mathrm{test}}=\{0.03,0.07,0.3\}$ (the former devel example, constants unchanged).

**Method.** $\mathbb P_1$ on 100 cells. FOM with the dense Jacobian (`matrix_free=False`): the default matrix-free Newton-Krylov (CG) does not converge for $\mu=0.01$ and $0.05$ on this non-symmetric system ($L^2$ errors $9.7\cdot10^{32}$ and $2.0\cdot10^{5}$, `converged=False` without raising). POD in the lumped $L^2$ mass, `LinearROM` (1 affine term), compared with `reduced_galerkin_solve` on the scheme's residual. One scheme constructor, `build(space, mu)` with `shared=variables`: the error against the exact solution is `l2_error` on `build(with_dofs(variables, dofs), mu)`, the scheme rebuilt on a copy of the variables holding the FOM DOFs.

**Results.** Every FOM solve converges (training and test, both batched through `ParametricProblem.solve_batch`; residuals $8\cdot10^{-16}$ to $10^{-14}$); errors against the exact solution $7.9\cdot10^{-3}$ ($\mu=0.01$) to $8.8\cdot10^{-5}$ ($\mu=1$). `LinearROM` equals the reduced Galerkin solve to $1.9\cdot10^{-15}$.

| $N_r$ | proj. $\mu=0.03$ | ROM | proj. $\mu=0.07$ | ROM | proj. $\mu=0.3$ | ROM |
|---|---|---|---|---|---|---|
| 1 | 1.30e-01 | 4.33e-01 | 6.34e-02 | 3.64e-01 | 3.32e-01 | 7.58e-01 |
| 2 | 4.12e-02 | 4.05e-01 | 5.84e-02 | 3.64e-01 | 8.00e-02 | 2.97e-01 |
| 3 | 3.06e-02 | 1.69e-01 | 4.00e-03 | 1.23e-02 | 7.68e-03 | 2.71e-02 |
| 4 | 1.34e-02 | 8.80e-02 | 3.93e-03 | 1.63e-02 | 3.48e-03 | 6.69e-03 |
| 5 | 7.11e-03 | 4.13e-02 | 1.07e-03 | 3.87e-03 | 6.09e-04 | 9.72e-04 |
| 6 | 4.67e-03 | 2.36e-02 | 4.14e-04 | 1.08e-03 | 4.40e-05 | 5.82e-05 |

The ratio ROM / projection reaches 9.8 at $\mu=0.03$: the Galerkin constant of this advection-dominated operator grows like $1/\mu$. The script saves `prom_1d_results.png` in the working directory. 5/5 checks pass.

---

### 7. Nonlinear diffusion: ECSW and DEIM of the residual

**Problem.**

$$
-\nabla\cdot\big((1+\mu_0u^2)\nabla u\big)=10\,\mu_1e^{-|x-(0.6,0.4)|^2/0.1}\ \text{in }(0,1)^2,\qquad u=\mu_2y\ \text{(west)},\quad u=0\ \text{(east)},\quad\partial_nu=0\ \text{(south, north)},
$$

$\mu\in[0.5,5]\times[0.5,2]\times[0,1]$, 32 training and 20 test parameters.

**Method.** $\mathbb Q_1$ on $20\times20$ cells (441 DOFs), `NLEllipticWeakForm`, FOM by Newton with matrix-free BiCGStab steps (`NewtonKrylov`; with the assembled Jacobian the batched FOM went over 3 GB at $30\times30$ cells), preconditioned by a multigrid V-cycle (Galerkin coarse operators of each parameter's scheme, `per_solve`) rebuilt at every Newton iterate. Mean (max) BiCGStab iterations per solve and 20 warm solves: $20\times20$, none 295 (398) 93 ms, coloured Jacobi rebuilt 223 (296) 78 ms, multigrid set up once 35 (64) 93 ms, rebuilt 17 (23) 66 ms; $40\times40$, none 573 (821) 496 ms, multigrid rebuilt 17 (23) 222 ms; 7 Newton iterations in every case. POD of the lifted snapshots; `NonlinearROM` with the training states (per parameter the projected snapshot and 3 unreduced Newton iterates from $\mathbf a=0$: 128 states). "unreduced" is the Galerkin ROM assembled on the whole mesh at every Newton iterate (the limit of every hyper-reduction).

**Results.** POD $s_i/s_0$: 1, 0.10, 1.7e-2, 5.2e-3, 2.3e-3, 1.0e-3, 2.6e-4, 2.0e-4 ($i=7$), 8.9e-6 ($i=12$).

| $r$ | projection | unreduced | ECSW $8r$ cells | DEIM $m=3r$ |
|---|---|---|---|---|
| 2 | 4.32e-02 | 4.53e-02 | 4.53e-02 | 6.21e-02 |
| 4 | 1.27e-02 | 1.39e-02 | 1.39e-02 | 1.41e-02 |
| 8 | 8.18e-04 | 8.62e-04 | 9.09e-04 | 8.57e-04 |
| 12 | 1.97e-04 | 2.57e-04 | 2.61e-04 | 2.58e-04 |

At $r=8$, against the sample size (distance to the unreduced ROM and error to the FOM; ECSW with every cell is the unreduced ROM to $1.2\cdot10^{-13}$):

| ECSW cells | NNLS residual | distance | error | Newton its |
|---|---|---|---|---|
| 12 | 1.2e-01 | 1.2e-01 | 2.23e-01 | 7 |
| 24 | 2.3e-02 | 1.0e-02 | 2.45e-02 | 6 |
| 48 | 1.3e-03 | 5.5e-04 | 1.37e-03 | 6 |
| 96 | 6.7e-06 | 7.1e-06 | 8.62e-04 | 6 |

| $m$ | DEIM cells | distance | error | its | Q-DEIM cells | distance | error | its |
|---|---|---|---|---|---|---|---|---|
| 16 | 57 | 2.2e+00 | 2.56e+00 | 30 | 52 | 9.5e-03 | 2.29e-02 | 8 |
| 24 | 86 | 1.3e-04 | 8.57e-04 | 6 | 82 | 1.8e-04 | 8.65e-04 | 6 |
| 32 | 112 | 6.3e-06 | 8.61e-04 | 6 | 106 | 1.6e-05 | 8.62e-04 | 6 |
| 48 | 162 | 2.8e-07 | 8.62e-04 | 6 | 155 | 3.1e-07 | 8.62e-04 | 6 |

With $m=2r$ the Galerkin DEIM system has spurious roots for some test parameters (DEIM: Newton stops at 30 iterations, error 2.6); from $m=3r$ every variant converges in 6 iterations. Two remedies, both options:

| $r=8$ | entity programs | distance | error | max Newton its | all converged |
|---|---|---|---|---|---|
| residual DEIM, $m=8$ | 32 | 4.6e+00 | 7.69e+00 | 30 | no (2 of 20) |
| residual DEIM, $m=16$ | 57 | 2.9e+00 | 1.19e+01 | 30 | no (2 of 20) |
| residual DEIM, $m=8$, 16 points (`n_points`) | 57 | 4.2e-03 | 1.13e-02 | 9 | yes |
| residual DEIM, $m=16$, 32 points | 112 | 9.9e-04 | 2.22e-03 | 6 | yes |
| residual DEIM, $m=24$, 48 points | 162 | 2.5e-05 | 8.62e-04 | 6 | yes |
| nonlinear term (`NonlinearTermDEIM`), $m=2$ | 21 | 3.5e-02 | 4.75e-02 | 7 | yes |
| nonlinear term, $m=4$ | 37 | 1.2e-02 | 1.97e-02 | 7 | yes |
| nonlinear term, $m=8$ | 65 | 8.7e-04 | 1.73e-03 | 6 | yes |
| nonlinear term, $m=16$ | 117 | 1.8e-04 | 8.89e-04 | 6 | yes |
| nonlinear term, $m=24$ | 173 | 3.4e-05 | 8.63e-04 | 6 | yes |
| nonlinear term + projected snapshots, $m=16$ | 123 | 6.0e-05 | 8.63e-04 | 6 | yes |

Oversampled points (gappy POD: the DEIM points of $p>m$ modes, the coefficients by least squares) remove the spurious roots at $m=n$ and $2n$. The classical DEIM (`NonlinearTermDEIM`: the residual split at the lifting, $\mathbf R(\mathbf u)=\mathbf r(\mathbf N_0)+\mathbf A(\mathbf D_0)\mathbf u+\mathbf R^{\mathrm{nl}}(\mathbf u)$, the linear part by the operator EIM, $\mathbf R^{\mathrm{nl}}$ interpolated from its values at the FOM solutions; the residual DEIM uses Newton states because the residual vanishes at the solutions) converges for every $m$, $m<n$ included; the entity programs count the magic entities twice (at the state and at the lifting). LSPG ($\min\|\mathbf R\|_{\mathbf M^{-1}}$, DEIM $m=24$, Gauss-Newton): error 2.04e-03 (8 iterations) against Galerkin 8.57e-04. Gradient in $\mu$ against central differences: $9.5\cdot10^{-11}$; vmap against the loop: $10^{-16}$. Learned weights (`LearnedQuadrature`, one hidden layer of 8): 24 cells, training loss 5.3e-2 to 3.7e-2, error 2.45e-2 to 2.16e-2; 48 cells, 1.6e-4 to 9.2e-5, error 1.37e-3 to 1.15e-3. A basis from `POD(tol=1e-6, r_max=16)` (rank 6, traced) gives the reduced solutions of the truncated basis to $10^{-12}$.

Online, $r=8$, 16 training parameters per mesh, compiled, best of 5 (ECSW 48 cells, DEIM $m=24$):

| cells | $N$ | FOM, 20 solves | ECSW, 20 | DEIM, 20 | ECSW, one | DEIM, one | ECSW error | DEIM error |
|---|---|---|---|---|---|---|---|---|
| 10x10 | 121 | 21.8 ms | 2.50 ms | 2.92 ms | 0.454 ms | 0.456 ms | 8.14e-04 | 7.63e-04 |
| 20x20 | 441 | 68.3 ms | 2.51 ms | 3.20 ms | 0.461 ms | 0.534 ms | 9.90e-04 | 1.21e-03 |
| 40x40 | 1681 | 231.3 ms | 2.45 ms | 3.18 ms | 0.465 ms | 0.557 ms | 1.14e-03 | 2.51e-03 |

The reduced cost does not grow with $N$ (largest over smallest 1.30) while the multigrid-preconditioned FOM's grows 11 times; the online program computes no value of size $N$. Each mesh runs in its own process (the memory of the other sections is not returned by the allocator: with it the $40\times40$ build went over 3 GB). 11/11 checks pass.

---

### See also

* `src/scimba_jax/rom/NOTES.md`: design notes and the bugs these examples found (boundary conditions out of key order, zero modes, held-out detection).
* `tests/test_jax/rom/`: the same problems at test size.
* `src/scimba_jax/rom/doc_math/05_nonlinear_models.html`: the mathematics of `NonlinearROM` and its hyper-reductions.
