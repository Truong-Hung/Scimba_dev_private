# Scimba user guide for agents

This folder is for an agent that **uses** scimba: it writes an example, an
application script, a benchmark or a study on top of the library. An agent
that **changes** the library reads `../architecture/` first (see
`../../AGENTS.md`), and then this folder for the user side.

The aim: after reading this file and two or three others, an agent knows what
scimba offers, where the relevant code and examples are, which numerical
choices worked best for its model, and it writes its script quickly with the
user API.

## Reading order

1. This file: rules, default choices, update duty.
2. `overview.md`: what the code contains, its base tools (`ScimbaPytree`,
   `trainable`, `ParamFunction`, approximation spaces, schemes, solvers,
   `Projector`) and where they live.
3. `models/<model>/choices.md`: what works best for the model at hand, with
   evidence. Read `log.md` of the same folder if `choices.md` does not cover
   the regime.
4. `methods/<method>.md`: the tools of the chosen method (bases, meshes,
   preconditioners, optimisers, performance options, traps, key files).
5. `examples_map.md`: the closest existing example; start from it.
6. `recipes.md`: minimal skeletons when no example is close.

The source code and its tests stay the reference. If a page here disagrees
with the code, trust the code and fix the page in the same task.

## Rules (all mandatory)

Sources: `CLAUDE.md` at the repository root, sections given in brackets.

1. **Write with scimba, never rewrite scimba** [Règle n° 1]. Domains,
   mappings, meshes, bases, weak forms and residuals as `ParamFunction`,
   schemes, solvers, projectors, error computation all come from the library.
   No hand-written quadrature loop, matrix assembly, Dirichlet elimination,
   Krylov loop or training loop in a script. If a brick is missing, say so and
   propose to add it to scimba with its test.
2. **User API only.** Examples use public classes: `Projector` and its batched
   variants, residuals, weak forms, schemes, `sample_projector`. Never private
   helpers (`_name`) or library-internal functions such as
   `nonlinear_approximation.numerical_solvers.sample_fits.project_values`
   called from an example.
3. **Learning goes through the `Projector`.** Fitting a network to data or to
   a residual is a `Projector` with a data or physics residual
   (`CollocDataResidual`, `InteriorResidual`...). No ad hoc optax / L-BFGS /
   `train_pytree` loop.
4. **Four questions before the first line** [Quatre questions]:
   is the quantity already an approximation space (then `evaluate`,
   `weights_of`, `projector`, `sample_projector`)? Must a network be fitted
   (then `Projector`)? Is it a field source (then a `ParamFunction` of `x`)?
   Does the integrator, solver or layer already exist (search
   `ode_approx`, `linear_approximation/solvers`, `networks`,
   `neural_operator`)? If an answer is unclear, ask the user.
5. **`trainable` is a gate** [Ce qui s'apprend]. Leaves are frozen unless the
   field that holds them declares `trainable(True)`; `trainable(obj, False)`
   freezes a whole subtree. Model data (coefficients, sources) stay frozen;
   an inverse problem declares its own trainable field in a user class.
6. **Performant solvers** in every example: multigrid by default, Schwarz when
   MG does not fit, never a plain unpreconditioned CG. Batch right-hand sides
   and parameters instead of looping in Python [Solveurs : tout se batche].
7. **Performance rules** [Performance : écrire vite du premier coup]: geometry
   and topology set-up outside traced code, no Python loop over cells, no
   recompilation per refinement level or per parameter value (parameters are
   pytree leaves, not static values).
8. **One run at a time** on the machine. `MPLBACKEND=Agg`, no plot windows,
   figures saved to files. Check memory before a heavy run (RSS under ~6 GB on
   a laptop). Estimate memory before raising a size: dense pieces (a dense
   coarse LU in MG, dense local Schwarz inverses, stored high-degree cell
   blocks) grow quadratically or worse; double the resolution only after a
   run at the current one has reported its peak memory.
9. **Tests are fast unit tests.** Convergence rates, high degrees, scaling
   studies go to `benchmarks/`, not to `tests/` [Tests].
10. **Code in English**, no em-dash, sober wording [Langue, Style]. New
    mathematics in the library gets a bilingual doc_math page.
11. **The user compares.** For solver or method studies, deliver a script with
    command line options (method, preconditioner, degree, resolution, device)
    that saves its results; run a baseline only, not a campaign, unless asked.

## When the user does not name a method

Start from `models/<model>/choices.md`. If the model folder is empty or the
regime is not covered, use these starting points and say which one you took:

| Problem | Default | Why |
| --- | --- | --- |
| Linear elliptic, meshable geometry, accuracy wanted | FEM Lagrange degree 2-3, MG-preconditioned Krylov | fastest error per second, compile time flat in refinement |
| Large 3D elliptic | FEM + MG with sparse direct coarse solve (FFI) | see `models/poisson/choices.md` |
| Indefinite wave problems (Helmholtz, harmonic Maxwell) | FEM + shifted-operator MG (low frequency) or Schwarz ORAS (high frequency) | see `models/helmholtz/choices.md` |
| Parabolic (heat, diffusion), stiff | FEM Lagrange degree 2-3 + Crank-Nicolson or SDIRK2, each stage solved by MG-preconditioned Krylov built on `scheme.stage_probe(t, dofsl)`, `rtol = 1e-3 dt^p` | see `models/heat/choices.md`, `methods/time_integration.md`, recipe g |
| Waves (second order in time) | FEM + Crank-Nicolson (energy conserving) | see `models/wave/choices.md` |
| Hyperbolic systems, shocks, advection-dominated | DG upwind or Riemann fluxes (FV for robust low order) | conservation and stability |
| Saddle points (Stokes, NS) | FEM mixed spaces with block preconditioner | inf-sup stable pairs |
| Many parameter queries with a solver at hand | ROM on top of FEM/DG | online cost independent of the mesh |
| Many inputs, a dataset exists | neural operator (FNO, DeepONet...) | |
| Parametric family (one network for all `mu`), dimension >= 3, no mesh, or a learned correction | PINN, ENG as baseline optimiser (at least for scalar problems) | where a PINN can win over a mesh method (Franck, 2026-11-30); see `methods/pinns.md` |
| Smooth solution, simple geometry, mesh-free | kernel collocation | |
| Kinetic equations (Vlasov) | Lagrangian PINN flows | |
| Inverse problems | differentiable FEM/DG solve with adjoint, or PINN with trainable coefficients | |

When the user names a method vaguely ("with neural networks", "fast"), map it
to the closest line above, state the choice, and keep the method switchable by
a CLI option when the cost is small.

## Duty at the end of every session: write what you learned

This applies to every agent session that touched numerics, whatever the task
(an example, a study, a benchmark, a bug fix, a performance pass, a library
feature). Before the final report:

1. **Per model.** Anything learned about solving a given PDE (a method, a
   preconditioner, a degree, a time step, a stabilisation that worked or
   failed, an error level, a cost) goes as one entry appended to
   `models/<model>/log.md`. Create the folder from `models/_template/` if the
   model is new.
2. **Per method.** Anything learned about a tool independently of the model
   (performance of an assembly path, memory of a solver, compile counts, a
   CPU / GPU difference, a preconditioner option that pays or does not, a
   trap) goes as one entry appended to `methods/logs/<method>.md` (format of
   `methods/logs/_template.md`).
3. **Docs.** A page of `methods/`, `overview.md`, `examples_map.md` or
   `recipes.md` found wrong or incomplete is fixed in the same session.
4. **Decisions and debates.** When a choice was argued with the user
   (method A against B, default solver, a performance pass that did or did
   not pay), log the options, the evidence on each side and the outcome, in
   the model log or the method log. The user moves the outcome to the
   "Decisions and trade-offs" section of `choices.md` or to the method page.
   Example: `models/navier_stokes/choices.md` (Newton + block PC against FAS);
   `methods/logs/fv.md` (`normal_flux` alone gave nothing, scalar Riemann
   solvers gave 1.2x to 2.6x).
5. **Report.** The final report ends with a "Logged" line listing the
   entries written (`models/helmholtz/log.md: ORAS k=160`), or
   "Logged: nothing new" when the session taught nothing. A missing "Logged"
   line means the session is not finished.

Method log names: `fem`, `dg`, `fv`, `collocation_kernels`, `pinns`,
`neural_operators`, `rom`, `time_integration`, `inverse`.
The commit is `git -C <scimba checkout> rev-parse --short HEAD` (plus "dirty"
if the tree has local changes).

Entry rules: append only, dated, with the script or test path, the commit,
the machine (CPU / GPU, float32 / float64) and numbers (error, iterations,
set-up / compile / solve times, memory). An entry without numbers and a path
is not valid. A script kept outside the repository (scratch directory) is said so in the entry; when the result is worth reproducing, the script goes to `examples/` or `benchmarks/` and the entry cites that path. Negative results are logged like positive ones. Interrupted
sessions log what they have measured so far.

Only the user, or an entry reproduced twice, moves a conclusion from a log
to the curated page (`models/<model>/choices.md`, or the method page for
`methods/logs/`). Agents may propose the change in their final report; they do
not rewrite `choices.md` on their own. Negative results ("X does not
converge for k > 20") are as useful as positive ones: log them.

If a page of `methods/` or `overview.md` was wrong or missing a tool you
needed, fix it in the same task and say so in the log entry.
