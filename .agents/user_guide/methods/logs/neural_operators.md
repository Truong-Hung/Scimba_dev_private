# neural_operators: log

Append only, newest at the bottom. One entry per finding about a tool of this
method that holds independently of the model (performance, memory, compile
counts, CPU / GPU behaviour, options that pay or do not, traps). Model-specific
findings go to `models/<model>/log.md`.

## YYYY-MM-DD, <short title>

- Agent / task: <what was asked>
- Tool: <class / option, file path>
- Script or test: <path>, commit <hash>, command line
- Machine: <CPU model or GPU, backend, float32/float64>
- Measured: <times (set-up / compile / solve), memory, iterations, compile counts, before / after>
- Conclusion: <when to use it, when not>
- Doc fixes: <pages corrected, or "none">

The entries below were extracted from the maintainer's session notes (not fresh runs).

## 2026-11-04, physics-loss FNO: ENG in the batched projector, spatial subsampling

- Tool: `ContinuousBatchedProjector` (ex `PhysicNOProjector`) with ENG / MFENG / ANaGRAM, `points_per_model` (`numerical_solvers/batched_projectors.py`), `nodes_per_sample`, `DiscreteBatchedProjector`.
- Script or test: `fno_physics_eng_pretraining.py` (14 tests); commits 5a035ebed, 467174b81, ba3fbf213.
- Machine: not recorded, CPU.
- Measured: an FNO pre-trained on data then fine-tuned on ONE input with a physics loss was costly with SS-BFGS (physics FNO epoch 10-20x an MLP; small PINN 1e-2 in 0.6-0.9 s). ENG on adapters: out-of-distribution 1e-2 in 10-30 epochs; full FNO pre-training P=16878: ENG with 4 inputs per step 3.0e-4 vs Adam 2.3e-2 at 180 s (MFENG hit its CG cap). 2D FNO 32x32 (P=4094, non-representable solution, floor 9.6e-3): ENG ends at 1.1-1.5x the floor vs Adam 7x at 120 s. `points_per_model=n|{label:n}|None` (unbiased weights, default off): 256 points per input is 4.7x cheaper per step, memory 3.5 -> 1.5 GB. Hybrid DG tiny: ENG 1.0e-2 vs SS-BFGS 1.2e-2 on `DiscreteBatchedProjector`. DSGNAR / RATATAM are not wired.
- Conclusion: use ENG-type optimisers through the continuous projector for physics losses on neural operators.
- Doc fixes: none.

## 2026-11-04, discrete projector = data only, continuous = physics (decision) and a silent weight bug

- Tool: `AbstractBatchedProjector`, `DiscreteBatchedProjector` (alias `NOProjector`), `ContinuousBatchedProjector` (alias `PhysicNOProjector`), `GridEvaluation`.
- Script or test: commits 6205716fb, 3fb77c04a, 59d5aed52; full-batch equivalence 5e-10 (numbers move only through the mini-batch RNG stream). The aliases are re-exported in `no_projectors.py` and `physic_no_projectors.py`.
- Measured: bug fixed: `_memoised_losses_function` ignored weight VALUES (silent wrong weight, discrete projector only). Torch has no such projectors.
- Conclusion: Franck: physics terms are NOT put on `DiscreteBatchedProjector` (data losses only); a design note on physics terms for discrete fields in `numerical_solvers/NOTES.md` is to be marked "rejected". `GalerkinSolverOperator` default solver `NewtonSolver(max_iter=20, tol=1e-10)` (decision D1, 2026-10-31; before, `max_iter=1` returned one iterate for a nonlinear scheme while the implicit-function gradient assumed a root); `PhysicInformedFNO.encoder` grid shift of up to one cell fixed 2026-10-31.
- Doc fixes: none.
