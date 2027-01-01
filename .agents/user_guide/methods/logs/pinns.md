# pinns: log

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

The entries below were extracted from the maintainer's session notes (not fresh runs); machine not recorded unless said.

## 2026-11-04, fine-tuning with adapters: measured results and traps (JAX)

- Agent / task: verified fine-tuning option (no paper campaign; the last-layer lstsq / VarPro phase was dropped, covered by `DeepBasis`).
- Tool: `fine_tune`, `merge_adapters`, `second_order_options` (`src/scimba_jax/nonlinear_approximation/fine_tuning/`); adapters LoRA, PiSSA, IA3 diag, VeRA, DoRA, OFT, spectral `lora_shared` / `tucker` / `modescale`.
- Script or test: `examples/examples_jax/fine_tuning/` (README with results), `laplacian_2d_square_fine_tuning`; commits 9ffc84f0f, 830611da9, d062fe945, ed0d0b0d2, 04ff0fcf9, b49fb82e5, ef7adc759, 9001c6ad2, 3e47199be.
- Measured: PINN Poisson 1185 -> 357 parameters, L2 0.117 -> 0.0497. ENG with eps 1e-4 on LoRA: L2 2.7e-4 vs 7.8e-3 with the default damping. ODE pendulum PiSSA r=4 (286 params) 1.38e-4 beats a full retrain (590 params, 2.98e-4). Parametric PINN (mu space), interior mu*: 100-200 adapter weights reach 1e-3 in 0.05-0.2 s vs the scratch PINN (957 params) 1.5 s (7-30x); edge mu*: no gain and small adapters (<= 198) can worsen the error (3.8e-2 vs 1.8e-2). Boundary layer eps*=0.015: r=4, 650 weights 1.1e-4 in 100 ENG epochs (3.1 s) vs scratch PINN 0.97 at 100 epochs and 1.3e-4 at 500 epochs (16 s). The fine-tune FNO example went from 700 s to 62 s.
- Conclusion: defaults chosen by the assistant on Franck's delegation: shared LoRA, `freeze_others=False` keeps targeted W/b frozen, merge only clears roles `fine_tune` added, separate `spectral_targets`. Traps: at the edge of the parameter range ENG with eps 1e-4 on very small adapters can degrade the solution (no best-iterate safeguard; a best-iterate / damping proposal was not launched); RATATAM / RATATAM-LM stagnate even on the full network (possible bug, not adapter specific); DoRA kernel 56 vs nominal 21 and OFT kernel 24 unexplained.
- Doc fixes: none.

## 2026-11-29, 3D PINN Navier-Stokes aneurysm: network size and transfer

- Tool: `BoxEmbedding` ("box"), WS-PINN, `fine_tune` (PiSSA / LoRA r4); gallery card `pinn_aneurysm_3d`.
- Script or test: scimba branch `feat/pinn-ns3d`, commits b0ca28cc2, 7e48ebf64, 31a4ab42b.
- Machine: not recorded, CPU.
- Measured: Franck's choice: network 5x16 (~1.2k parameters) for everything. Beltrami step 0: ENG 4x32 300 epochs 335 s, velocity error 6e-5..1e-3; 5x16 1000 epochs 223 s, 3e-4..6e-3. Step 2 WS-PINN with `BoxEmbedding`: velocity 2.7e-3, bulge 4.4e-3, p 5.3e-3. Step 3 transfer to stretch 1.3: full weights 98 s 2.2e-3, PiSSA / LoRA r4 58-60 s 2.2e-3, from scratch 267 s.
- Conclusion: transfer by adapters is ~4.5x cheaper than scratch here. Open: square / cross error patterns in z-sections (box embedding or the FEM O-grid core), near-wall layer r~0.99R |du| ~7e-3; FEM references lack the y=0 plane. Franck: no 3D error plots.
- Doc fixes: none.

## 2026-10-31, code audit: ScannedMLP trained 33 of 177 parameters (fixed)

- Tool: `ScannedMLP` (`src/scimba_jax/nonlinear_approximation/networks/scanned_mlp.py`).
- Script or test: commits 3a7814a63..e4eee50b3 (22-commit fix batch); `scan_weight = trainable(True)`, `scan_bias = trainable(True)` are now declared in the class.
- Measured: before the fix only the first and last layers trained ([8,8,8]: 33 of 177 parameters), so a PINN built on `ScannedMLP` before 2026-10-31 underperformed silently. Also fixed then: `AffineFlowLayer.log_abs_det_jacobian` (wrong for K=3,4) and the ICNN-invertible log-determinant returning 1.
- Conclusion: re-run any older `ScannedMLP` result. ENG scaling (Franck, documented): eta=1 is twice the Gauss-Newton step, eta=0.5 is Gauss-Newton (`optimizers/notes/core_and_native_optimizers.md`).
- Doc fixes: none.
