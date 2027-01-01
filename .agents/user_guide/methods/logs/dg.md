# dg: log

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

## 2026-10-26, DG implementation choices (decisions) and tracer leaks

- Tool: DG stored mass, `GMRES`, `BiCGSTAB`, `LinearKrylov` for pinned PIC fields, `Mesh.request_storage` quadrature tables.
- Script or test: commits 0982ea89d, bd20f15a0, 77de309ef, 8a86602eb (choices); eab242632 (enriched vmapped mu), 85abff9a8 (quadrature tables), a7879965f (block smoothers on DG containers).
- Machine: not recorded.
- Measured: stored DG mass default is the factorisation (Franck 2026-10-26), then automatic by condition number. A non-finite residual gives NaN DOFs at solve entry points; GMRES measures `||b - Ax||`; a BiCGSTAB breakdown restart fixed an inexact-Newton NaN on dg-taylor (JAX); `LinearKrylov` at 1e-9, cap 20 n, for pinned PIC fields. ORAS on DG Laplace = RAS (the penalty is already Robin). Tracer leaks (2026-10-29): `jax.jit(jax.vmap(solve_one))` on SW1D followed by a plain `solve_one(mu)` raised `UnexpectedTracerError` because a tracer leaked into the mesh storage through `TimeDiscreteDGscheme._mass_scheme -> _from_template -> mesh.request_storage`; quadrature tables built under a trace leaked into eager calls through jit caches (fixed 85abff9a8; mechanism in `src/scimba_jax/linear_approximation/quad/NOTES.md`). A "live" fast plan for closure-traced spaces also gave wrong results (2.5e-1).
- Conclusion: when a jitted vmapped solve followed by an eager one fails with a tracer error, look for traced values entering mesh or quadrature caches. The SW1D case was NOT fixed as of 2026-10-29; its current status is not verified.
- Doc fixes: none.
