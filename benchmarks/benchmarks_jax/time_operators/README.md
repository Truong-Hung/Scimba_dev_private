# Time-operator benchmarks (plan `time_no`, phase 1a: the "before")

Harness for the composition of steps in time (`rollout_trajectory`, `self_compose`,
fine-tuning pendulum). Code measured: the current API.

    python run.py c1|c2|c3|c5 [--variant V] [--size tiny|full]
    python examples_reference.py [--timeout S] [script names]

- `tiny` checks the harness in seconds; `full` is the plan's sizes (idle machine only).
- Every record has `load_1min` and `timing_is_reference` (load <= 2). Compile counts,
  results and histograms do not depend on the load; timings do.
- One run at a time, one process per variant, `nice -n 19`, `MPLBACKEND=Agg`.
- `results/<date>_<size>.jsonl`: records of `run.py`; `results/examples_reference.jsonl`:
  per example script (compilations, program names, plotted-line summaries);
  `reference/`: primitive histograms (diagnostic).

Acceptance of a later change (user, 2026-11-04): results identical or equal to rounding,
compile counts not larger, time and memory not worse; the jaxpr may change if faster.
Guard: `tests/test_jax/ode_approx/test_rollout_perf_guard.py`.
