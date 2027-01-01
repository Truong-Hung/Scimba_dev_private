# Performance tracking

Wall times of a few reference set-ups, cold (an empty persistent compilation
cache) and warm (the cache the cold run filled), per phase, with the number of
XLA compilations and the iteration counts. Each run appends one JSON line per
case and mode to `records.jsonl` (date, commit, machine) and compares every
phase with the last record of the same machine: a phase more than 20 % (and
0.5 s) slower is flagged and the exit status is 1.

One command, from the repository root:

    python benchmarks/perf_tracking/track.py

Some cases only, or a comparison without recording:

    python benchmarks/perf_tracking/track.py disk-105k c1
    python benchmarks/perf_tracking/track.py --no-record --threshold 0.1

Cases:

- `disk-10k`, `disk-40k`, `disk-105k`: `benchmarks_jax/geometries_2d` row 4,
  five Nitsche patches of the O-grid disk, Q2, CG + mg-jacobi on 3, 4, 4
  levels (8 405, 47 045 and 105 125 DOFs). Reference of 2026-09-21/22 (30, 33 and 31 iterations):
  105 125 DOFs, 31 iterations, set-up 5.6 s, compile 1.1 s, solve 0.35 s.
- `c1`: `c1_container.py`, 6 x 6 cubic B-spline patches of regularity 1 with
  varied cell counts, glued C^1, MG on 2 levels: what a container of many
  patch shapes costs to set up.

The machine-independent part (compilation counts and iterations of small
set-ups) is asserted by `tests/test_jax/test_perf_regression.py`, which runs
with the test suite.

First record (2026-11-02, Apple CPU, 2 threads, `nice -n 19`): disk-105k cold
set-up 5.3 s, solves 1.2 / 0.3 s, 31 iterations (warm set-up 2.4 s); c1 cold
hierarchy 45 s, first solve 11 s, error 16 s, 13 iterations (warm 19 / 5 /
5 s).
