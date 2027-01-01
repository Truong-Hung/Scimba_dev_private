# Agent notes for `benchmarks/nonregression`

Entry point for an agent changing this directory. The repository-wide rules in
`/AGENTS.md` and `/CLAUDE.md` still apply -- in particular **all code, comments
and docstrings in English**, whatever the language of the prompt.

Read `README.md` first for what the tool does. This file records what is *not*
obvious from the code, and the mistakes that are easy to make here.

## What this directory is for

Archiving benchmark results across scimba versions and machines, and rendering
a table comparing any two of them. A human decides what counts as a regression;
the tool only lays out the numbers and flags what makes a comparison unsound.

Deliberate design constraints, all requested by the maintainer:

- **Tables of numbers, never plots.** `benchopt plot` already draws curves. The
  point here is reading exact loss and time values side by side.
- **No regression threshold.** Do not add pass/fail logic, a "regression
  detected" verdict, or a non-zero exit code on a worse loss. Show absolute and
  relative deltas and let the reader judge. Colours may indicate the *direction*
  of a change, nothing more. The one exception, also requested: a run that
  **failed** (exception, divergence, crash) is a fact, not a judgement on
  numbers. It is archived all the same and shown as FAILS; `archive.py` still
  exits with 0 for it.
- **No storage limit.** Every archived version is kept.
- **Simplicity over features.** One HTML file, no server, no JS framework, no
  build step.

## Invariants that are easy to break

- **`stop_val` is already a number of epochs. Do not transform it.**
  benchopt records the exact value passed to `Solver.run(stop_val)`
  (`runner.py`), and every scimba solver forwards it as
  `solve(epochs=stop_val)`. `get_next` doubles it, starting from 0, so the
  archived values are 0, 1, 2, 4, ... A `2**` conversion would be wrong; the
  `2**` in the benchmark Makefiles (`LOG2_NB_IT`) counts *curve points*, not
  epochs. The report column is therefore named `epochs` and displays the raw
  value.

- **Nothing may be PINN-specific.** Other families are coming
  (`benchmarks_<backend>/neural_operators/`, ...). Families are *discovered*:
  `archive.py` treats any directory holding an `objective.py` as one, and the
  archive path carries it. Never hardcode `pinns`.

- **The archive layout is a contract**, since paths are committed to git:

      results/<kind>/<label>/<machine>/<backend>/<benchmark>/*.parquet
                                                             metadata.json

  `archive.py` only writes `kind` = `dev` (labelled by commit hash);
  `releases` directories from earlier archives are still read. Changing the
  depth means changing `common.RUN_GLOB` and `make_fake_data.py` together.

- **A release is a pointer, never a copy.** `results/releases.json` attaches
  dev runs to a version (`attach.py`), and the report shows each such run as
  the release instead of a dev run. Do not copy parquet files into a release,
  nor rewrite `kind`/`label` in a run's `metadata.json`: the dev run stays the
  only source of its numbers. `attach.py` follows the release procedure
  (bump on `develop`, merge into `main`, tag): a run is attached against
  `develop` and confirmed against the tag later. It refuses a run whose code
  differs from the reference (the `__version__` line excepted), was dirty or
  ran in test mode; `--force` records the reasons in the entry, and the report
  must keep showing them, as it shows a release not confirmed yet.

- **Unmatched entries must stay visible.** Measurements are joined on
  `(backend, benchmark, dataset, solver, epochs)`. benchopt embeds dataset
  parameters inside `dataset_name`, so reconfiguring a benchmark yields a
  *different* key. Never normalise those keys to force a match: display
  "data not available". Silently comparing a 32-unit network against a 64-unit
  one is the failure mode this design exists to prevent.

- **The two sides of the comparison are independent** `(machine, version)`
  pairs, so runs from different machines can be put side by side. When the
  machines differ the report must keep saying that timings are not comparable;
  do not quietly drop that banner.

- **Figures are medians over repetitions, not means**, robust to the one slow
  repetition a busy machine produces. The count is shown in the `runs A/B`
  column; keep it visible if you change the aggregation.

- **Never delete real archived results.** `make_fake_data.py --force` removes
  only runs whose metadata carries `"fake": true`. Preserve that guard.

- **The benchopt `__cache__` is not archived**: large, and not what we compare.

- **A machine name must identify the hardware the timings depend on.** On a
  GPU machine it is the GPU model *and* the host CPU model (compilation runs
  on the CPU), read from benchopt's `version-cuda` and `system-processor`
  columns, never the CPU count, which on a cluster is the allocation. CPU-only
  names keep their `<os>-<arch>-<n>cpu` form, so existing archives keep their
  path. And a run whose rows disagree on the machine is refused by
  `archive.py`, not filed under its first row's name: cluster jobs can land on
  different kinds of node. `check_archive.py` covers both.

- **Failures are read from benchopt's terminal output**, the only place they
  appear: a solver that raises or diverges leaves no row and benchopt exits
  with 0. `run_log.py` parses that output (solver lines
  `    |--<solver>: <status>` under `<dataset>` and `  |--<objective>`, colour
  codes and `\r` included), so a benchopt upgrade that changes its format
  breaks the detection silently. `check_archive.py` holds a verbatim sample:
  refresh it from a real run when upgrading benchopt. The log only exists for
  families run through `benchmarks_<backend>/Makefile` (`../benchmark_family.sh`).

## Working on the report

`report.py` holds the page as one `PAGE_TEMPLATE` string formatted with
`str.format`, so **every literal brace in the CSS and JS is doubled** (`{{`,
`}}`). JS template literals therefore read `${{value}}`. Forgetting this gives
a `KeyError` or `IndexError` from `format`, pointing at the template rather
than at the real mistake.

All archived data is embedded as JSON and the table is rebuilt client-side, so
the drop-downs work on a `file://` page with no regeneration.

## Testing

There is no real data in CI, and running a benchmark takes hours, so the tool
is validated against synthetic results:

    make check      # regenerates fake data, builds the report, runs the checks

`make_fake_data.py` encodes each case the report must handle -- a loss
regression, a benchmark added later, a whole family added later, a changed
dataset configuration, a shorter `test` run, differing repetition counts, a GPU
machine, a failed dev run (an exception, a crash), releases made of attached
dev runs (one forced). `check_report.js` runs the
page's JavaScript under node with a minimal DOM stub and asserts on the
rendered markup and banners. `check_archive.py` checks the machine naming,
`archive.py`'s refusal of mixed runs, the metadata it writes, the reading
of failures from a run log and what `attach.py` accepts and refuses, on
hand-built system information, a sample log and throwaway git repositories.

If you add a behaviour, add the scenario that exercises it *and* the assertion.
node is optional: `make check` skips the JS half when it is absent, so do not
make it a hard dependency of anything else.

`pre-commit` excludes `benchmarks/`, so its hooks report "no files to check"
here. Run the linter directly instead:

    ruff check --isolated --select E,F,W,I,UP --line-length 88 *.py
