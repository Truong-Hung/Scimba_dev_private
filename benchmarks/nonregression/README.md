# Non-regression control for the PINN benchmarks

This directory keeps a history of benchmark results and produces an HTML page
comparing any two of them, so that a scimba developer can tell whether a change
made the solvers slower or less accurate.

It reports **numbers only** -- loss and time, with absolute and relative deltas.
Curves are what `benchopt plot` is for; here the point is to read exact values
side by side.

**No pass/fail threshold is applied.** Deciding what counts as a regression is
left to a human, whom the page assists by flagging every reason a comparison
might be misleading.

## Quick look

    make demo

generates synthetic results and opens the report on them. They are clearly
labelled as synthetic; `make clean-fake` removes them and touches nothing else.

## Developer loop

    make bench-clean       # remove every previous result and cache
    make bench-test        # short benchmarks, both backends
    make archive-test      # store them under dev/<commit>/<machine>/, mode=test
    make show              # rebuild the report and open it
    git add results && git commit && git push    # the archive is kept in git

The archive is only shared once committed: `archive.py` writes into
`results/`, and nothing commits it for you. The same goes for
`results/releases.json` after `make attach` and `make confirm`.

**Start from `make bench-clean`** before a run meant for the archive. Each
family ends its `run` / `run_test` with a single `benchopt merge --keep last`
into `outputs/merged_results.parquet`, the file `archive.py` then picks up. But
that merge takes in *every* parquet present in `outputs/`, older runs included,
made with other code: without cleaning first, the archived file can mix
measurements of several versions, and nothing says so. Cleaning is kept a
separate step on purpose: the benchopt cache it removes is also what lets a
preempted cluster job resume without computing everything again.

`make bench` runs the full benchmarks instead (hours). Both delegate to
`benchmarks_<backend>/Makefile` (`make run` / `make run_test` there), which goes
through every family of that backend, skipping any without a Makefile or
without the target. `BACKENDS` and `FAMILIES` (default: all families) restrict
what runs:

    make bench-test FAMILIES=neural_operators BACKENDS=torch

`make help` lists every target.

## Attaching a run to a release

A release has no results of its own: it points at runs already archived
under `dev/<commit>`, the way a git tag points at a commit. The release
procedure is to bump the version on `develop`, merge `develop` into `main` and
tag `main`; a run is attached to the release in two steps that follow it:

    make bench-clean && make bench && make archive     # full run, at commit <commit>
    # bump the version to 1.3.5 on develop, then:
    make attach VERSION=1.3.5 FROM=<commit>            # checked against develop
    # merge into main, tag v1.3.5, then:
    make confirm VERSION=1.3.5                         # checked against the tag

`attach.py` records the attachment in `results/releases.json` (to be
committed after each step), and the report then shows the run as
`1.3.5 (release = dev/<commit>)` instead of a dev run, with
`not tagged yet` and a banner until it is confirmed. `attach` takes every run
of that commit, one entry per machine (`MACHINE=<machine>` for one only); a
release holds one commit per machine. Its reference is `develop`, or the tag
when it exists already (then no `confirm` is needed); `REF=<branch or commit>`
gives another one.

A run is refused when its numbers may not be those of the release:

* the reference does not hold the version (`__version__` in
  `src/scimba_common/version.py`): bump it first. This cannot be forced;
* the run was archived from a checkout with modified tracked files;
* it is a `test` run;
* the code it depends on differs between its commit and the reference:
  anything in `src/scimba_common`, `src/scimba_<backend>`, the family's
  benchmark directory, `benchmarks_<backend>/Makefile`, `benchmark_family.sh`,
  `pyproject.toml` or `uv.lock`, except the `__version__` line the bump
  changes. Other changes (documentation, other families, the other backend)
  do not matter.

`confirm` makes the same comparison between the reference of each waiting run
and the tag, which catches a commit on `develop` after the attachment or a fix
made on `main`. When it refuses, nothing is written.

`FORCE=1` goes on anyway and records the reasons with the attachment; the
report shows them in a banner. To undo an attachment, remove its entry from
`results/releases.json`.

## How results are stored

    results/<kind>/<label>/<machine>/<backend>/<benchmark>/*.parquet
                                                            metadata.json

* `kind` is `dev`, and the label the short hash of the commit checked out
  when archiving. A run becomes part of the official history when it is
  attached to a release (see above); the report says so when a run that is not
  takes part in a comparison. (`releases` directories, written by an earlier
  version of `archive.py`, are still read.)
* `benchmark` is the family directory inside `benchmarks_<backend>/` -- `pinns`
  today, `neural_operators` and others later. Families are discovered, not
  hardcoded: any directory holding an `objective.py` is picked up.
* `machine` is a slug such as `Darwin-arm64-10cpu`, derived from the system
  information benchopt records inside every result file. Timings are
  meaningless across machines, so comparisons are always made within one.
  On a GPU machine the slug names the GPU and the host CPU instead of the CPU
  count, e.g. `Linux-x86_64-NVIDIA_H100_80GB_HBM3-Intel_Xeon_Platinum_8468`:
  on a cluster the CPU count is the allocation, while two nodes with the same
  GPU but different CPUs do not time alike. `archive.py` refuses to archive a
  run whose rows come from more than one kind of machine (cluster jobs spread
  over different nodes, say).
* The parquet files are benchopt's own, copied unchanged, and are committed to
  git. The benchopt `__cache__` is **not** archived: it is large, and it is not
  what we compare. The parquet files are enough to draw the curves again:
  `benchopt plot` only needs them in an `outputs/` directory next to an
  `objective.py`, which may be empty.
* `metadata.json` adds what benchopt does not record: the commit, its date and
  whether tracked files were modified (untracked ones, such as the benchmark
  `outputs/`, do not count); the first and last `run_date` of the rows; the
  versions of Python and of the libraries the timings depend on (`software`:
  scimba, benchopt, numpy, scipy, then jax, jaxlib, its CUDA plugins, optax,
  equinox, or torch, and the CUDA runtime and cuDNN wheels). These are read
  when archiving, so **archive right after the run, from the same checkout and
  the same environment**. `archive.py` warns when the commit checked out is
  newer than the first result: the code that ran may not be the one the label
  names.

## Reading the report

Each side picks its **own** machine and version; A is the reference, B the
candidate, and the deltas read *B relative to A*. Both sides default to the
local machine and to its two most recent versions (falling back to whichever
machine has the most recent results, if nothing has been archived locally yet;
and to a single version when only one is archived there).

Selecting **two different machines** is allowed and useful -- comparing a
release against itself across hardware, say. The page then warns that the
**time columns are not comparable**: their deltas measure the hardware, not the
code. The loss columns stay meaningful.

Measurements are matched on `(backend, benchmark, dataset, solver, epochs)`.
Anything that does not match on both sides is shown as **data not available**
rather than silently compared -- this happens when

* the benchmark did not exist in one of the two versions;
* its configuration changed (hidden layer sizes, collocation points: benchopt
  stores dataset parameters inside the dataset name, so any change makes the
  entries distinct);
* it was not run with that epoch count, typically comparing a `test` run
  against a `full` one.

`epochs` is the number of optimisation epochs the solver was given -- benchopt's
`stop_val`, which the scimba solvers pass straight to `solve(epochs=...)`, so it
needs no conversion. Each point retrains from scratch. `runs A/B` is how many
repetitions (benchopt's `-r`) back each figure; loss and time are their
**median**, more robust than the mean to the one slow repetition a busy machine
produces.

Banners at the top of the page warn about mode mismatches, environment changes
(numpy, scipy, CUDA), GPU non-reproducibility, and how many entries could not be
matched.

## Failed runs

A solver that raises an exception or diverges does not make benchopt fail: it
prints the traceback, marks the solver `error` (or `diverged`), keeps going and
exits with 0, the failed solver simply having no row in the results. A crash
(segmentation fault, out-of-memory kill) ends the process instead. To catch
both, `benchmarks_<backend>/Makefile` runs each family through
`../benchmark_family.sh`, which

* keeps the family's output in `outputs/run.log` and its exit code in
  `outputs/run_exit`;
* runs the family's make with `-k`, so that a crash in one of its sub-targets
  does not prevent the others, and merges what was produced when the family's
  own final merge did not run;
* reads the failures from the log (`run_log.py`), prints them and counts the
  family as failed (`make bench` exits with an error, the SLURM `.status`
  says `FAILED`).

`archive.py` archives a failed run all the same, with what it produced (even
nothing), prints its failures on stderr, records them in `metadata.json`
(`run`) and keeps the log, without its progress lines, next to the results as
`run.log`. The report shows them as **FAILS**, with the reason: `error`,
`diverged`, `crashed` (the solver that was running when the process died), or
`run aborted` / `run incomplete` for the entries a stopped run did not reach;
and a banner lists the failed families. A family run directly from its own
directory, without `benchmarks_<backend>/Makefile`, has no run log: its
failures are unknown, and `archive.py` says so.

## Files

| File | Role |
| --- | --- |
| `common.py` | archive layout, machine identification |
| `archive.py` | copy a fresh benchopt run into the history |
| `attach.py` | attach archived runs to a release (`results/releases.json`) |
| `run_log.py` | read the failures of a family's run from its log |
| `report.py` | build the self-contained `report.html` |
| `make_fake_data.py` | synthetic results, to exercise the tooling |
| `check_report.js` | runs the page's JS under node and asserts on the output |
| `check_archive.py` | checks the machine naming, the refusal of mixed runs, the metadata and the attachments |
| `AGENTS.md` | notes for AI agents modifying this directory |

`make check` regenerates the synthetic results and runs the checks; see
`AGENTS.md` before changing anything here.
