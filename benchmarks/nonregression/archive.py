"""Archive the result of a freshly run benchmark into the non-regression history.

Results are stored under::

    results/dev/<label>/<machine>/<backend>/<benchmark>/

labelled by the short commit hash. A run becomes part of the official history
once attached to a release (``attach.py``); until then the report says so when
it takes part in a comparison.

The machine is part of the path because timings are meaningless across
machines, and because a GPU makes results non-reproducible.

Benchmark families are discovered, not hardcoded: every directory holding an
``objective.py`` under ``benchmarks_<backend>/`` is archived, so adding
``benchmarks_jax/neural_operators`` is enough for it to be picked up here.

A family whose run failed (a solver raising an exception or diverging, a
crash) is archived all the same, with the failures read from its run log
(:mod:`run_log`) in its metadata: the report shows them as FAILS. They are
also printed here, on stderr.

Usage::

    python archive.py --mode test
    python archive.py --benchmark pinns
"""

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from benchopt.results import read_results

import run_log
from common import (
    BACKENDS,
    DEV,
    RESULTS_DIR,
    machine_details,
    machine_slug,
    machine_slugs,
)

BENCHMARKS_DIR = Path(__file__).parent.parent


def benchmark_families(backend):
    """Find the benchmark families available for a backend.

    A family is any directory under ``benchmarks_<backend>/`` that holds a
    benchopt ``objective.py``.

    Args:
        backend: ``"jax"`` or ``"torch"``.

    Returns:
        A sorted list of family names, e.g. ``["neural_operators", "pinns"]``.
    """
    root = BENCHMARKS_DIR / f"benchmarks_{backend}"
    if not root.is_dir():
        return []
    return sorted(
        path.name for path in root.iterdir() if (path / "objective.py").is_file()
    )


def outputs_dir(backend, benchmark):
    """Return the benchopt output directory of one benchmark family."""
    return BENCHMARKS_DIR / f"benchmarks_{backend}" / benchmark / "outputs"


def git(*args, default="", cwd=BENCHMARKS_DIR):
    """Run a git command in the repository, returning ``default`` on failure."""
    try:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return default


def working_tree_dirty(cwd=BENCHMARKS_DIR):
    """Tell whether tracked files differ from the commit.

    Untracked files are left out: the benchmark ``outputs/`` are untracked, so
    counting them would call every checkout that ran a benchmark dirty.
    """
    return bool(git("status", "--porcelain", "--untracked-files=no", cwd=cwd))


#: Distributions whose version is recorded with an archived run: the ones
#: every backend uses, then those of each backend, given as name prefixes so
#: that the CUDA plugins (``jax-cuda12-plugin``, ...) are caught too.
COMMON_SOFTWARE = ("scimba", "benchopt", "numpy", "scipy")
BACKEND_SOFTWARE = {
    "jax": ("jax", "optax", "equinox", "nvidia-cudnn", "nvidia-cuda-runtime"),
    "torch": ("torch", "nvidia-cudnn", "nvidia-cuda-runtime"),
}


def software_versions(backend):
    """Versions of Python and of the libraries a backend's timings depend on.

    benchopt only records numpy and scipy. They are read from the environment
    running this script, which must therefore be the one that ran the
    benchmarks.

    Args:
        backend: ``"jax"`` or ``"torch"``.

    Returns:
        A dict ``{name: version}``, ``python`` first, then the installed
        distributions matching :data:`COMMON_SOFTWARE` or the backend's
        prefixes, sorted by name. Missing ones are left out.
    """
    prefixes = BACKEND_SOFTWARE.get(backend, ())
    found = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if name in COMMON_SOFTWARE or name.startswith(prefixes):
            found[name] = dist.version
    return {"python": platform.python_version(), **dict(sorted(found.items()))}


def run_dates(frames):
    """First and last ``run_date`` of the rows, as ISO strings (or ``None``)."""
    columns = [frame["run_date"] for frame in frames if "run_date" in frame]
    dates = pd.to_datetime(pd.concat(columns)).dropna() if columns else []
    if len(dates) == 0:
        return None, None
    return (dates.min().isoformat(timespec="seconds"),
            dates.max().isoformat(timespec="seconds"))


def checkout_newer_than_run(commit_date, first_run_date):
    """Tell whether the commit checked out was made after the run started.

    The archive label is the commit checked out when archiving, not the one
    that ran: a ``git pull`` in between files the results under code that did
    not produce them. A commit made after the first result gives it away.

    Args:
        commit_date: committer date of ``HEAD``, ISO with a UTC offset, as
            ``git log --format=%cI`` prints it.
        first_run_date: the earliest ``run_date``, ISO without offset, in the
            local time of the machine that ran (benchopt's own format).

    Returns:
        ``True`` when the commit is newer; ``False`` otherwise, or when a date
        is missing.
    """
    if not commit_date or not first_run_date:
        return False
    commit = datetime.fromisoformat(commit_date).astimezone().replace(tzinfo=None)
    return commit > datetime.fromisoformat(first_run_date)


def scimba_version(default="unknown"):
    """Return the installed scimba version, whichever backend is importable."""
    for module in ("scimba_torch", "scimba_jax"):
        try:
            return __import__(module).__version__
        except (ImportError, AttributeError):
            continue
    return default


def default_label():
    """Pick the archive label: the short hash of the commit checked out."""
    return git("rev-parse", "--short", "HEAD", default="nogit")


MERGED_NAME = "merged_results.parquet"


def pick_parquets(backend, benchmark, select):
    """Return the parquet files to archive for one benchmark family.

    Args:
        backend: ``"jax"`` or ``"torch"``.
        benchmark: the family name, e.g. ``"pinns"``.
        select: ``"latest"`` to take the file holding the whole run --
            ``merged_results.parquet``, which the benchmark Makefiles (and
            ``benchmark_family.sh``, when a run failed) write with
            ``benchopt merge --keep last``, or else the most recent file -- or
            ``"all"`` to take every file present.

    Returns:
        A sorted list of :class:`~pathlib.Path`, empty if it was not run.
    """
    outputs = outputs_dir(backend, benchmark)
    found = sorted(outputs.glob("*.parquet"))
    if select == "latest" and found:
        if (outputs / MERGED_NAME).is_file():
            return [outputs / MERGED_NAME]
        return [max(found, key=lambda p: p.stat().st_mtime)]
    return found


class UnknownMachine(Exception):
    """A failed run without any result, whose machine cannot be told."""


def warn(message):
    """Print a message about a failed or doubtful run, on stderr."""
    print(message, file=sys.stderr)


def archive_one(backend, benchmark, kind, label, mode, select, results_dir, dry_run,
                machines=None):
    """Copy one backend/benchmark pair into the archive.

    A failed run is archived too, with what it produced (possibly nothing):
    the failures read from its log (see :mod:`run_log`) go into the metadata,
    where the report reads them, and the log, without its progress lines, is
    kept next to it as ``run.log``.

    Args:
        backend: ``"jax"`` or ``"torch"``.
        benchmark: the family name, e.g. ``"pinns"``.
        kind: ``"releases"`` or ``"dev"``.
        label: the version or commit naming this archive entry.
        mode: the benchmark size that was run, e.g. ``"full"`` or ``"test"``.
        select: which parquet files to take, see :func:`pick_parquets`.
        results_dir: root of the archive.
        dry_run: when true, report what would be written without writing it.
        machines: a dict ``{machine: details}`` of the machines of the
            families archived so far, completed here. A failed run without
            any result has no machine information of its own: it is filed
            under the machine of the others, when there is exactly one.

    Returns:
        The destination :class:`~pathlib.Path`, or ``None`` when there is
        nothing to archive.

    Raises:
        ValueError: when the rows were measured on more than one kind of
            machine (e.g. cluster jobs spread over different nodes): archiving
            them under one machine name would silently compare timings across
            hardware.
        UnknownMachine: when the run failed without any result and
            ``machines`` does not name a single machine.
    """
    name = f"{backend}/{benchmark}"
    run = run_log.read(outputs_dir(backend, benchmark))
    failed = run is not None and run["status"] != "ok"
    parquets = pick_parquets(backend, benchmark, select)
    if not parquets and not failed:
        print(f"  {name}: no result, skipped")
        return None

    frames = [read_results(p) for p in parquets]
    if frames:
        slugs = sorted({slug for frame in frames for slug in machine_slugs(frame)})
        if len(slugs) > 1:
            raise ValueError(
                f"{name}: the results come from {len(slugs)} kinds of "
                f"machine ({', '.join(slugs)}); run it again on a single kind of "
                "machine before archiving"
            )
        machine, details = machine_slug(frames[0]), machine_details(frames[0])
    elif machines is not None and len(machines) == 1:
        (machine, details), = machines.items()
    else:
        raise UnknownMachine(
            f"{name}: the run failed without producing any result, and the "
            "machine it ran on cannot be told from the other families"
        )
    if machines is not None:
        machines.setdefault(machine, details)
    destination = Path(results_dir) / kind / label / machine / backend / benchmark

    n_rows = sum(len(frame) for frame in frames)
    first_run, last_run = run_dates(frames)
    span = f" run from {first_run} to {last_run}" if first_run else ""
    print(
        f"  {name}: {len(parquets)} file(s), {n_rows} rows{span} -> {destination}"
    )
    if run is None:
        print(
            f"  note {name}: no run log, so failures are unknown (run it through "
            f"benchmarks_{backend}/Makefile to record them)"
        )
    elif failed:
        warn(f"  ERROR {name}: the run {run['status']}, archived as such:")
        for line in run_log.describe(run):
            warn(f"      {line}")
    commit_date = git("log", "-1", "--format=%cI", default=None) or None
    if checkout_newer_than_run(commit_date, first_run):
        print(
            f"  WARNING {backend}/{benchmark}: the commit checked out "
            f"({commit_date}) is newer than the first result ({first_run}), so "
            "it may not be the code that ran; ignore this if only the history "
            "changed (amend, rebase)"
        )
    if dry_run:
        return destination

    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for parquet in parquets:
        shutil.copy2(parquet, destination / parquet.name)

    metadata = {
        "kind": kind,
        "label": label,
        "backend": backend,
        "benchmark": benchmark,
        "machine": machine,
        "machine_details": details,
        "mode": mode,
        "date": datetime.now().isoformat(timespec="seconds"),
        "run_date_first": first_run,
        "run_date_last": last_run,
        "scimba_version": scimba_version(),
        "software": software_versions(backend),
        "git_commit": git("rev-parse", "--short", "HEAD", default=None) or None,
        "git_commit_date": commit_date,
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD", default=None) or None,
        "git_dirty": working_tree_dirty(),
        # None when the family was not run through benchmarks_<backend>/Makefile
        "run": run,
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if failed:
        log = outputs_dir(backend, benchmark) / run_log.LOG_NAME
        (destination / run_log.LOG_NAME).write_text(
            run_log.trimmed_log(log.read_text(errors="replace"))
        )
    return destination


def main():
    """Archive every requested backend and benchmark family."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label", default=None,
        help="defaults to the short hash of the commit checked out",
    )
    parser.add_argument(
        "--mode", default="full",
        help="which benchmark size was run, e.g. full or test",
    )
    parser.add_argument(
        "--backend", choices=[*BACKENDS, "both"], default="both",
        help="which backend's outputs to archive",
    )
    parser.add_argument(
        "--benchmark", default="all",
        help="a benchmark family name, or 'all' to archive every one found",
    )
    parser.add_argument("--select", choices=["latest", "all"], default="latest")
    parser.add_argument("--results", default=RESULTS_DIR, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    label = args.label or default_label()
    backends = BACKENDS if args.backend == "both" else (args.backend,)

    if working_tree_dirty():
        print("note: tracked files are modified; recording it in the metadata "
              "(such a run can only be attached to a release with --force)")

    print(f"archiving as {DEV}/{label} (mode={args.mode}):")
    pairs = []
    for backend in backends:
        families = benchmark_families(backend)
        if args.benchmark != "all":
            families = [f for f in families if f == args.benchmark]
        if not families:
            print(f"  {backend}: no benchmark family found")
        pairs += [(backend, benchmark) for benchmark in families]

    written = []
    refused = []
    machines = {}
    # A failed run without any result takes the machine of the others: it is
    # archived once they have all been seen.
    for attempt in ("first", "without results"):
        deferred = []
        for backend, benchmark in pairs:
            try:
                written.append(archive_one(
                    backend, benchmark, DEV, label, args.mode, args.select,
                    args.results, args.dry_run, machines,
                ))
            except ValueError as error:
                print(f"  REFUSED {error}")
                refused.append(f"{backend}/{benchmark}")
            except UnknownMachine as error:
                if attempt == "first":
                    deferred.append((backend, benchmark))
                else:
                    warn(f"  REFUSED {error}")
                    refused.append(f"{backend}/{benchmark}")
        pairs = deferred

    failed = [
        f"{backend}/{benchmark}"
        for destination in written if destination is not None
        for backend, benchmark in [destination.parts[-2:]]
        if (run_log.read(outputs_dir(backend, benchmark)) or {}).get("status")
        not in (None, "ok")
    ]
    if failed:
        warn(
            f"archived with failures, shown as FAILS in the report: "
            f"{', '.join(failed)}"
        )
    if refused:
        raise SystemExit(f"not archived: {', '.join(refused)}")
    if not any(written):
        raise SystemExit(
            "nothing archived: run a benchmark first (see the Makefile targets)"
        )
    if not args.dry_run:
        print("done; run `make report` to rebuild the comparison page, and "
              f"`make attach VERSION=<version> FROM={label}` once released")


if __name__ == "__main__":
    main()
