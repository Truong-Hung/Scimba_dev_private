"""Read the failures of a benchmark family's run from its log.

benchopt keeps going when a solver raises an exception or diverges: it prints
the traceback, marks the solver ``error`` (or ``diverged``), saves the other
solvers' results and exits with 0, so the failed solver simply has no row in
the result file. A crash (segmentation fault, out-of-memory kill) ends the
process instead, and make reports it. Neither leaves any trace in the results,
so the family's log is where they are read from.

``benchmarks_<backend>/Makefile`` writes that log, ``outputs/run.log``, and
the exit code of the family's make, ``outputs/run_exit``, for every family it
runs; it calls this script right after, which prints the failures and exits
with 1 if there are any. ``archive.py`` records them in the metadata of the
archived run, where the report reads them.

The log is benchopt's terminal output, in which the solver lines read::

    <dataset name>
      |--<objective name>
        |--<solver name>: <status>

with the names exactly as in the result file's ``dataset_name`` and
``solver_name`` columns. A solver line left with a progress status
(``initialization``, a percentage) when its benchopt command ends is the one
that was running when the process died.

Usage::

    python run_log.py <family>/outputs/run.log
"""

import re
import sys
from pathlib import Path

LOG_NAME = "run.log"
EXIT_NAME = "run_exit"

#: benchopt statuses that mean the solver did not produce its results.
FAILED_STATUSES = ("error", "diverged", "interrupted")

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_OBJECTIVE = re.compile(r"^  \|--(?P<name>.+?)\s*$")
_SOLVER = re.compile(r"^    \|--(?P<name>.+?):\s+(?P<status>.*?)\s*$")
_PROGRESS = re.compile(r"^(initialization\b|\d+(\.\d+)?%)")
_MAKE_ERROR = re.compile(r"^make(\[\d+\])?: \*\*\* (?P<error>.*)$")
_COMMAND_START = "Benchopt is running!"


def clean_lines(text):
    """Split a log into lines, without colour codes nor trailing spaces."""
    return [_ANSI.sub("", line).rstrip() for line in re.split(r"[\r\n]", text)]


def parse(text, exit_code=None):
    """Find the failures in the log of one family's run.

    Args:
        text: the log, benchopt's and make's output.
        exit_code: the exit code of the family's make, or ``None`` if unknown
            (the run did not finish: killed, preempted).

    Returns:
        A dict with ``status`` (``"ok"``, ``"failed"`` or ``"incomplete"`` when
        there is no exit code), ``exit_code``, ``failures`` (one dict per
        failed solver run: ``dataset``, ``objective``, ``solver``, ``status``
        -- a benchopt status, or ``"crashed"`` -- and ``count``, the number of
        repetitions concerned) and ``make_errors`` (make's error lines, which
        name the signal of a crash, e.g. ``Segmentation fault``).
    """
    failures = {}
    make_errors = []
    dataset = objective = None
    previous = ""
    running = None  # the last solver line of the current command, if pending

    def record(key, status):
        failures[key + (status,)] = failures.get(key + (status,), 0) + 1

    def close_command():
        nonlocal running
        if running is not None:
            record(running, "crashed")
        running = None

    for line in clean_lines(text):
        if line == _COMMAND_START:
            close_command()
            dataset = objective = None
        elif match := _OBJECTIVE.match(line):
            dataset, objective = previous.strip(), match["name"]
        elif (match := _SOLVER.match(line)) and dataset is not None:
            key = (dataset, objective, match["name"])
            status = match["status"]
            if _PROGRESS.match(status):
                running = key
            else:
                running = None
                if status in FAILED_STATUSES:
                    record(key, status)
        elif match := _MAKE_ERROR.match(line):
            make_errors.append(match["error"])
        if line and not line.startswith(" "):
            previous = line
    close_command()

    entries = [
        {"dataset": d, "objective": o, "solver": s, "status": status, "count": n}
        for (d, o, s, status), n in failures.items()
    ]
    if exit_code is None:
        status = "incomplete"
    elif exit_code != 0 or entries:
        status = "failed"
    else:
        status = "ok"
    return {
        "status": status,
        "exit_code": exit_code,
        "failures": entries,
        "make_errors": make_errors,
    }


def read(outputs_dir):
    """Parse the run log a family's ``outputs/`` holds.

    Args:
        outputs_dir: the family's benchopt output directory.

    Returns:
        The dict of :func:`parse`, or ``None`` when there is no log: the
        family was not run through ``benchmarks_<backend>/Makefile``.
    """
    log = Path(outputs_dir) / LOG_NAME
    if not log.is_file():
        return None
    exit_file = Path(outputs_dir) / EXIT_NAME
    try:
        exit_code = int(exit_file.read_text().strip())
    except (OSError, ValueError):
        exit_code = None
    return parse(log.read_text(errors="replace"), exit_code)


def trimmed_log(text):
    """The log without benchopt's progress lines, to be kept with an archive.

    What remains is what explains a failure: the tracebacks, the final status
    of every solver and make's errors.
    """
    kept = []
    for line in clean_lines(text):
        match = _SOLVER.match(line)
        if match and _PROGRESS.match(match["status"]):
            continue
        if line:
            kept.append(line)
    return "\n".join(kept) + "\n"


def describe(run):
    """Human-readable lines listing the failures of a parsed run."""
    lines = []
    if run["status"] == "incomplete":
        lines.append("the run did not finish (no exit code: killed or preempted?)")
    elif run["exit_code"]:
        lines.append(f"make exited with code {run['exit_code']}")
    lines += [f"make: {error}" for error in run["make_errors"]]
    for failure in run["failures"]:
        times = f" (x{failure['count']})" if failure["count"] > 1 else ""
        lines.append(
            f"{failure['dataset']} / {failure['solver']}: "
            f"{failure['status']}{times}"
        )
    return lines


def main():
    """Print the failures of one run log; exit with 1 if there are any."""
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    outputs_dir = Path(sys.argv[1]).parent
    run = read(outputs_dir)
    if run is None:
        raise SystemExit(f"{sys.argv[1]}: no such log")
    if run["status"] == "ok":
        return
    print(f"{run['status'].upper()}:")
    for line in describe(run):
        print(f"    {line}")
    sys.exit(1)


if __name__ == "__main__":
    main()
