"""Checks of the machine naming, of archive.py's refusal of mixed runs, of the
metadata it records, and of the attachment of runs to releases (attach.py).

Runs without real benchmark results or a GPU: the system information benchopt
records is built by hand, and the releases are tags of a throwaway repository.
Part of ``make check``.
"""

import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

import archive
import attach
import report
import run_log
from common import load_releases, machine_slug, machine_slugs

# replaced by stubs below; kept to check the file choice itself
pick_parquets = archive.pick_parquets
outputs_dir = archive.outputs_dir

LAPTOP = {
    "platform": "Darwin",
    "platform-architecture": "arm64",
    "system-cpus": 10,
    "system-processor": "Apple M1 Pro",
    "version-cuda": None,
}
H100_INTEL = {
    "platform": "Linux",
    "platform-architecture": "x86_64",
    "system-cpus": 64,
    "system-processor": "Intel(R) Xeon(R) Platinum 8468 CPU @ 2.10GHz",
    "version-cuda": "NVIDIA H100 80GB HBM3: cuda_12.4",
}
H100_AMD = dict(
    H100_INTEL,
    **{"system-processor": "AMD EPYC 7543 32-Core Processor", "system-cpus": 128},
)

failures = 0


def check(name, cond, detail=""):
    global failures
    if cond:
        print(f"  ok   {name}")
    else:
        failures += 1
        print(f"  FAIL {name}{' -- ' + str(detail) if detail else ''}")


def frame(*rows):
    return pd.DataFrame(list(rows))


# --- machine names --------------------------------------------------------
slug = machine_slug(frame(LAPTOP))
check("a CPU machine keeps its former name", slug == "Darwin-arm64-10cpu", slug)

slug = machine_slug(frame(H100_INTEL))
check("a GPU machine is named after its GPU and host CPU",
      slug == "Linux-x86_64-NVIDIA_H100_80GB_HBM3-Intel_Xeon_Platinum_8468", slug)

slug = machine_slug(frame(H100_AMD))
check("same GPU, other CPU: another name",
      slug == "Linux-x86_64-NVIDIA_H100_80GB_HBM3-AMD_EPYC_7543", slug)

slug = machine_slug(frame(dict(H100_INTEL, **{"version-cuda": "12.4"})))
check("a GPU without recorded name falls back to the CPU count",
      slug == "Linux-x86_64-64cpu-cuda", slug)

# pandas turns missing values into NaN once rows are mixed
slug = machine_slug(frame(LAPTOP, H100_INTEL))
check("NaN is read as 'no GPU'", slug == "Darwin-arm64-10cpu", slug)

# --- homogeneity ----------------------------------------------------------
slugs = machine_slugs(frame(H100_INTEL, dict(H100_INTEL, **{"system-cpus": 32})))
check("CPU count of the allocation does not split a GPU machine",
      len(slugs) == 1, slugs)

slugs = machine_slugs(frame(H100_INTEL, H100_AMD))
check("two kinds of node are told apart", len(slugs) == 2, slugs)

# archive_one must refuse such a run before writing anything
archive.pick_parquets = lambda backend, benchmark, select: ["a.parquet", "b.parquet"]
fake = {"a.parquet": frame(H100_INTEL), "b.parquet": frame(H100_AMD)}
archive.read_results = lambda path: fake[path]
try:
    archive.archive_one("jax", "pinns", "dev", "abc", "test", "all", "/nonexistent",
                        dry_run=True)
    refused = False
except ValueError as error:
    refused = "2 kinds of machine" in str(error)
check("archive_one refuses results from two kinds of node", refused)

fake["b.parquet"] = frame(H100_INTEL)
destination = archive.archive_one("jax", "pinns", "dev", "abc", "test", "all",
                                  "/nonexistent", dry_run=True)
check("archive_one accepts a homogeneous run",
      destination is not None
      and "NVIDIA_H100_80GB_HBM3-Intel_Xeon_Platinum_8468" in str(destination),
      destination)

# --- metadata -------------------------------------------------------------
with tempfile.TemporaryDirectory() as repo:
    def run(*command):
        subprocess.run(command, cwd=repo, check=True, capture_output=True)

    run("git", "init", "-q")
    Path(repo, "tracked.py").write_text("a = 1\n")
    run("git", "add", "tracked.py")
    run("git", "-c", "user.name=check", "-c", "user.email=check@example.org",
        "-c", "commit.gpgsign=false", "commit", "-qm", "init")
    Path(repo, "outputs").mkdir()
    Path(repo, "outputs", "results.parquet").write_text("")
    check("untracked benchmark outputs do not make the tree dirty",
          not archive.working_tree_dirty(repo))
    Path(repo, "tracked.py").write_text("a = 2\n")
    check("a modified tracked file does", archive.working_tree_dirty(repo))

versions = archive.software_versions("jax")
check("the Python version is recorded first",
      next(iter(versions)) == "python"
      and versions["python"] == platform.python_version(), versions)
check("benchopt's version is recorded",
      versions.get("benchopt") == importlib.metadata.version("benchopt"), versions)
check("the jax backend records jax, when installed",
      importlib.util.find_spec("jax") is None or "jax" in versions, versions)
torch_versions = archive.software_versions("torch")
check("the torch backend does not record jax",
      not any(name.startswith("jax") for name in torch_versions), torch_versions)

check("a commit made after the first result is flagged",
      archive.checkout_newer_than_run("2026-09-30T10:00:00+02:00",
                                      "2026-09-01T09:00:00"))
check("an older commit is not",
      not archive.checkout_newer_than_run("2026-09-01T09:00:00+02:00",
                                          "2026-09-30T10:00:00"))
check("a missing date is not",
      not archive.checkout_newer_than_run(None, "2026-09-30T10:00:00"))

with tempfile.TemporaryDirectory() as tmp:
    files = [Path(tmp, "a.parquet"), Path(tmp, "b.parquet")]
    for path in files:
        path.write_bytes(b"")
    fake = {
        files[0]: frame(dict(H100_INTEL, run_date="2026-09-29T10:00:00.123456")),
        files[1]: frame(dict(H100_INTEL, run_date="2026-09-30T08:00:00.654321")),
    }
    archive.pick_parquets = lambda backend, benchmark, select: files
    archive.read_results = lambda path: fake[path]
    destination = archive.archive_one("jax", "pinns", "dev", "abc", "test", "all",
                                      Path(tmp, "results"), dry_run=False)
    meta = json.loads((destination / "metadata.json").read_text())
    check("the metadata records when the run started and ended",
          (meta["run_date_first"], meta["run_date_last"])
          == ("2026-09-29T10:00:00", "2026-09-30T08:00:00"), meta)
    check("the metadata records the software versions",
          meta["software"].get("python") == platform.python_version(),
          meta["software"])
    check("the metadata records the commit date and a boolean dirty flag",
          "git_commit_date" in meta and isinstance(meta["git_dirty"], bool), meta)

# --- failures read from the run log ----------------------------------------
# benchopt's output as benchmark_family.sh captures it through tee: colour codes,
# progress lines overwritten with \r, a traceback, then a crash that make
# reports. Solver names are those of the result file.
B, R, E = "\x1b[1;34m", "\x1b[1;31m", "\x1b[0m"
LOG = "\n".join([
    'benchopt run . -s "PINN" -d heat_1d',
    "Benchopt is running!",
    "heat_1d[n=2]",
    "  |--pinn",
    f"{B}    |--PINN[optimizer=Adam]:{E} initialization (1 / 2 reps)   \r"
    f"{B}    |--PINN[optimizer=Adam]:{E}   0.0% (1 / 2 reps)   \r"
    f"{B}    |--PINN[optimizer=Adam]:{E} \x1b[1;33mdone (not enough run){E}",
    f"{B}    |--PINN[optimizer=ENG]:{E} initialization (1 / 2 reps)   \r"
    "Traceback (most recent call last):",
    '  File "solver.py", line 3, in run',
    "ValueError: library bug",
    f"{B}    |--PINN[optimizer=ENG]:{E} {R}error{E}",
    f"{B}    |--PINN[optimizer=ENG]:{E} {R}error{E}",
    f"{B}    |--PINN[optimizer=SS-BFGS]:{E} {R}diverged{E}",
    'benchopt run . -s "PINN" -d malthus',
    "Benchopt is running!",
    "malthus",
    "  |--pinn",
    f"{B}    |--PINN[optimizer=Adam]:{E}  50.0% (1 / 2 reps)   \r"
    "make[1]: *** [run_test_malthus] Segmentation fault (core dumped)",
])
FIRST_COMMAND = LOG.split('benchopt run . -s "PINN" -d malthus')[0]
parsed = run_log.parse(LOG, exit_code=2)
found = {(f["dataset"], f["solver"], f["status"], f["count"])
         for f in parsed["failures"]}
check("an exception, a divergence and a crash are all read from the log",
      found == {("heat_1d[n=2]", "PINN[optimizer=ENG]", "error", 2),
                ("heat_1d[n=2]", "PINN[optimizer=SS-BFGS]", "diverged", 1),
                ("malthus", "PINN[optimizer=Adam]", "crashed", 1)}, found)
check("make's error line names the signal",
      parsed["make_errors"] == ["[run_test_malthus] Segmentation fault (core dumped)"],
      parsed["make_errors"])
check("a failing solver makes the run failed even when make succeeded",
      run_log.parse(FIRST_COMMAND, 0)["status"] == "failed")
clean = FIRST_COMMAND.replace(
    f"{R}error{E}", "done").replace(f"{R}diverged{E}", "done")
check("a run whose solvers all succeed is ok",
      run_log.parse(clean, 0) == {"status": "ok", "exit_code": 0, "failures": [],
                                  "make_errors": []})
check("a run without exit code is incomplete",
      run_log.parse(clean, None)["status"] == "incomplete")
trimmed = run_log.trimmed_log(LOG)
check("the kept log drops the progress lines, not the traceback",
      "%" not in trimmed and "initialization" not in trimmed
      and "ValueError: library bug" in trimmed and "\x1b" not in trimmed, trimmed)

with tempfile.TemporaryDirectory() as tmp:
    outputs = Path(tmp, "outputs")
    outputs.mkdir()
    for name in ("benchopt_run_1.parquet", "merged_results.parquet",
                 "benchopt_run_2.parquet"):
        (outputs / name).write_bytes(b"")
    archive.outputs_dir = lambda backend, benchmark: outputs
    chosen = pick_parquets("jax", "pinns", "latest")
    check("the merged file is archived, whatever the newest file",
          [p.name for p in chosen] == ["merged_results.parquet"], chosen)

    # a failed run: its failures go into the metadata, its log next to it
    (outputs / run_log.LOG_NAME).write_text(LOG)
    (outputs / run_log.EXIT_NAME).write_text("2\n")
    result = Path(tmp, "a.parquet")
    result.write_bytes(b"")
    archive.read_results = lambda path: frame(
        dict(H100_INTEL, run_date="2026-09-30T08:00:00"))
    archive.pick_parquets = lambda backend, benchmark, select: [result]
    destination = archive.archive_one("jax", "pinns", "dev", "abc", "test", "all",
                                      Path(tmp, "results"), dry_run=False)
    meta = json.loads((destination / "metadata.json").read_text())
    check("a failed run is archived with its failures",
          meta["run"]["status"] == "failed"
          and len(meta["run"]["failures"]) == 3, meta.get("run"))
    check("the log of a failed run is kept, without progress lines",
          (destination / "run.log").is_file()
          and "ValueError" in (destination / "run.log").read_text()
          and "%" not in (destination / "run.log").read_text())

    # a failed run that produced nothing: filed under the others' machine
    archive.pick_parquets = lambda backend, benchmark, select: []
    machines = {"Linux-x86_64-NVIDIA_H200-AMD_EPYC_9334": {"system-cpus": 64}}
    destination = archive.archive_one("jax", "kernel", "dev", "abc", "test",
                                      "latest", Path(tmp, "results"),
                                      dry_run=False, machines=machines)
    meta = json.loads((destination / "metadata.json").read_text())
    check("a failed run without results is filed under the others' machine",
          "NVIDIA_H200" in str(destination) and meta["run"]["status"] == "failed"
          and not list(destination.glob("*.parquet")), destination)
    try:
        archive.archive_one("jax", "kernel", "dev", "abc", "test", "latest",
                            Path(tmp, "results"), dry_run=True, machines={})
        told = False
    except archive.UnknownMachine:
        told = True
    check("... and refused when no other family tells the machine", told)

    (outputs / run_log.LOG_NAME).unlink()
    check("a run that was not run and has no log is skipped",
          archive.archive_one("jax", "kernel", "dev", "abc", "test", "latest",
                              Path(tmp, "results"), dry_run=True) is None)
archive.outputs_dir = outputs_dir

# --- attaching runs to a release --------------------------------------------
# A throwaway repository and archive: commits, branches, tags and archived runs
# (their metadata is all attach.py reads) are made by hand. The release
# procedure is followed: bump on develop, attach, then tag and confirm.
with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as res:
    def git(*command):
        return subprocess.run(
            ["git", "-c", "user.name=check", "-c", "user.email=check@example.org",
             "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *command],
            cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    def commit(path, text, tag=None):
        Path(repo, path).parent.mkdir(parents=True, exist_ok=True)
        Path(repo, path).write_text(text)
        git("add", path)
        git("commit", "-qm", path)
        if tag:
            git("tag", tag)
        git("branch", "-f", "develop", "HEAD")
        return git("rev-parse", "--short", "HEAD")

    def bump(version, tag=None, extra=""):
        return commit(attach.VERSION_FILE, f'"""scimba."""\n{extra}'
                      f'__version__ = "{version}"\n', tag=tag)

    def archived(label, machine="M1", backend="jax", benchmark="pinns",
                 commit=None, dirty=False, mode="full"):
        path = Path(res, "dev", label, machine, backend, benchmark)
        path.mkdir(parents=True)
        (path / "metadata.json").write_text(json.dumps({
            "kind": "dev", "label": label, "machine": machine,
            "backend": backend, "benchmark": benchmark, "mode": mode,
            "git_commit": commit or label, "git_dirty": dirty, "date": "2026"}))

    def refused(*args, **kwargs):
        try:
            attach.attach(*args, results_dir=res, repo=repo, **kwargs)
        except attach.AttachError as error:
            return str(error)
        return None

    def not_confirmed(version, **kwargs):
        try:
            attach.confirm(version, results_dir=res, repo=repo, **kwargs)
        except attach.AttachError as error:
            return str(error)
        return None

    def runs_of(version):
        return {(run["label"], run["machine"]): run
                for run in load_releases(res).get(version, {}).get("runs", [])}

    git("init", "-q")
    commit("src/scimba_jax/solver.py", "a = 1\n")
    c1 = bump("1.0.0", tag="v1.0.0")
    archived(c1)
    archived(c1, backend="torch")
    archived(c1, machine="GPU")
    check("a tag that does not exist is refused, even with --force",
          "no tag v9.9.9" in (not_confirmed("9.9.9", force=True) or ""))
    check("a reference at another version is refused, even with --force",
          "is at version 1.0.0, not 9.9.9" in (refused("9.9.9", c1, force=True)
                                               or ""))
    check("a commit without archived runs is refused",
          "no run archived" in (refused("1.0.0", "0000000") or ""))
    check("the runs of the tagged commit are attached, on every machine, "
          "confirmed at once",
          refused("v1.0.0", c1) is None
          and set(runs_of("1.0.0")) == {(c1, "M1"), (c1, "GPU")}
          and all(run["tag_commit"] == c1 and run["ref"] == "v1.0.0"
                  for run in runs_of("1.0.0").values()), load_releases(res))
    entry = runs_of("1.0.0")[(c1, "M1")]
    check("the entry lists the families attached and no forced reason",
          entry["families"] == ["jax/pinns", "torch/pinns"]
          and entry["forced"] == [], entry)
    check("attaching again replaces the entry",
          refused("1.0.0", c1) is None
          and len(load_releases(res)["1.0.0"]["runs"]) == 2)

    commit("docs/index.md", "doc\n")
    bump("1.0.1", tag="v1.0.1")
    check("the version bump and changes outside the code the runs depend on "
          "do not prevent attaching",
          refused("1.0.1", c1, machine="M1") is None
          and set(runs_of("1.0.1")) == {(c1, "M1")}, load_releases(res))

    commit("src/scimba_torch/solver.py", "b = 1\n")
    bump("1.0.2", tag="v1.0.2")
    error = refused("1.0.2", c1, machine="M1")
    check("a change in the torch sources prevents attaching the torch run only",
          error and "torch/pinns" in error and "jax/pinns" not in error
          and "src/scimba_torch/solver.py" in error, error)
    check("... and nothing is written", "1.0.2" not in load_releases(res))
    check("--force attaches it, recording the reason",
          refused("1.0.2", c1, machine="M1", force=True) is None
          and any("src/scimba_torch/solver.py" in reason
                  for reason in runs_of("1.0.2")[(c1, "M1")]["forced"]),
          load_releases(res).get("1.0.2"))
    before = git("rev-parse", "--short", "HEAD")
    after = bump("1.0.2", extra="import os\n")
    check("a change of the version file beyond the version line counts",
          attach.differing_files(before, after, ["src"], repo)
          == [attach.VERSION_FILE])
    # Back to the plain version file: unlike src/scimba_torch, which only the
    # torch family watches, src/scimba_common is watched by every family, so the
    # extra line would refuse every later attachment.
    bump("1.0.2")

    c4 = commit("src/scimba_jax/other.py", "c = 1\n")
    bump("1.0.3", tag="v1.0.3")
    archived("dirtyrun", commit=c4, dirty=True)
    archived("testrun", commit=c4, mode="test")
    archived("lost", commit="1234567")
    check("a run archived from a modified checkout is refused",
          "modified tracked files" in (refused("1.0.3", "dirtyrun") or ""))
    check("a test run is refused",
          "a test run, not a full one" in (refused("1.0.3", "testrun") or ""))
    check("a run whose commit is unknown is refused",
          "not in the repository" in (refused("1.0.3", "lost") or ""))
    archived(c4)
    check("another commit for a machine the release already holds is refused",
          refused("1.0.3", c4) is None
          and "already holds" in (refused("1.0.3", "dirtyrun", force=True) or ""))

    # the release procedure: the run, then the bump on develop and the
    # attachment against it, then the merge into main and the tag
    c5 = commit("src/scimba_jax/solver.py", "a = 2\n")
    archived(c5)
    bump("1.1.0")
    check("before the tag, a run is attached against develop, waiting for the tag",
          refused("1.1.0", c5) is None
          and runs_of("1.1.0")[(c5, "M1")]["ref"] == "develop"
          and runs_of("1.1.0")[(c5, "M1")]["tag_commit"] is None,
          load_releases(res).get("1.1.0"))
    check("... which must hold the version",
          "develop" in (refused("1.2.0", c5) or ""))
    check("confirming before the tag is refused",
          "no tag v1.1.0" in (not_confirmed("1.1.0") or ""))
    commit("docs/release.md", "notes\n", tag="v1.1.0")
    check("the tag is confirmed when only unrelated files changed since",
          not_confirmed("1.1.0") is None
          and runs_of("1.1.0")[(c5, "M1")]["tag_commit"] is not None,
          load_releases(res).get("1.1.0"))

    bump("1.2.0")
    check("the same run can be attached to a later release on develop",
          refused("1.2.0", c5) is None)
    commit("src/scimba_jax/late.py", "d = 1\n", tag="v1.2.0")
    error = not_confirmed("1.2.0")
    check("a code change between the attachment and the tag prevents confirming",
          error and "src/scimba_jax/late.py" in error, error)
    check("... and nothing is written",
          runs_of("1.2.0")[(c5, "M1")]["tag_commit"] is None)
    check("--force confirms it, recording the reason",
          not_confirmed("1.2.0", force=True) is None
          and runs_of("1.2.0")[(c5, "M1")]["tag_commit"] is not None
          and any("late.py" in reason
                  for reason in runs_of("1.2.0")[(c5, "M1")]["forced"]),
          load_releases(res).get("1.2.0"))

    c6 = git("rev-parse", "--short", "HEAD")
    archived(c6, machine="M2")
    bump("1.3.0")
    check("a run of the current code is attached to the bumped develop",
          refused("1.3.0", c6) is None)
    payload = report.collect(res)
    ids = {version["id"]: version for version in payload["machines"]["M1"]}
    check("the report shows an attached run as each release it is attached to",
          {"releases/1.0.0", "releases/1.0.1", "releases/1.0.2"} <= set(ids)
          and f"dev/{c1}" not in ids and "dev/dirtyrun" in ids, sorted(ids))
    check("the report names the run and the reasons it was forced",
          ids["releases/1.0.2"]["attached_from"] == f"dev/{c1}"
          and ids["releases/1.0.2"]["forced"]
          and not ids["releases/1.0.0"]["forced"], ids["releases/1.0.2"])
    on_m2 = {version["id"]: version for version in payload["machines"]["M2"]}
    check("the report tells a release waiting for its tag",
          on_m2["releases/1.3.0"]["pending"].startswith("develop ")
          and not ids["releases/1.1.0"]["pending"], on_m2)

print(f"\n{failures} FAILURE(S)" if failures else "\nall checks passed")
sys.exit(1 if failures else 0)
