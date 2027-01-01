"""Attach archived runs to a scimba release, then confirm them against its tag.

A release has no results of its own: it points at runs already archived under
``results/dev/<commit>/``, the way a git tag points at a commit. The
attachments are kept in ``results/releases.json``::

    {
      "1.3.5": {
        "tag": "v1.3.5",
        "runs": [
          {"label": "48a4234b", "machine": "Darwin-arm64-8cpu",
           "commit": "48a4234b", "families": ["jax/pinns"],
           "attached": "2026-10-20T10:00:00",
           "ref": "develop", "ref_commit": "5678ef01",
           "tag_commit": null, "forced": []}
        ]
      }
    }

and the report shows each such run as the release, in place of the dev run.

This follows the release procedure: the version is bumped on ``develop``,
``develop`` is merged into ``main``, and ``main`` is tagged. So a run is
attached in two steps:

1. ``attach``, against a *reference* whose code says it is the version
   (``__version__`` in :data:`VERSION_FILE`): by default the tag
   ``v<version>`` if it exists already, ``develop`` otherwise. Done against
   ``develop`` right after the bump, the attachment waits for the tag
   (``tag_commit`` is ``null``), and the report says so.
2. ``confirm``, once the tag exists: what changed between the reference and
   the tag (a commit on ``develop`` before the merge, a fix made on ``main``)
   is checked the same way, for every run of the release still waiting.

A run is attached, and confirmed, only when its numbers are those of the
release:

* the reference (the tag, for ``confirm``) holds the version; this one cannot
  be forced;
* the run was archived from a clean checkout (``git_dirty`` false), so that
  its commit says which code ran;
* it is a full run, not a ``test`` one;
* the code it depends on is the same at its commit and at the reference (at
  the reference and at the tag, for ``confirm``): no difference in
  ``src/scimba_common``, ``src/scimba_<backend>``, the family's benchmark
  directory and Makefiles, ``pyproject.toml`` or ``uv.lock`` (see
  :func:`watched_paths`), except for the ``__version__`` line, which the bump
  changes. Other changes (documentation, other families, the other backend)
  do not matter.

``--force`` goes on anyway and records each reason it was needed in the
entry; the report shows them. All the runs of one commit on one machine are
attached together, and a release holds one commit per machine: attaching
another one for the same machine is refused, remove the former entry from
``results/releases.json`` first.

Usage::

    python attach.py 1.3.5 48a4234b [--ref REF] [--machine SLUG] [--force] [--dry-run]
    python attach.py --confirm 1.3.5 [--force] [--dry-run]
"""

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

from archive import git
from common import DEV, RESULTS_DIR, iter_runs, load_releases, save_releases

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The file whose ``__version__`` is the scimba version (``pyproject.toml``
#: reads it from there).
VERSION_FILE = "src/scimba_common/version.py"
VERSION_LINE = re.compile(r"""^__version__\s*=\s*["']([^"']*)["']""", re.MULTILINE)

#: The reference an attachment is checked against when the tag does not exist.
DEFAULT_REF = "develop"


class AttachError(Exception):
    """A run that cannot be attached to the release, even with ``--force``."""


def normalize_version(version):
    """Return the version without a leading ``v``: ``v1.3.5`` gives ``1.3.5``."""
    return version[1:] if version.startswith("v") else version


def watched_paths(backend, benchmark):
    """Paths whose changes alter the results of one benchmark family.

    Args:
        backend: ``"jax"`` or ``"torch"``.
        benchmark: the family name, e.g. ``"pinns"``.

    Returns:
        A list of paths relative to the repository root.
    """
    return [
        "src/scimba_common",
        f"src/scimba_{backend}",
        f"benchmarks/benchmarks_{backend}/{benchmark}",
        f"benchmarks/benchmarks_{backend}/Makefile",
        "benchmarks/benchmark_family.sh",
        "pyproject.toml",
        "uv.lock",
    ]


def resolve(ref, repo):
    """Return the short hash of a commit, or ``None`` if ``repo`` lacks it."""
    return git("rev-parse", "--short", "--verify", "--quiet", f"{ref}^{{commit}}",
               default=None, cwd=repo) or None


def version_at(ref, repo):
    """Return the scimba version the code holds at ``ref``, or ``None``."""
    match = VERSION_LINE.search(
        git("show", f"{ref}:{VERSION_FILE}", default="", cwd=repo))
    return match and match.group(1)


def differing_files(old, new, paths, repo):
    """The files of ``paths`` that differ between two commits.

    A change of the ``__version__`` line alone, which the version bump makes,
    does not count.

    Args:
        old: a commit.
        new: another commit.
        paths: the paths to compare, relative to the repository root.
        repo: the git repository.

    Returns:
        The sorted list of the files that differ.
    """
    changed = git("diff", "--name-only", old, new, "--", *paths,
                  cwd=repo).splitlines()
    if VERSION_FILE in changed:
        lines = [line for line in git("diff", "-U0", old, new, "--", VERSION_FILE,
                                      cwd=repo).splitlines()
                 if line[:1] in ("+", "-") and line[:3] not in ("+++", "---")]
        if all(VERSION_LINE.match(line[1:]) for line in lines):
            changed.remove(VERSION_FILE)
    return sorted(changed)


def code_problems(family, old, new, repo):
    """The reason, if any, why the code of a family differs between commits.

    Args:
        family: ``"<backend>/<benchmark>"``.
        old: the commit the comparison starts from.
        new: the commit it ends at, e.g. ``"v1.3.5"``.
        repo: the git repository.

    Returns:
        A list of at most one sentence.
    """
    backend, benchmark = family.split("/")
    changed = differing_files(old, new, watched_paths(backend, benchmark), repo)
    if not changed:
        return []
    shown = ", ".join(changed[:5]) + (", ..." if len(changed) > 5 else "")
    return [f"{family}: {len(changed)} file(s) differ between {old} and "
            f"{new}: {shown}"]


def run_problems(run, ref, repo):
    """The reasons why a run's numbers may not be those of the release.

    Args:
        run: a metadata dict as returned by :func:`common.iter_runs`.
        ref: the reference holding the release's code, e.g. ``"develop"``.
        repo: the git repository the commits belong to.

    Returns:
        A list of sentences, empty when the run can be attached as is.
    """
    name = f"{run['backend']}/{run['benchmark']}"
    problems = []
    if run.get("git_dirty") is not False:
        problems.append(f"{name}: archived from a checkout with modified tracked "
                        "files, so its commit does not say which code ran")
    if run.get("mode") != "full":
        problems.append(f"{name}: a {run.get('mode')} run, not a full one")
    commit = run.get("git_commit")
    if not commit or resolve(commit, repo) is None:
        problems.append(f"{name}: its commit ({commit}) is not in the repository")
        return problems
    return problems + code_problems(name, commit, ref, repo)


def check_version(version, ref, repo):
    """Make sure the code at ``ref`` holds ``version``.

    Args:
        version: the release, e.g. ``"1.3.5"``.
        ref: a branch, tag or commit.
        repo: the git repository.

    Returns:
        The short hash of the commit ``ref`` points at.

    Raises:
        AttachError: when ``ref`` does not exist or holds another version.
    """
    ref_commit = resolve(ref, repo)
    if ref_commit is None:
        raise AttachError(f"no {ref} in the repository")
    found = version_at(ref, repo)
    if found != version:
        raise AttachError(
            f"{ref} ({ref_commit}) is at version {found}, not {version}: bump the "
            f"version in {VERSION_FILE} first, or give the reference holding it")
    return ref_commit


def attach(version, label, machine=None, ref=None, force=False, dry_run=False,
           results_dir=RESULTS_DIR, repo=REPO_ROOT):
    """Attach the runs archived under ``dev/<label>`` to a release.

    Args:
        version: the release, e.g. ``"1.3.5"`` (or ``"v1.3.5"``).
        label: the label of the dev runs, i.e. their short commit hash.
        machine: attach only the runs of this machine; ``None`` for all.
        ref: the reference holding the release's code; ``None`` for the tag
            ``v<version>`` if it exists, :data:`DEFAULT_REF` otherwise.
        force: attach despite the problems :func:`run_problems` finds,
            recording them in the entry.
        dry_run: when true, check without writing ``releases.json``.
        results_dir: root of the archive.
        repo: the git repository holding the commits and the tag.

    Returns:
        The entries written (or that would be), one per machine.

    Raises:
        AttachError: when the reference does not hold the version, when no
            run is archived under ``label``, when another commit is already
            attached for the machine, or when a run has problems and
            ``force`` is false.
    """
    version = normalize_version(version)
    tag = f"v{version}"
    if ref is None:
        ref = tag if resolve(tag, repo) else DEFAULT_REF
    ref_commit = check_version(version, ref, repo)
    tag_commit = resolve(tag, repo) if ref == tag else None

    runs = [run for run in iter_runs(results_dir)
            if run["kind"] == DEV and run["label"] == label
            and machine in (None, run["machine"])]
    if not runs:
        where = f" on {machine}" if machine else ""
        raise AttachError(f"no run archived as {DEV}/{label}{where}")

    releases = load_releases(results_dir)
    release = releases.get(version, {"tag": tag, "runs": []})
    by_machine = {}
    for run in runs:
        by_machine.setdefault(run["machine"], []).append(run)

    entries, refused = [], []
    for slug, machine_runs in sorted(by_machine.items()):
        for other in release["runs"]:
            if other["machine"] == slug and other["label"] != label:
                raise AttachError(
                    f"{version} already holds {DEV}/{other['label']} for {slug}: "
                    f"remove that entry from {results_dir}/releases.json first")
        machine_runs.sort(key=lambda r: (r["backend"], r["benchmark"]))
        problems = [problem for run in machine_runs
                    for problem in run_problems(run, ref, repo)]
        if problems and not force:
            refused += [f"{slug}: {problem}" for problem in problems]
            continue
        entries.append({
            "label": label,
            "machine": slug,
            "commit": ",".join(sorted({run.get("git_commit") or "?"
                                       for run in machine_runs})),
            "families": [f"{run['backend']}/{run['benchmark']}"
                         for run in machine_runs],
            "attached": datetime.now().isoformat(timespec="seconds"),
            "ref": ref,
            "ref_commit": ref_commit,
            "tag_commit": tag_commit,
            "forced": problems,
        })
    if refused:
        raise AttachError(
            f"not attached to {version}, as its numbers may not be those of "
            f"{ref}:\n  " + "\n  ".join(refused)
            + "\nrun the benchmarks again on the release, or attach with --force "
            "to record these reasons with the release")

    if not dry_run:
        replaced = {(entry["label"], entry["machine"]) for entry in entries}
        release["runs"] = [run for run in release["runs"]
                           if (run["label"], run["machine"]) not in replaced
                           ] + entries
        releases[version] = release
        save_releases(releases, results_dir)
    return entries


def confirm(version, force=False, dry_run=False, results_dir=RESULTS_DIR,
            repo=REPO_ROOT):
    """Confirm against the tag the runs attached to a release before it existed.

    Args:
        version: the release, e.g. ``"1.3.5"`` (or ``"v1.3.5"``).
        force: confirm despite code differing between the reference of a run
            and the tag, recording the reasons in its entry.
        dry_run: when true, check without writing ``releases.json``.
        results_dir: root of the archive.
        repo: the git repository holding the commits and the tag.

    Returns:
        The entries confirmed (or that would be); empty when none was waiting.

    Raises:
        AttachError: when the tag does not exist or holds another version,
            when nothing is attached to the release, or when the code differs
            and ``force`` is false. Nothing is written then.
    """
    version = normalize_version(version)
    tag = f"v{version}"
    if resolve(tag, repo) is None:
        raise AttachError(f"no tag {tag} in the repository: tag the release first")
    tag_commit = check_version(version, tag, repo)
    releases = load_releases(results_dir)
    if version not in releases:
        raise AttachError(f"nothing is attached to {version}")

    waiting = [entry for entry in releases[version]["runs"]
               if entry.get("tag_commit") is None]
    problems = {
        id(entry): [problem for family in entry["families"]
                    for problem in code_problems(family, entry["ref_commit"],
                                                 tag, repo)]
        for entry in waiting
    }
    refused = [f"{entry['machine']}: {problem}" for entry in waiting
               for problem in problems[id(entry)]]
    if refused and not force:
        raise AttachError(
            f"not confirmed: the code changed after the runs were attached to "
            f"{version}:\n  " + "\n  ".join(refused)
            + "\nrun the benchmarks again on the release, or confirm with "
            "--force to record these reasons with the release")
    for entry in waiting:
        entry["tag_commit"] = tag_commit
        entry["forced"] = entry.get("forced", []) + problems[id(entry)]
    if not dry_run and waiting:
        save_releases(releases, results_dir)
    return waiting


def main():
    """Attach, or confirm, the runs given on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="the release, e.g. 1.3.5 (tag v1.3.5)")
    parser.add_argument("label", nargs="?",
                        help="the dev runs to attach: their commit hash, as in "
                             "results/dev/<label>")
    parser.add_argument("--confirm", action="store_true",
                        help="confirm against the tag the runs attached before it")
    parser.add_argument("--ref", default=None,
                        help=f"the reference holding the release's code (default: "
                             f"the tag if it exists, {DEFAULT_REF} otherwise)")
    parser.add_argument("--machine", default=None,
                        help="attach only the runs of this machine")
    parser.add_argument("--force", action="store_true",
                        help="go on despite the problems found, recording them")
    parser.add_argument("--results", default=RESULTS_DIR, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.confirm == (args.label is not None):
        parser.error("give either the label of the runs to attach, or --confirm")

    version = normalize_version(args.version)
    try:
        if args.confirm:
            entries = confirm(version, args.force, args.dry_run, args.results)
        else:
            entries = attach(version, args.label, args.machine, args.ref,
                             args.force, args.dry_run, args.results)
    except AttachError as error:
        raise SystemExit(f"error: {error}") from None
    for entry in entries:
        state = (f"tag {entry['tag_commit']}" if entry["tag_commit"]
                 else f"{entry['ref']} {entry['ref_commit']}, waiting for the tag")
        print(f"{DEV}/{entry['label']} on {entry['machine']} -> {version} "
              f"({len(entry['families'])} families, {state})")
        for problem in entry["forced"]:
            print(f"  forced: {problem}", file=sys.stderr)
    if args.confirm and not entries:
        print(f"nothing to confirm: every run of {version} is confirmed already")
    elif not args.dry_run:
        print(f"written to {args.results / 'releases.json'}: commit it, then "
              "run `make report`")


if __name__ == "__main__":
    main()
