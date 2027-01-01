"""Shared helpers for the non-regression tooling.

An archived *run* is one execution of one benchmark family on one machine:

    results/<kind>/<label>/<machine>/<backend>/<benchmark>/*.parquet
                                                           metadata.json

where ``kind`` is ``dev`` (labelled by a short commit hash; ``archive.py``
writes nothing else) or ``releases`` (labelled by the scimba version, read for
older archives), ``backend`` is ``jax`` or ``torch``, and ``benchmark`` is the
family directory inside ``benchmarks_<backend>/`` -- ``pinns`` today,
``neural_operators`` and others later. Nothing here is specific to PINNs: a
new family is picked up as soon as it exists on disk.

A release points at dev runs rather than holding runs of its own: the
attachments are listed in ``results/releases.json`` (see ``attach.py``).
"""

import json
import re
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
RELEASES, DEV = "releases", "dev"
RELEASES_FILE = "releases.json"
BACKENDS = ("jax", "torch")

#: Depth of ``<kind>/<label>/<machine>/<backend>/<benchmark>`` under the
#: archive root, as a glob.
RUN_GLOB = "*/*/*/*/*/metadata.json"

#: Columns describing the machine, kept in the metadata so that the report can
#: warn when two runs compared side by side were not produced in the same
#: environment (a numpy/cuda bump alone can move the numbers).
MACHINE_COLUMNS = [
    "platform",
    "platform-architecture",
    "platform-release",
    "system-cpus",
    "system-processor",
    "system-ram (GB)",
    "version-cuda",
    "version-numpy",
    "version-scipy",
    "env-OMP_NUM_THREADS",
]


def _first(df, column, default=None):
    """Return the first non-null value of a column, or ``default``.

    The value is converted back to a plain Python type: pandas hands out numpy
    scalars, which ``json`` refuses to serialize into the run metadata.
    """
    if column not in df.columns:
        return default
    values = df[column].dropna()
    if not len(values):
        return default
    value = values.iloc[0]
    return value.item() if hasattr(value, "item") else value


#: Columns the machine slug is built from.
SLUG_COLUMNS = [
    "platform",
    "platform-architecture",
    "system-cpus",
    "system-processor",
    "version-cuda",
]


def _gpu_name(version_cuda):
    """Extract the GPU model from benchopt's ``version-cuda`` column.

    benchopt fills it from ``nvidia-smi`` on the machine that ran the job, as
    ``"<GPU name>: cuda_<version>"``, e.g. ``"NVIDIA H100 80GB HBM3:
    cuda_12.4"``; it is empty without an NVIDIA GPU.

    Returns:
        The GPU name, or ``None`` when there is no GPU or the value does not
        name one (older benchopt versions stored the CUDA version only).
    """
    if version_cuda in (None, "", "None") or ": cuda_" not in str(version_cuda):
        return None
    return str(version_cuda).split(": cuda_")[0].strip() or None


def _short_cpu_name(processor):
    """Shorten a CPU model name, e.g. ``Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz``
    into ``Intel Xeon Gold 6338`` and ``AMD EPYC 7543 32-Core Processor`` into
    ``AMD EPYC 7543``."""
    name = re.sub(r"\((R|TM|tm)\)", "", str(processor))
    name = re.sub(r"@.*$", "", name)
    name = re.sub(r"\b(CPU|Processor|\d+-Core)\b", "", name)
    return " ".join(name.split()) or "unknown-cpu"


def _slug(info):
    """Machine slug of one row of system information (a dict)."""

    def get(column, default):
        value = info.get(column)
        if value is None or value != value:  # None or NaN
            return default
        return value.item() if hasattr(value, "item") else value

    base = "{}-{}".format(
        get("platform", "unknown"), get("platform-architecture", "unknown")
    )
    gpu = _gpu_name(get("version-cuda", None))
    if gpu is not None:
        # The GPU names the machine; the host CPU is kept too, since two nodes
        # with the same GPU but different CPUs do not time alike (compilation
        # runs on the CPU). The CPU count is left out: on a cluster it is the
        # allocation, not the hardware.
        slug = f"{base}-{gpu}-{_short_cpu_name(get('system-processor', ''))}"
    else:
        slug = "{}-{}cpu".format(base, get("system-cpus", "?"))
        if get("version-cuda", None) not in (None, "", "None"):
            slug += "-cuda"  # a GPU whose name was not recorded
    return re.sub(r"[/\s]+", "_", slug)


def machine_slug(df):
    """Build a short, stable directory name identifying the machine.

    Args:
        df: a benchopt result DataFrame, carrying the ``get_sys_info`` columns.

    Returns:
        A slug such as ``Darwin-arm64-10cpu``, or on a GPU machine the GPU and
        host CPU models, e.g. ``Linux-x86_64-NVIDIA_H100_80GB_HBM3-Intel_Xeon_
        Platinum_8468``. Built from the first row: see :func:`machine_slugs`
        to check that every row agrees.
    """
    if not len(df):
        return _slug({})
    return _slug(df.iloc[0].to_dict())


def machine_slugs(df):
    """Return the distinct machine slugs of the rows of a result DataFrame.

    Rows of one benchopt run can come from different machines, e.g. jobs of a
    cluster landing on different kinds of nodes. Archiving them under a single
    machine name would compare timings across hardware without saying so.

    Args:
        df: a benchopt result DataFrame, carrying the ``get_sys_info`` columns.

    Returns:
        A sorted list of slugs; exactly one when the run is homogeneous.
    """
    columns = [c for c in SLUG_COLUMNS if c in df.columns]
    rows = df[columns].drop_duplicates() if columns else df.head(1)
    return sorted({_slug(row) for row in rows.to_dict("records")})


def machine_details(df):
    """Collect the environment columns of a run, for the report's warnings."""
    return {c: _first(df, c) for c in MACHINE_COLUMNS if c in df.columns}


def local_machine_slug():
    """Return the slug of the machine this script runs on.

    Used by the report to preselect the local machine; it may well be absent
    from the archive, which the report handles by falling back to the machine
    holding the most recent results.
    """
    import pandas as pd
    from benchopt.utils.sys_info import get_sys_info

    return machine_slug(pd.DataFrame([get_sys_info()]))


def iter_runs(results_dir=RESULTS_DIR):
    """Yield the metadata of every archived run, newest first.

    Args:
        results_dir: root of the archive.

    Returns:
        A list of metadata dicts, each with an extra ``path`` key pointing at
        the directory holding the parquet files.
    """
    runs = []
    for meta_path in Path(results_dir).glob(RUN_GLOB):
        meta = json.loads(meta_path.read_text())
        meta["path"] = str(meta_path.parent)
        # Older archives predate the benchmark-family level; fall back to the
        # directory name so they keep loading.
        meta.setdefault("benchmark", meta_path.parent.name)
        runs.append(meta)
    return sorted(runs, key=lambda m: m.get("date", ""), reverse=True)


def load_releases(results_dir=RESULTS_DIR):
    """Read the attachments of runs to releases (``releases.json``).

    Args:
        results_dir: root of the archive.

    Returns:
        A dict ``{version: {"tag", "tag_commit", "runs"}}``, empty when no
        run was ever attached; see ``attach.py`` for its entries.
    """
    path = Path(results_dir) / RELEASES_FILE
    return json.loads(path.read_text()) if path.is_file() else {}


def save_releases(releases, results_dir=RESULTS_DIR):
    """Write the attachments, removing the file when there are none left.

    Args:
        releases: a dict as returned by :func:`load_releases`.
        results_dir: root of the archive.
    """
    path = Path(results_dir) / RELEASES_FILE
    releases = {version: release for version, release in releases.items()
                if release["runs"]}
    if not releases:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(releases, indent=2) + "\n")


def attached_releases(results_dir=RESULTS_DIR):
    """Index the attachments by run.

    Args:
        results_dir: root of the archive.

    Returns:
        A dict ``{(label, machine): [(version, entry), ...]}``: a dev run may
        be attached to several releases, when the code it measured did not
        change between them.
    """
    index = {}
    for version, release in load_releases(results_dir).items():
        for entry in release["runs"]:
            index.setdefault((entry["label"], entry["machine"]), []).append(
                (version, entry))
    return index
