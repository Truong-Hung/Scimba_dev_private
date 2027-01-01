"""Build the self-contained HTML page comparing two archived benchmark runs.

The page embeds every archived measurement as JSON and rebuilds its table in
the browser, so that the two compared versions (and the machine) can be picked
from drop-downs without regenerating anything. It shows numbers only -- loss
and time, with their absolute and relative deltas -- and never plots.

No pass/fail threshold is applied: deciding whether a change is a regression is
left to a human, whom the page assists with warning banners whenever the two
runs are not strictly comparable.

Measurements are matched on ``(backend, benchmark, dataset, solver, epochs)``.
Since benchopt writes the dataset parameters inside ``dataset_name``,
reconfiguring a benchmark (different hidden layer sizes, different collocation
counts) or changing the number of epochs makes the corresponding cells
unmatched, and they are displayed as "data not available" rather than silently
compared.

``epochs`` is benchopt's ``stop_val`` column, which the scimba solvers pass
straight to ``solve(epochs=...)``: it already *is* a number of optimisation
epochs (0, 1, 2, 4, ... as ``get_next`` doubles it), and needs no conversion.

A failed run (a solver raising an exception or diverging, a crash) leaves no
row in the results; ``archive.py`` records its failures in the metadata, and
the page shows them as FAILS instead of "data not available".

A dev run attached to a release (``attach.py``, ``results/releases.json``) is
shown as that release, and no longer as a dev run. A banner says when it was
attached with ``--force`` (with the reasons recorded) and when the release is
not confirmed against its tag yet.

Usage::

    python report.py [--results DIR] [--output FILE]
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from benchopt.results import read_results

from common import (
    DEV,
    RELEASES,
    RESULTS_DIR,
    attached_releases,
    iter_runs,
    local_machine_slug,
)

DEFAULT_OUTPUT = Path(__file__).parent / "report.html"


def _median(values):
    """Return the median of a list of floats."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def load_cells(run):
    """Aggregate one archived run into ``{cell_key: [loss, time, n_runs]}``.

    Repetitions of the same ``(dataset, solver, epochs)`` -- benchopt's ``-r``
    flag -- are reduced to their median, which is robust to the one slow
    repetition a busy machine inevitably produces. Their count is kept so the
    report can display how many runs back each number.

    Args:
        run: a metadata dict as returned by :func:`common.iter_runs`.

    Returns:
        A dict mapping ``"<backend>|<benchmark>|<dataset>|<solver>|<epochs>"``
        to the triple ``[median loss, median time, number of repetitions]``.
    """
    grouped = defaultdict(lambda: ([], []))
    for parquet in sorted(Path(run["path"]).glob("*.parquet")):
        df = read_results(parquet)
        for row in df.itertuples(index=False):
            key = "|".join([
                run["backend"],
                run.get("benchmark", "pinns"),
                str(row.dataset_name),
                str(row.solver_name),
                str(row.stop_val),
            ])
            losses, times = grouped[key]
            losses.append(float(row.objective_value))
            times.append(float(row.time))

    return {
        key: [_median(losses), _median(times), len(losses)]
        for key, (losses, times) in grouped.items()
    }


def load_failures(run):
    """The failures of one archived run, as the page reads them.

    Args:
        run: a metadata dict as returned by :func:`common.iter_runs`.

    Returns:
        ``None`` when the run succeeded or its failures are unknown (archived
        without a run log); otherwise a dict with the run's ``status``
        (``"failed"`` or ``"incomplete"``), make's error lines
        (``make_errors``) and ``entries``, mapping ``"<dataset>|<solver>"`` to
        the failure status of that solver on that dataset (``error``,
        ``diverged``, ``crashed``...).
    """
    info = run.get("run")
    if not info or info.get("status") == "ok":
        return None
    entries = defaultdict(list)
    for failure in info.get("failures", []):
        statuses = entries[f"{failure['dataset']}|{failure['solver']}"]
        if failure["status"] not in statuses:
            statuses.append(failure["status"])
    return {
        "status": info.get("status"),
        "make_errors": info.get("make_errors", []),
        "entries": {key: ", ".join(value) for key, value in entries.items()},
    }


def collect(results_dir):
    """Walk the archive and build the payload embedded in the page.

    Args:
        results_dir: root of the archive.

    Returns:
        A JSON-serialisable dict with the machines, the versions available on
        each of them, every aggregated measurement and the failures of the
        failed runs.
    """
    versions = {}
    cells = defaultdict(dict)
    failures = defaultdict(dict)
    attached = attached_releases(results_dir)

    for run in iter_runs(results_dir):
        # A dev run attached to releases is shown as each of them, and no
        # longer as a dev run.
        targets = [(run["kind"], run["label"], None)]
        if run["kind"] == DEV:
            targets = [(RELEASES, version, attachment) for version, attachment
                       in attached.get((run["label"], run["machine"]), [])
                       ] or targets
        run_cells = load_cells(run)
        failed = load_failures(run)
        for kind, label, attachment in targets:
            version_id = f"{kind}/{label}"
            entry = versions.setdefault((run["machine"], version_id), {
                "id": version_id,
                "kind": kind,
                "label": label,
                "machine": run["machine"],
                "date": run.get("date", ""),
                "modes": [],
                "backends": [],
                "benchmarks": [],
                "branches": [],
                "fake": False,
                "details": run.get("machine_details", {}),
                "attached_from": attachment and f"{DEV}/{run['label']}",
                "forced": attachment and attachment.get("forced", []),
                # attached against develop, not confirmed against the tag yet
                "pending": attachment and attachment.get("tag_commit") is None
                           and f"{attachment['ref']} {attachment['ref_commit']}",
            })
            # iter_runs yields newest first: keep the latest date of the group.
            entry["date"] = max(entry["date"], run.get("date", ""))
            entry["fake"] = entry["fake"] or bool(run.get("fake"))
            for field, value in (("modes", run.get("mode")),
                                 ("backends", run.get("backend")),
                                 ("benchmarks", run.get("benchmark")),
                                 ("branches", run.get("git_branch"))):
                if value and value not in entry[field]:
                    entry[field].append(value)

            cells[f"{run['machine']}|{version_id}"].update(run_cells)
            if failed:
                family = f"{run['backend']}|{run.get('benchmark', 'pinns')}"
                failures[f"{run['machine']}|{version_id}"][family] = failed

    machines = defaultdict(list)
    for (machine, _), entry in versions.items():
        machines[machine].append(entry)
    for entry_list in machines.values():
        entry_list.sort(key=lambda e: e["date"], reverse=True)

    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "local_machine": local_machine_slug(),
        "machines": {k: v for k, v in sorted(machines.items())},
        "cells": dict(cells),
        "failures": dict(failures),
    }


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>scimba benchmarks -- non-regression report</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif;
         margin: 2rem; color: #222; }}
  h1 {{ font-size: 1.5rem; margin-bottom: .2rem; }}
  .sub {{ color: #666; font-size: .85rem; margin-bottom: 1.5rem; }}
  .controls {{ display: flex; gap: 1.5rem; flex-wrap: wrap; align-items: flex-end;
               background: #f6f7f9; padding: 1rem; border-radius: 8px; }}
  .controls label {{ display: block; font-size: .75rem; text-transform: uppercase;
                     letter-spacing: .04em; color: #555; margin-bottom: .25rem; }}
  select {{ font-size: .95rem; padding: .35rem; min-width: 13rem; }}
  .banner {{ padding: .7rem 1rem; border-radius: 6px; margin: .5rem 0;
             font-size: .9rem; }}
  .warn {{ background: #fff4e0; border-left: 4px solid #e8a33d; }}
  .info {{ background: #eef3fb; border-left: 4px solid #5b8def; }}
  .fail {{ background: #fdecea; border-left: 4px solid #b3261e; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 1.2rem;
           font-size: .85rem; }}
  th, td {{ padding: .4rem .55rem; border-bottom: 1px solid #e6e6e6;
            text-align: right; white-space: nowrap; }}
  th {{ background: #fafafa; position: sticky; top: 0; text-align: right;
        font-weight: 600; border-bottom: 2px solid #ddd; }}
  th.l, td.l {{ text-align: left; }}
  td.na {{ color: #999; font-style: italic; }}
  td.runs {{ color: #777; font-size: .8rem; }}
  tr.partial {{ background: #fcfcfa; }}
  tr.failed {{ background: #fdf3f2; }}
  td.fails, span.fails {{ color: #b3261e; font-weight: 600; }}
  .up {{ color: #b3261e; }}
  .down {{ color: #1e7a3c; }}
  .group {{ border-left: 2px solid #ddd; }}
  /* Column resizing: a handle on each header's right edge. Once a column has
     been resized, every width is explicit (table-layout: fixed). */
  .resizer {{ position: absolute; top: 0; right: -3px; width: 7px; height: 100%;
              cursor: col-resize; z-index: 1; }}
  .resizer:hover, body.resizing .resizer {{ background: rgba(91, 141, 239, .35); }}
  body.resizing {{ cursor: col-resize; user-select: none; }}
  table.fixed {{ table-layout: fixed; }}
  table.fixed th, table.fixed td {{ overflow: hidden; text-overflow: ellipsis; }}
  .legend {{ color: #666; font-size: .8rem; margin-top: 1rem; }}
  code {{ background: #f0f0f0; padding: .1rem .3rem; border-radius: 3px; }}
</style>
</head>
<body>
<h1>scimba benchmarks &mdash; non-regression report</h1>
<div class="sub">Generated {generated}. Deltas are <em>B relative to A</em>;
  no threshold is applied, the call is yours.</div>

<div class="controls">
  <div><label for="machineA">Machine A</label><select id="machineA"></select></div>
  <div><label for="versionA">Version A (reference)</label>
       <select id="versionA"></select></div>
  <div><label for="machineB">Machine B</label><select id="machineB"></select></div>
  <div><label for="versionB">Version B (candidate)</label>
       <select id="versionB"></select></div>
  <div><label for="benchmark">Benchmark</label><select id="benchmark"></select></div>
  <div><label for="scope">Rows</label><select id="scope">
       <option value="last">Largest comparable epoch count only</option>
       <option value="all">Every epoch count</option>
  </select></div>
</div>

<div id="banners"></div>
<div id="table"></div>

<div class="legend">
  <strong>epochs</strong> is the number of optimisation epochs the solver was
  given (benchopt's <code>stop_val</code>, passed straight to
  <code>solve(epochs=...)</code>); each point retrains from scratch.
  <strong>runs</strong> is how many repetitions (benchopt's <code>-r</code>)
  back the figures, which are their <strong>median</strong> &mdash; more robust
  than the mean to the one slow repetition a busy machine produces.<br>
  <strong>data not available</strong> means the two versions have nothing to
  compare for that entry: the benchmark did not exist yet, its configuration
  changed (hidden layer sizes, collocation points&hellip; benchopt stores these
  inside the dataset name), or it was not run with that epoch count.
  Colours only indicate the direction of a change, never a verdict.<br>
  <strong>FAILS</strong> means the run of that version failed there, with the
  reason benchopt or make gave: <code>error</code> (the solver raised an
  exception), <code>diverged</code> (its loss became NaN or infinite),
  <code>crashed</code> (the process died while running it, e.g. a segmentation
  fault), <code>run aborted</code> or <code>run incomplete</code> (the family's
  run stopped before reaching it). Next to a repetition count, FAILS means some
  repetitions failed. The run's log is archived next to its results
  (<code>run.log</code>).<br>
  Drag the right edge of a column header to resize the column; the widths are
  remembered by the browser. Double-click an edge to go back to automatic
  widths.
</div>

<script>
const DATA = {payload};

const $ = (id) => document.getElementById(id);
const fmtLoss = (v) => v.toExponential(3);
const fmtTime = (v) => v < 10 ? v.toFixed(3) : v.toFixed(1);

// Table columns: header text and CSS class. The header and the <colgroup>
// holding the user's widths are both built from this list, so they cannot
// drift apart.
const COLUMNS = [
  ["backend", "l"], ["benchmark", "l"], ["dataset", "l"], ["solver", "l"],
  ["epochs", ""], ["runs A/B", ""],
  ["loss A", "group"], ["loss B", ""], ["&Delta; abs", ""], ["&Delta; rel", ""],
  ["time A (s)", "group"], ["time B (s)", ""], ["&Delta; abs", ""],
  ["&Delta; rel", ""],
];

// Column widths set by the user, in pixels, one per column; null means
// automatic layout. Kept here rather than on the DOM because render()
// rebuilds the whole table at every change of selection, and saved in
// localStorage so that they survive a reload. localStorage can be missing or
// refuse access (some browsers on file:// pages): widths then only last for
// the session.
const WIDTHS_KEY = "scimba-nonregression-column-widths";
const MIN_WIDTH = 30;

function loadWidths() {{
  try {{
    const widths = JSON.parse(localStorage.getItem(WIDTHS_KEY));
    // A layout saved for another set of columns does not apply.
    return Array.isArray(widths) && widths.length === COLUMNS.length
      ? widths : null;
  }} catch (e) {{
    return null;
  }}
}}

function saveWidths() {{
  try {{
    if (colWidths) localStorage.setItem(WIDTHS_KEY, JSON.stringify(colWidths));
    else localStorage.removeItem(WIDTHS_KEY);
  }} catch (e) {{
    // not persisted; the widths still hold for this session
  }}
}}

let colWidths = loadWidths();

// Push colWidths to the table in place, without rebuilding it: called on
// every mouse move while dragging.
function applyWidths() {{
  const table = $("table").querySelector("table");
  if (!table) return;
  table.querySelectorAll("col").forEach((col, i) => {{
    col.style.width = `${{colWidths[i]}}px`;
  }});
  table.style.width = `${{colWidths.reduce((a, b) => a + b, 0)}}px`;
}}

function resetWidths() {{
  colWidths = null;
  saveWidths();
  render();
}}

// Listeners sit on the #table container, which survives render(); the
// handles themselves are recreated at every rebuild.
function initResizing() {{
  const container = $("table");
  container.addEventListener("mousedown", (event) => {{
    if (!event.target.classList.contains("resizer")) return;
    event.preventDefault();
    const index = Number(event.target.dataset.col);
    if (!colWidths) {{
      // First resize: freeze every column at its current width, so that
      // only the dragged one moves.
      colWidths = [...container.querySelectorAll("th")].map(
        (th) => Math.round(th.getBoundingClientRect().width));
      render();
    }}
    const startX = event.clientX, startWidth = colWidths[index];
    document.body.classList.add("resizing");
    const onMove = (e) => {{
      colWidths[index] = Math.max(MIN_WIDTH,
                                  Math.round(startWidth + e.clientX - startX));
      applyWidths();
    }};
    const onUp = () => {{
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
      document.body.classList.remove("resizing");
      saveWidths();
    }};
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  }});
  container.addEventListener("dblclick", (event) => {{
    if (event.target.classList.contains("resizer")) resetWidths();
  }});
}}

function tableHead() {{
  const cols = colWidths
    ? `<colgroup>${{colWidths.map((w) => `<col style="width: ${{w}}px">`)
                              .join("")}}</colgroup>`
    : "";
  const ths = COLUMNS.map(([text, cls], i) =>
    `<th${{cls ? ` class="${{cls}}"` : ""}}>${{text}}` +
    `<span class="resizer" data-col="${{i}}"></span></th>`).join("");
  return `${{cols}}<thead><tr>${{ths}}</tr></thead>`;
}}

function versionsOf(machine) {{ return DATA.machines[machine] || []; }}

function label(v) {{
  let kind = v.kind === "releases" ? "release" : "dev";
  if (v.pending) kind += ", not tagged yet";
  if (v.attached_from) kind += ` = ${{v.attached_from}}`;
  return `${{v.label}} (${{kind}}, ${{v.date.slice(0, 10)}})`;
}}

function fill(select, versions, index) {{
  select.innerHTML = "";
  versions.forEach((v) => {{
    const opt = document.createElement("option");
    opt.value = v.id;
    opt.textContent = label(v);
    select.appendChild(opt);
  }});
  if (versions.length) {{
    select.selectedIndex = Math.min(index, versions.length - 1);
  }}
}}

function initMachines() {{
  const names = Object.keys(DATA.machines);
  // Default to the local machine, falling back to the one holding the most
  // recent results when nothing has been archived here yet.
  let chosen = names.indexOf(DATA.local_machine);
  if (chosen < 0) {{
    let best = "";
    names.forEach((name, i) => {{
      const newest = versionsOf(name)[0];
      const date = newest ? newest.date : "";
      if (date > best) {{ best = date; chosen = i; }}
    }});
  }}
  // Each side picks its machine independently, so two versions measured on
  // different machines can be put side by side. Both default to the same one.
  ["machineA", "machineB"].forEach((id) => {{
    const select = $(id);
    select.innerHTML = "";
    names.forEach((name) => {{
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name + (name === DATA.local_machine ? "  (this machine)" : "");
      select.appendChild(opt);
    }});
    select.selectedIndex = Math.max(chosen, 0);
  }});
}}

// The benchmark filter lists every family present in either compared version,
// so a family added between A and B still shows up (as unavailable in A).
function refreshBenchmarks() {{
  const select = $("benchmark");
  const previous = select.value;
  const vA = sideVersion("machineA", "versionA");
  const vB = sideVersion("machineB", "versionB");
  const families = new Set([...(vA ? vA.benchmarks : []),
                            ...(vB ? vB.benchmarks : [])]);
  select.innerHTML = "";
  ["all", ...[...families].sort()].forEach((name) => {{
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name === "all" ? "all benchmarks" : name;
    select.appendChild(opt);
  }});
  const keep = [...select.children].findIndex((o) => o.value === previous);
  select.selectedIndex = Math.max(keep, 0);
}}

// Two most recent versions on that machine: newest as B, previous as A, so
// that the default stays "the last change on this machine".
function onMachineChange() {{
  fill($("versionA"), versionsOf($("machineA").value), 1);
  fill($("versionB"), versionsOf($("machineB").value), 0);
  onVersionChange();
}}

function onMachineAChange() {{
  fill($("versionA"), versionsOf($("machineA").value), 1);
  onVersionChange();
}}

function onMachineBChange() {{
  fill($("versionB"), versionsOf($("machineB").value), 0);
  onVersionChange();
}}

// The version a side points at, or undefined when that machine has none.
function sideVersion(machineId, versionId) {{
  return versionsOf($(machineId).value).find((v) => v.id === $(versionId).value);
}}

function onVersionChange() {{
  refreshBenchmarks();
  render();
}}

function parseKey(key) {{
  const parts = key.split("|");
  return {{
    backend: parts[0], benchmark: parts[1], dataset: parts[2],
    solver: parts[3], epochs: parseInt(parts[4], 10),
    group: parts.slice(0, 4).join("|"),
  }};
}}

function rowsFor(cellsA, cellsB, scope, family) {{
  const keys = [...new Set([...Object.keys(cellsA), ...Object.keys(cellsB)])]
    .filter((k) => family === "all" || k.split("|")[1] === family);
  if (scope === "all") {{
    return keys.map(parseKey);
  }}
  // Keep, per (backend, benchmark, dataset, solver), the largest epoch count
  // present in both versions; if there is none, the largest available, so that
  // the entry still shows up with a "data not available" side.
  const groups = new Map();
  keys.forEach((key) => {{
    const row = parseKey(key);
    const both = (key in cellsA) && (key in cellsB);
    const current = groups.get(row.group);
    if (!current
        || (both && !current.both)
        || (both === current.both && row.epochs > current.epochs)) {{
      groups.set(row.group, Object.assign(row, {{both}}));
    }}
  }});
  return [...groups.values()];
}}

// Failed entries without any measurement on either side: nothing else lists
// them, since a solver that failed leaves no row in the results. Their epoch
// count is unknown (null).
function failureRows(rows, failsA, failsB, family) {{
  const seen = new Set(rows.map((r) => r.group));
  const extra = [];
  [failsA, failsB].forEach((fails) => {{
    Object.entries(fails).forEach(([fam, info]) => {{
      const [backend, benchmark] = fam.split("|");
      if (family !== "all" && benchmark !== family) return;
      Object.keys(info.entries).forEach((entry) => {{
        const cut = entry.lastIndexOf("|");
        const dataset = entry.slice(0, cut), solver = entry.slice(cut + 1);
        const group = [backend, benchmark, dataset, solver].join("|");
        if (seen.has(group)) return;
        seen.add(group);
        extra.push({{backend, benchmark, dataset, solver, epochs: null, group}});
      }});
    }});
  }});
  return extra;
}}

// Why a side has failed for this row, or null. `entry` tells a failure of
// that very solver on that dataset from the failure of the whole family's
// run, which only explains the values that are missing.
function failureOf(fails, row) {{
  const info = fails[`${{row.backend}}|${{row.benchmark}}`];
  if (!info) return null;
  const status = info.entries[`${{row.dataset}}|${{row.solver}}`];
  if (status) return {{reason: status, entry: true}};
  if (info.status === "incomplete") return {{reason: "run incomplete", entry: false}};
  if (info.make_errors.length) return {{reason: "run aborted", entry: false}};
  return null;
}}

const esc = (text) => String(text).replace(/&/g, "&amp;")
  .replace(/</g, "&lt;").replace(/>/g, "&gt;");

// A measured value; FAILS when the version failed there; or the "data not
// available" marker when it has nothing for that entry. `extra` carries the
// column-group separator.
function valueCell(value, fmt, extra, failure) {{
  const cls = extra ? ` class="${{extra}}"` : "";
  if (value === null && failure) {{
    return `<td class="fails ${{extra}}">FAILS (${{esc(failure.reason)}})</td>`;
  }}
  if (value === null) {{
    return `<td class="na ${{extra}}">data not available</td>`;
  }}
  return `<td${{cls}}>${{fmt(value)}}</td>`;
}}

// Repetition count of one side, flagged when some repetitions failed.
function runsOf(cell, failure) {{
  if (!cell) return "&mdash;";
  return failure && failure.entry
    ? `${{cell[2]}} <span class="fails">FAILS</span>` : `${{cell[2]}}`;
}}

function deltaCells(a, b, fmt) {{
  if (a === null || b === null) return ['<td class="na">&mdash;</td>',
                                        '<td class="na">&mdash;</td>'];
  const abs = b - a;
  const rel = a !== 0 ? (abs / Math.abs(a)) * 100 : NaN;
  const cls = abs > 0 ? "up" : (abs < 0 ? "down" : "");
  const sign = abs > 0 ? "+" : "";
  const relTxt = isNaN(rel) ? "&mdash;" : `${{sign}}${{rel.toFixed(1)}}%`;
  return [`<td class="${{cls}}">${{sign}}${{fmt(abs)}}</td>`,
          `<td class="${{cls}}">${{relTxt}}</td>`];
}}

function render() {{
  const machA = $("machineA").value, machB = $("machineB").value;
  const idA = $("versionA").value, idB = $("versionB").value;
  const vA = sideVersion("machineA", "versionA");
  const vB = sideVersion("machineB", "versionB");
  const cellsA = DATA.cells[`${{machA}}|${{idA}}`] || {{}};
  const cellsB = DATA.cells[`${{machB}}|${{idB}}`] || {{}};
  const failsA = (DATA.failures || {{}})[`${{machA}}|${{idA}}`] || {{}};
  const failsB = (DATA.failures || {{}})[`${{machB}}|${{idB}}`] || {{}};
  const family = $("benchmark").value;

  const rows = rowsFor(cellsA, cellsB, $("scope").value, family);
  rows.push(...failureRows(rows, failsA, failsB, family));
  rows.sort((x, y) => x.backend.localeCompare(y.backend)
    || x.benchmark.localeCompare(y.benchmark)
    || x.dataset.localeCompare(y.dataset)
    || x.solver.localeCompare(y.solver)
    || (x.epochs ?? -1) - (y.epochs ?? -1));

  let missing = 0;
  let body = "";
  rows.forEach((row) => {{
    const key = `${{row.backend}}|${{row.benchmark}}|${{row.dataset}}` +
                `|${{row.solver}}|${{row.epochs}}`;
    const a = cellsA[key] || null, b = cellsB[key] || null;
    const fA = failureOf(failsA, row), fB = failureOf(failsB, row);
    if ((!a && !fA) || (!b && !fB)) missing += 1;
    const failed = (fA && (fA.entry || !a)) || (fB && (fB.entry || !b));
    const lossA = a ? a[0] : null, lossB = b ? b[0] : null;
    const timeA = a ? a[1] : null, timeB = b ? b[1] : null;
    const runs = `${{runsOf(a, fA)}} / ${{runsOf(b, fB)}}`;
    const [dLossAbs, dLossRel] = deltaCells(lossA, lossB, fmtLoss);
    const [dTimeAbs, dTimeRel] = deltaCells(timeA, timeB, fmtTime);
    const cls = failed ? "failed" : ((!a || !b) ? "partial" : "");
    body += `<tr class="${{cls}}">
      <td class="l">${{row.backend}}</td>
      <td class="l">${{row.benchmark}}</td>
      <td class="l">${{row.dataset}}</td>
      <td class="l">${{row.solver}}</td>
      <td>${{row.epochs === null ? "&mdash;" : row.epochs}}</td>
      <td class="runs">${{runs}}</td>
      ${{valueCell(lossA, fmtLoss, "group", fA)}}
      ${{valueCell(lossB, fmtLoss, "", fB)}}${{dLossAbs}}${{dLossRel}}
      ${{valueCell(timeA, fmtTime, "group", fA)}}
      ${{valueCell(timeB, fmtTime, "", fB)}}${{dTimeAbs}}${{dTimeRel}}
    </tr>`;
  }});

  const fixed = colWidths
    ? ` class="fixed" style="width: ${{colWidths.reduce((a, b) => a + b, 0)}}px"`
    : "";
  $("table").innerHTML =
    `<table${{fixed}}>${{tableHead()}}<tbody>${{body}}</tbody></table>`;

  renderBanners(vA, vB, machA, machB, rows.length, missing, failsA, failsB, family);
}}

// One banner per side whose run failed in the families shown.
function failureBanners(side, version, fails, family) {{
  const families = Object.entries(fails).filter(
    ([fam]) => family === "all" || fam.split("|")[1] === family);
  if (!families.length) return [];
  const list = families.map(([fam, info]) => {{
    const n = Object.keys(info.entries).length;
    const parts = [];
    if (n) parts.push(`${{n}} failing entr${{n > 1 ? "ies" : "y"}}`);
    if (info.status === "incomplete") parts.push("run incomplete");
    info.make_errors.forEach((error) => parts.push(`make: ${{esc(error)}}`));
    return `<code>${{fam.replace("|", "/")}}</code> (${{parts.join("; ")}})`;
  }});
  return [['fail', `<strong>${{side}}</strong> (${{version.label}}) failed in ` +
           `${{list.join(", ")}}: shown as FAILS. The log of each failed run ` +
           'is archived next to its results (<code>run.log</code>).']];
}}

function renderBanners(vA, vB, machA, machB, total, missing, failsA, failsB,
                       family) {{
  const out = [];
  if (!vA || !vB) {{
    $("banners").innerHTML =
      '<div class="banner warn">Nothing archived for one of the two sides on ' +
      'the machine it points at.</div>';
    return;
  }}
  out.push(...failureBanners("A", vA, failsA, family));
  if (vB.id !== vA.id || machB !== machA) {{
    out.push(...failureBanners("B", vB, failsB, family));
  }}
  if (machA !== machB) {{
    out.push(['warn', 'The two sides were measured on <strong>different ' +
              `machines</strong> (<code>${{machA}}</code> vs ` +
              `<code>${{machB}}</code>): the <strong>time columns are not ` +
              'comparable</strong> and their deltas say more about the hardware ' +
              'than about the code. The loss columns remain meaningful.']);
  }}
  if (vA.id === vB.id && machA === machB) {{
    out.push(['info', 'A and B are the same version: every delta is zero by ' +
              'construction.']);
  }} else if (vA.id === vB.id) {{
    out.push(['info', 'Same version on two machines: the loss deltas measure ' +
              'reproducibility across hardware, not a change in the code.']);
  }}
  if (vA.fake || vB.fake) {{
    out.push(['warn', 'These results are <strong>synthetic test data</strong>, ' +
              'not real benchmark runs.']);
  }}
  if (missing) {{
    out.push(['warn', `${{missing}} of ${{total}} entries could not be matched ` +
              'between the two versions (shown as "data not available"): the ' +
              'benchmarks themselves differ between A and B.']);
  }}
  const modesA = vA.modes.join(","), modesB = vB.modes.join(",");
  if (modesA !== modesB) {{
    out.push(['warn', `A ran in <code>${{modesA}}</code> mode while B ran in ` +
              `<code>${{modesB}}</code> mode: the two are not comparable ` +
              'as such.']);
  }}
  if (vA.details["version-cuda"] || vB.details["version-cuda"]) {{
    out.push(['warn', 'A GPU is involved: results are typically not ' +
              'bit-reproducible, so small deltas may be pure noise.']);
  }}
  const envKeys = ["version-numpy", "version-scipy", "version-cuda",
                   "platform-release", "env-OMP_NUM_THREADS"];
  const diffs = envKeys.filter((k) => String(vA.details[k]) !==
                                      String(vB.details[k]));
  if (diffs.length) {{
    const txt = diffs.map((k) => `${{k}}: ${{vA.details[k]}} &rarr; ` +
                                 `${{vB.details[k]}}`).join("; ");
    out.push(['warn', `The environment changed between the two runs ` +
              `(${{txt}}), which alone can move the numbers.`]);
  }}
  [["A", vA], ["B", vB]].forEach(([side, v]) => {{
    if (side === "B" && v === vA) return;
    if (v.forced && v.forced.length) {{
      out.push(['warn', `<strong>${{side}}</strong> (${{v.label}}) is the run ` +
                `<code>${{v.attached_from}}</code>, attached to the release ` +
                'although its numbers may not be those of the release: ' +
                `${{v.forced.map(esc).join("; ")}}.`]);
    }}
    if (v.pending) {{
      out.push(['warn', `<strong>${{side}}</strong> (${{v.label}}) is not ` +
                `tagged yet: the run <code>${{v.attached_from}}</code> was ` +
                `attached against <code>${{esc(v.pending)}}</code>, and the ` +
                'code may still change before the tag (<code>make confirm</code>).']);
    }}
  }});
  const devs = [vA, vB].filter((v) => v.kind === "dev");
  if (devs.length) {{
    const names = devs.map((v) => `${{v.label}} (${{v.branches.join(", ")}})`);
    out.push(['info', `Intermediate developer run(s) involved: ` +
              `${{names.join(" and ")}}. Only releases form the official ` +
              'history.']);
  }}
  $("banners").innerHTML = out.map(
    ([cls, msg]) => `<div class="banner ${{cls}}">${{msg}}</div>`).join("");
}}

initMachines();
initResizing();
$("machineA").addEventListener("change", onMachineAChange);
$("machineB").addEventListener("change", onMachineBChange);
["versionA", "versionB"].forEach(
  (id) => $(id).addEventListener("change", onVersionChange));
["benchmark", "scope"].forEach(
  (id) => $(id).addEventListener("change", render));
onMachineChange();
</script>
</body>
</html>
"""


def build_page(payload):
    """Render the HTML page around the embedded payload."""
    # "</" must not appear literally inside the inline <script>.
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return PAGE_TEMPLATE.format(payload=blob, generated=payload["generated"])


def main():
    """Collect the archive and write the report page."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", default=RESULTS_DIR, type=Path, help="root of the archive"
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT, type=Path, help="HTML file to write"
    )
    args = parser.parse_args()

    payload = collect(args.results)
    n_cells = sum(len(v) for v in payload["cells"].values())
    if not n_cells:
        raise SystemExit(
            f"no archived result found under {args.results}; "
            "run `make archive` first (or `make fake-data` to try the tooling)"
        )

    args.output.write_text(build_page(payload))
    print(
        f"{len(payload['cells'])} archived runs, {n_cells} measurements "
        f"-> {args.output}"
    )


if __name__ == "__main__":
    main()
