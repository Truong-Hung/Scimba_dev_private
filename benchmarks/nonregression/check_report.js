// Headless check of the report page's embedded JavaScript: stubs just enough
// DOM for the script to run, then asserts on the rendered table and banners.
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.split("<script>")[1].split("</" + "script>")[0];

class El {
  constructor() {
    this.children = [];
    this.innerHTML = "";
    this.selectedIndex = -1;
    this.listeners = {};
    this.textContent = "";
    this._value = "";
  }
  appendChild(c) {
    this.children.push(c);
    if (this.selectedIndex < 0) this.selectedIndex = 0;
  }
  addEventListener(ev, fn) { this.listeners[ev] = fn; }
  set innerHTML(v) { this._html = v; if (v === "") this.children = []; }
  get innerHTML() { return this._html; }
  set value(v) { this._value = v; }
  get value() {
    if (this.children.length && this.selectedIndex >= 0) {
      return this.children[this.selectedIndex].value;
    }
    return this._value;
  }
  fire(ev) { if (this.listeners[ev]) this.listeners[ev](); }
}

const els = {};
for (const id of ["machineA", "machineB", "versionA", "versionB", "benchmark",
                  "scope", "banners", "table"]) {
  els[id] = new El();
}
// <option> elements declared inline in the HTML, not created by the script.
els.scope.children.push(Object.assign(new El(), { _value: "last" }));
els.scope.children.push(Object.assign(new El(), { _value: "all" }));
els.scope.selectedIndex = 0;

const document = {
  getElementById: (id) => els[id],
  createElement: () => {
    const el = new El();
    Object.defineProperty(el, "value", {
      set(v) { this._value = v; }, get() { return this._value; },
    });
    return el;
  },
};

// In-memory localStorage, so that the column widths' persistence can be checked.
const storage = {};
const localStorage = {
  getItem: (k) => (k in storage ? storage[k] : null),
  setItem: (k, v) => { storage[k] = String(v); },
  removeItem: (k) => { delete storage[k]; },
};

const ctx = { document, console, localStorage };
vm.createContext(ctx);
vm.runInContext(script, ctx);
const DATA = vm.runInContext("DATA", ctx);
const render = () => vm.runInContext("render()", ctx);

let failures = 0;
function check(name, cond, detail) {
  if (cond) { console.log(`  ok   ${name}`); }
  else { failures++; console.log(`  FAIL ${name}${detail ? " -- " + detail : ""}`); }
}
const rows = (h) => (h.match(/<tr/g) || []).length - 1; // minus the header row
const machines = Object.keys(DATA.machines);
const selectMachine = (value) => {
  ["machineA", "machineB"].forEach((id) => {
    els[id].selectedIndex = els[id].children.findIndex((o) => o.value === value);
    els[id].fire("change");
  });
};
const select = (el, value) => {
  el.selectedIndex = el.children.findIndex((o) => o.value === value);
  if (el.selectedIndex < 0) throw new Error(`no option ${value}`);
};

console.log("machines:", machines.join(", "));
console.log("default machines:", els.machineA.value, els.machineB.value,
            "| A =", els.versionA.value, " B =", els.versionB.value);

// --- defaults -------------------------------------------------------------
// The local machine has nothing archived, so the fallback must pick the
// machine holding the most recent results.
check("falls back to a machine with data", machines.includes(els.machineA.value));
// Only meaningful when the default machine actually holds two versions: a
// machine with a single archive legitimately points both sides at it.
const nDefault = DATA.machines[els.machineA.value].length;
check("A and B differ by default (when >1 version available)",
  nDefault < 2 || els.versionA.value !== els.versionB.value,
  `${nDefault} version(s) on ${els.machineA.value}`);
check("B is the newest version",
  els.versionB.value === DATA.machines[els.machineA.value][0].id);
check("benchmark filter defaults to all", els.benchmark.value === "all");
check("table has rows", rows(els.table.innerHTML) > 0);

// --- 1.0.0 vs 1.2.0: new benchmark, new family, changed config ----------
selectMachine("Darwin-arm64-10cpu");

select(els.versionA, "releases/1.0.0");
select(els.versionB, "releases/1.2.0");
els.versionB.fire("change");

let table = els.table.innerHTML;
check("unmatched entries are flagged", table.includes("data not available"));
check("heat_1d appears (benchmark added later)", table.includes("heat_1d"));
check("neural_operators appears (family added later)",
  table.includes("neural_operators") && table.includes("darcy_2d"));
check("both hidden-layer configs appear",
  table.includes("hidden_layer_sizes=[32, 32]")
  && table.includes("hidden_layer_sizes=[64, 64]"));
check("a warning explains the mismatch",
  els.banners.innerHTML.includes("could not be matched"));

// A family absent from A must be unavailable on the A side, not on B's.
const darcyRow = table.split("<tr").find((r) => r.includes("darcy_2d"));
check("darcy_2d is unavailable in 1.0.0 only",
  darcyRow && (darcyRow.match(/data not available/g) || []).length === 2,
  darcyRow && darcyRow.replace(/\s+/g, " ").slice(0, 260));

// --- epochs are raw stop_val values, not transformed ----------------------
const epochValues = new Set();
table.split("<tr").slice(1).forEach((r) => {
  const cells = [...r.matchAll(/<td[^>]*>([^<]*)<\/td>/g)].map((m) => m[1]);
  if (cells.length > 4) epochValues.add(cells[4].trim());
});
check("epoch counts are the archived stop_val values",
  [...epochValues].every((v) => /^\d+$/.test(v) && Number(v) <= 128),
  [...epochValues].join(","));
check("largest comparable epoch count is shown", epochValues.has("128"));

// --- runs column ----------------------------------------------------------
check("runs column shows both repetition counts", /<td class="runs">2 \/ 2</.test(table));

// --- benchmark filter -----------------------------------------------------
const allRows = rows(table);
select(els.benchmark, "pinns");
render();
const pinnRows = rows(els.table.innerHTML);
check("filtering to pinns hides neural_operators",
  pinnRows < allRows && !els.table.innerHTML.includes("darcy_2d"),
  `${allRows} -> ${pinnRows}`);
select(els.benchmark, "all");
render();

// --- 1.1.0 vs 1.2.0: heat_1d fully comparable ---------------------------
select(els.versionA, "releases/1.1.0");
select(els.versionB, "releases/1.2.0");
els.versionB.fire("change");
const heatRows = els.table.innerHTML.split("<tr").filter((r) => r.includes("heat_1d"));
check("heat_1d comparable between 1.1.0 and 1.2.0",
  heatRows.length > 0 && heatRows.every((r) => !r.includes("data not available")),
  `${heatRows.length} rows`);

// The ENG loss regression must show up as a worsening delta.
const engRow = els.table.innerHTML.split("<tr").find(
  (r) => r.includes("optimizer=ENG") && r.includes("bi_material")
        && !r.includes("data not available"));
check("ENG regression shows as a worsening delta",
  engRow && engRow.includes('class="up"'),
  engRow && engRow.replace(/\s+/g, " ").slice(0, 260));

// --- dev run: test mode, fewer epochs, more repetitions -------------------
select(els.versionB, "dev/a1b2c3d");
els.versionB.fire("change");
check("mode mismatch is warned about", els.banners.innerHTML.includes("mode"));
check("dev run is flagged as intermediate",
  els.banners.innerHTML.includes("Intermediate developer run"));
check("differing repetition counts are shown",
  /<td class="runs">2 \/ 3</.test(els.table.innerHTML));

const lastCount = rows(els.table.innerHTML);
select(els.scope, "all");
render();
check("'every epoch count' shows more rows than 'largest only'",
  rows(els.table.innerHTML) > lastCount,
  `${lastCount} -> ${rows(els.table.innerHTML)}`);
check("synthetic data banner present", els.banners.innerHTML.includes("synthetic"));

// --- failed runs ----------------------------------------------------------
// In the dev run ENG raised on heat_1d and DeepONet crashed the neural
// operators' run: neither left a row, the metadata records why.
const rowOf = (h, ...parts) =>
  h.split("<tr").find((r) => parts.every((p) => r.includes(p)));
const flat = (r) => r && r.replace(/\s+/g, " ").slice(0, 300);
select(els.scope, "last");
render();
table = els.table.innerHTML;
const engHeat = rowOf(table, "heat_1d", "optimizer=ENG");
check("a solver that raised shows FAILS (error) on B's side only",
  engHeat && engHeat.includes('class="failed"')
  && (engHeat.match(/FAILS \(error\)/g) || []).length === 2
  && !engHeat.includes("data not available"), flat(engHeat));
const deeponet = rowOf(table, "darcy_2d", "DeepONet");
check("a crashed solver shows FAILS (crashed)",
  deeponet && deeponet.includes("FAILS (crashed)"), flat(deeponet));
const fno = rowOf(table, "darcy_2d", "FNO");
check("a solver that ran before the crash keeps its numbers",
  fno && !fno.includes("FAILS"), flat(fno));
check("a banner lists the failed families, with make's error",
  els.banners.innerHTML.includes("failed in")
  && els.banners.innerHTML.includes("neural_operators")
  && els.banners.innerHTML.includes("Segmentation fault"),
  els.banners.innerHTML.slice(0, 300));
// The "could not be matched" count is about entries with no explanation, i.e.
// exactly the rows showing "data not available"; FAILS cells are explained.
const unmatched = table.split("<tr").filter(
  (r) => r.includes("data not available")).length;
const announced = els.banners.innerHTML.match(/(\d+) of \d+ entries/);
check("failed entries are not counted as unmatched",
  (announced ? Number(announced[1]) : 0) === unmatched,
  `${announced && announced[1]} announced, ${unmatched} rows`);

select(els.benchmark, "pinns");
render();
check("filtering by family filters the failure banner too",
  els.banners.innerHTML.includes("failed in")
  && !els.banners.innerHTML.includes("neural_operators"));
select(els.benchmark, "all");

// 1.0.0 has no heat_1d at all: the failed entry is measured nowhere, and
// must still get a row.
select(els.versionA, "releases/1.0.0");
els.versionA.fire("change");
const lone = rowOf(els.table.innerHTML, "heat_1d", "optimizer=ENG");
check("a failed entry measured nowhere still gets its row",
  lone && lone.includes("FAILS (error)") && lone.includes("data not available"),
  flat(lone));
select(els.versionA, "releases/1.1.0");
select(els.scope, "all");
els.versionA.fire("change");

// --- GPU machine ----------------------------------------------------------
// Named after its GPU and host CPU models (from benchopt's version-cuda and
// system-processor columns), not after its CPU count.
const GPU_MACHINE = "Linux-x86_64-NVIDIA_H100_80GB_HBM3-AMD_EPYC_7543";
check("GPU machine is named after its GPU and host CPU",
  machines.includes(GPU_MACHINE), machines.join(", "));
selectMachine(GPU_MACHINE);

check("GPU non-reproducibility is warned about",
  els.banners.innerHTML.includes("GPU"));

// --- releases are dev runs attached to them --------------------------------
// The release scenarios are dev runs attached in releases.json: each shows
// as its release, names the run, and no longer appears as a dev run.
const laptopIds = DATA.machines["Darwin-arm64-10cpu"].map((v) => v.id);
check("an attached dev run shows as its release, not as a dev run",
  laptopIds.includes("releases/1.0.0") && !laptopIds.includes("dev/f1a0000")
  && laptopIds.includes("dev/a1b2c3d"), laptopIds.join(", "));
const gpuOption = els.versionB.children.find((o) => o.value === "releases/1.2.0");
check("the release names the run attached to it",
  gpuOption && gpuOption.textContent.includes("= dev/f1c0000"),
  gpuOption && gpuOption.textContent);
select(els.versionA, "releases/1.2.0");
select(els.versionB, "releases/1.2.0");
render();
check("a run attached with --force shows the recorded reasons",
  els.banners.innerHTML.includes("attached to the release although")
  && els.banners.innerHTML.includes("src/scimba_jax/optimizers.py"),
  els.banners.innerHTML.slice(0, 300));
check("... once, when both sides are that run",
  (els.banners.innerHTML.match(/attached to the release although/g) || [])
    .length === 1);

// --- cross-machine comparison (the point of this change) -------------------
selectMachine("Darwin-arm64-10cpu");
const vs10 = DATA.machines["Darwin-arm64-10cpu"].map((v) => v.id);
els.machineB.selectedIndex =
  els.machineB.children.findIndex((o) => o.value === GPU_MACHINE);
els.machineB.fire("change");
select(els.versionA, "releases/1.2.0");
select(els.versionB, "releases/1.2.0");
vm.runInContext("render()", ctx);

check("two machines can be selected independently",
  els.machineA.value !== els.machineB.value,
  `${els.machineA.value} vs ${els.machineB.value}`);
check("cross-machine table has rows", rows(els.table.innerHTML) > 0);
check("time columns are flagged as not comparable",
  els.banners.innerHTML.includes("time columns are not comparable"),
  els.banners.innerHTML.slice(0, 200));
check("same version on two machines is called out",
  els.banners.innerHTML.includes("reproducibility across hardware"));
check("cross-machine rows carry real numbers",
  !els.table.innerHTML.split("<tr")[1].includes("data not available"));

// back to a single machine: the warning must go away
selectMachine("Darwin-arm64-10cpu");
select(els.versionA, "releases/1.1.0");
select(els.versionB, "releases/1.2.0");
vm.runInContext("render()", ctx);
check("single-machine comparison drops the machine warning",
  !els.banners.innerHTML.includes("time columns are not comparable"));
check("releases attached without --force raise no attachment banner",
  !els.banners.innerHTML.includes("attached to the release although"));
check("a release attached against develop says it is not tagged yet",
  els.banners.innerHTML.includes("(1.2.0) is not tagged yet")
  && els.banners.innerHTML.includes("develop dddd000")
  && !els.banners.innerHTML.includes("(1.1.0) is not tagged yet"),
  els.banners.innerHTML.slice(0, 400));
const pendingOption = els.versionB.children.find((o) => o.value === "releases/1.2.0");
check("... and so does its entry in the version list",
  pendingOption && pendingOption.textContent.includes("not tagged yet"),
  pendingOption && pendingOption.textContent);
select(els.versionB, "releases/1.1.0");
render();
check("a confirmed release raises no such banner",
  !els.banners.innerHTML.includes("not tagged yet"));

// --- column widths set by the user ----------------------------------------
// The drag itself needs a real browser; what is checked here is what it
// relies on: the widths drive the <colgroup>, survive a rebuild of the table
// and round-trip through localStorage.
const KEY = vm.runInContext("WIDTHS_KEY", ctx);
const nCols = vm.runInContext("COLUMNS.length", ctx);
const colCount = (h) => (h.match(/<col /g) || []).length;
let page = els.table.innerHTML;
check("automatic column widths by default",
  !page.includes("<colgroup>") && !page.includes('class="fixed"'));
check("every header cell has a resize handle",
  (page.match(/class="resizer"/g) || []).length === (page.match(/<th[ >]/g) || []).length
  && (page.match(/<th[ >]/g) || []).length === nCols);

const widths = Array.from({ length: nCols }, (_, i) => 50 + i);
vm.runInContext(`colWidths = ${JSON.stringify(widths)}; saveWidths(); render();`, ctx);
page = els.table.innerHTML;
check("user widths drive the colgroup",
  colCount(page) === nCols && page.includes('<col style="width: 63px">')
  && page.includes('class="fixed"'));

select(els.versionA, "releases/1.0.0");
els.versionA.fire("change");
check("user widths survive a rebuild of the table",
  els.table.innerHTML.includes('<col style="width: 63px">'));
check("widths are saved in localStorage", storage[KEY] === JSON.stringify(widths));
check("saved widths are read back",
  JSON.stringify(vm.runInContext("loadWidths()", ctx)) === JSON.stringify(widths));

storage[KEY] = JSON.stringify([100, 200]);
check("widths saved for another set of columns are ignored",
  vm.runInContext("loadWidths()", ctx) === null);

vm.runInContext("resetWidths()", ctx);
check("reset goes back to automatic widths and forgets them",
  !els.table.innerHTML.includes("<colgroup>") && !(KEY in storage));

delete ctx.localStorage;
let tolerated = true;
try {
  vm.runInContext(`colWidths = ${JSON.stringify(widths)}; saveWidths();`, ctx);
  tolerated = vm.runInContext("loadWidths()", ctx) === null;
} catch (e) {
  tolerated = false;
}
check("a missing localStorage is tolerated", tolerated);

console.log(failures ? `\n${failures} FAILURE(S)` : "\nall checks passed");
process.exit(failures ? 1 : 0);
