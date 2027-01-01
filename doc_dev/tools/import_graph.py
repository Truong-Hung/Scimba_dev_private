# ruff: noqa
"""Import graphs of ``src/scimba_jax``: one page per top-level subpackage.

Regenerate everything with one command, from the repository root::

    python doc_dev/tools/import_graph.py

The package is never imported: every ``.py`` file is parsed with ``ast``.
For each top-level subpackage (``linear_approximation``, ``splines``, ...)
the script writes ``doc_dev/graphs/<subpackage>.html``: the graph of imports
between its modules, grouped by folder, with the import cycles listed, and
``doc_dev/graphs/index.html``: the graph between subpackages. The graph is an
inline SVG when graphviz (``dot``) is installed, else a Mermaid diagram that
the page renders in the browser from a pinned CDN version.

Edge kinds (the page says which is which):

* solid: an ``import`` at module level (runs when the module loads);
* dashed: an import inside a function or class body (lazy, run on first call;
  how a cycle is usually broken);
* dotted: an import under ``if TYPE_CHECKING:`` (never runs).

Cycles are the strongly connected components of size > 1 of the module-level
graph (the ones that can fail at import) and, separately, of the graph that
also counts lazy imports.

Options: ``--src PATH`` (default ``src/scimba_jax``), ``--out PATH`` (default
``doc_dev/graphs``), ``--no-svg`` (force Mermaid even if ``dot`` exists).
"""

from __future__ import annotations

import argparse
import ast
import html
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOP = "scimba_jax"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"


# ---------------------------------------------------------------- parsing ----
def module_name(path: str, src: str) -> str:
    """Dotted name of a file: ``a/b/__init__.py`` is ``scimba_jax.a.b``."""
    rel = os.path.relpath(path, os.path.dirname(src))[:-3].split(os.sep)
    if rel[-1] == "__init__":
        rel = rel[:-1]
    return ".".join(rel)


def collect_modules(src: str) -> dict[str, str]:
    """``{dotted name: path}`` of every module under ``src``."""
    mods = {}
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(
            d for d in dirnames if d not in ("__pycache__", "doc_math", "tools")
        )
        for f in sorted(filenames):
            if f.endswith(".py"):
                p = os.path.join(dirpath, f)
                mods[module_name(p, src)] = p
    return mods


class ImportVisitor(ast.NodeVisitor):
    """Collects ``(target, kind)`` with kind in ``top``, ``lazy``, ``type``."""

    def __init__(self, name: str, is_pkg: bool, known: set[str]):
        self.pkg = name if is_pkg else name.rpartition(".")[0]
        self.known = known
        self.depth = 0
        self.type_checking = 0
        self.found: list[tuple[str, str]] = []

    def _kind(self) -> str:
        if self.type_checking:
            return "type"
        return "lazy" if self.depth else "top"

    def _resolve(self, base: str, names: list[str]) -> None:
        hit = False
        for n in names:
            cand = f"{base}.{n}"
            if cand in self.known:
                self.found.append((cand, self._kind()))
                hit = True
        if not hit and base in self.known:
            self.found.append((base, self._kind()))

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            if a.name.startswith(TOP):
                parts = a.name.split(".")
                while parts and ".".join(parts) not in self.known:
                    parts.pop()
                if parts:
                    self.found.append((".".join(parts), self._kind()))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            parts = self.pkg.split(".")
            if node.level > 1:
                parts = parts[: -(node.level - 1)]
            base = ".".join(parts + ([node.module] if node.module else []))
        else:
            base = node.module or ""
        if base.startswith(TOP):
            self._resolve(base, [a.name for a in node.names])

    def _nested(self, node: ast.AST) -> None:
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _nested

    def visit_If(self, node: ast.If) -> None:
        t = node.test
        flag = (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
            isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
        )
        if flag:
            self.type_checking += 1
            for n in node.body:
                self.visit(n)
            self.type_checking -= 1
            for n in node.orelse:
                self.visit(n)
        else:
            self.generic_visit(node)


def build_edges(mods: dict[str, str]) -> dict[tuple[str, str], str]:
    """``{(source, target): strongest kind}``; top beats lazy beats type."""
    known = set(mods)
    rank = {"top": 0, "lazy": 1, "type": 2}
    edges: dict[tuple[str, str], str] = {}
    for name, path in mods.items():
        with open(path, encoding="utf-8") as fh:
            try:
                tree = ast.parse(fh.read(), filename=path)
            except SyntaxError as exc:  # report, never crash the whole run
                print(f"skipped {path}: {exc}", file=sys.stderr)
                continue
        v = ImportVisitor(name, os.path.basename(path) == "__init__.py", known)
        v.visit(tree)
        for target, kind in v.found:
            if target == name:
                continue
            key = (name, target)
            if key not in edges or rank[kind] < rank[edges[key]]:
                edges[key] = kind
    return edges


# ----------------------------------------------------------------- cycles ----
def sccs(nodes: list[str], succ: dict[str, set[str]]) -> list[list[str]]:
    """Strongly connected components of size > 1 (iterative Tarjan)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on: set[str] = set()
    stack: list[str] = []
    out: list[list[str]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(sorted(succ.get(root, ()))))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(sorted(succ.get(w, ())))))
                    advanced = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    out.append(sorted(comp))
    return sorted(out, key=lambda c: (-len(c), c))


def cycles_of(nodes, edges, kinds):
    succ = defaultdict(set)
    for (a, b), k in edges.items():
        if k in kinds:
            succ[a].add(b)
    return sccs(nodes, succ)


# ---------------------------------------------------------------- drawing ----
def nid(name: str) -> str:
    return "n_" + re.sub(r"\W", "_", name)


def short(name: str, pkg: str) -> str:
    rel = name[len(pkg) + 1 :] if name.startswith(pkg + ".") else name
    return rel or name.rpartition(".")[2] + "/__init__"


def mermaid_source(pkg: str, nodes: list[str], edges, in_cycle: set[str]) -> str:
    lines = ["flowchart LR"]
    groups: dict[str, list[str]] = defaultdict(list)
    for n in nodes:
        rel = short(n, pkg)
        groups[rel.rpartition(".")[0]].append(n)
    for g, members in sorted(groups.items()):
        if g:
            lines.append(f'  subgraph sg_{re.sub(chr(92) + "W", "_", g)}["{g}"]')
        for n in members:
            label = short(n, pkg).rpartition(".")[2] or short(n, pkg)
            lines.append(f'    {nid(n)}["{label}"]')
        if g:
            lines.append("  end")
    style = {"top": "-->", "lazy": "-.->", "type": "-.->"}
    idx = 0
    cyc_links = []
    for (a, b), k in sorted(edges.items()):
        lines.append(f"  {nid(a)} {style[k]} {nid(b)}")
        if k == "top" and a in in_cycle and b in in_cycle:
            cyc_links.append(idx)
        idx += 1
    for n in sorted(in_cycle):
        lines.append(f"  style {nid(n)} stroke:#C0392B,stroke-width:2px")
    if cyc_links:
        lines.append(
            f"  linkStyle {','.join(map(str, cyc_links))} stroke:#C0392B,stroke-width:2px"
        )
    return "\n".join(lines)


def dot_svg(pkg: str, nodes: list[str], edges, in_cycle: set[str]) -> str | None:
    """Inline SVG from graphviz, or None if ``dot`` is missing or fails."""
    if not shutil.which("dot"):
        return None
    out = [
        "digraph G {",
        "rankdir=LR;",
        'node [shape=box,fontsize=10,fontname="Helvetica"];',
    ]
    groups: dict[str, list[str]] = defaultdict(list)
    for n in nodes:
        groups[short(n, pkg).rpartition(".")[0]].append(n)
    for i, (g, members) in enumerate(sorted(groups.items())):
        if g:
            out.append(f'subgraph cluster_{i} {{ label="{g}"; fontsize=11;')
        for n in members:
            label = short(n, pkg).rpartition(".")[2] or short(n, pkg)
            col = ',color="#C0392B"' if n in in_cycle else ""
            out.append(f'"{n}" [label="{label}"{col}];')
        if g:
            out.append("}")
    for (a, b), k in sorted(edges.items()):
        sty = {"top": "solid", "lazy": "dashed", "type": "dotted"}[k]
        col = (
            ',color="#C0392B"'
            if (k == "top" and a in in_cycle and b in in_cycle)
            else ""
        )
        out.append(f'"{a}" -> "{b}" [style={sty}{col}];')
    out.append("}")
    try:
        res = subprocess.run(
            ["dot", "-Tsvg"],
            input="\n".join(out),
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, OSError):
        return None
    svg = res.stdout
    return svg[svg.find("<svg") :]


# ------------------------------------------------------------------- html ----
CSS = """
:root{--bg:#F3F5F4;--panel:#fff;--ink:#18201D;--ink-2:#4A5550;--ink-3:#77827C;--line:#D3D9D5;--accent:#0E6B60;--accent-soft:#D6EDE8;--code:#E8ECE9;--warn:#8C5A12;--warn-soft:#F6EBD6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#141917;--panel:#1A201E;--ink:#E4E9E6;--ink-2:#B1BBB6;--ink-3:#7E8984;--line:#303935;--accent:#4FC3B2;--accent-soft:#1B3531;--code:#232A28;--warn:#E3B566;--warn-soft:#352914}}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font-family:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;font-size:15.5px;line-height:1.6;margin:0;padding-inline:20px}
.wrap{max-width:1100px;margin:0 auto;padding-block:36px 90px;position:relative}
h1{font-family:"Source Serif 4",Georgia,serif;font-size:30px;margin:6px 0 8px}
h2{font-family:"Source Serif 4",Georgia,serif;font-size:21px;margin:30px 0 8px}
a{color:var(--accent)} code{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:.86em;background:var(--code);padding:1px 5px;border-radius:3px}
.eyebrow{font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-3)}
.graph{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;overflow:auto;max-width:100%}
.graph svg{max-width:none;height:auto}
.warn{border-left:3px solid var(--warn);background:var(--warn-soft);padding:10px 14px;border-radius:0 5px 5px 0}
table{border-collapse:collapse;width:100%;font-size:14px}th{text-align:left;color:var(--ink-3);font-size:12px;text-transform:uppercase;padding:8px 10px;border-bottom:1px solid var(--line)}td{padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:6px}
nav a{margin-right:12px}
html[data-lang="fr"] [lang="en"]{display:none!important}
html:not([data-lang="fr"]) [lang="fr"]{display:none!important}
.langsw{position:absolute;top:30px;right:0;display:inline-flex;border:1px solid var(--line);border-radius:999px;overflow:hidden;background:var(--panel)}
.langsw button{font:500 12px/1 inherit;color:var(--ink-2);background:transparent;border:0;padding:6px 11px;cursor:pointer}
.langsw button[aria-pressed="true"]{background:var(--accent);color:var(--bg)}
"""

JS = """
(function(){var K="scimba-doc-lang",d=document.documentElement,l="en";
try{l=localStorage.getItem(K)==="fr"?"fr":"en"}catch(e){}
function set(v,s){d.setAttribute("data-lang",v);d.setAttribute("lang",v);
var b=document.querySelectorAll(".langsw button");
for(var i=0;i<b.length;i++)b[i].setAttribute("aria-pressed",b[i].getAttribute("data-set-lang")===v?"true":"false");
if(s){try{localStorage.setItem(K,v)}catch(e){}}}
set(l,false);document.addEventListener("DOMContentLoaded",function(){set(l,false)});
document.addEventListener("click",function(e){var b=e.target.closest&&e.target.closest("[data-set-lang]");
if(b){l=b.getAttribute("data-set-lang");set(l,true)}});})();
"""

MERMAID_BOOT = (
    '<script src="%s"></script><script>\n'
    "var dark=window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches;\n"
    "mermaid.initialize({startOnLoad:true,securityLevel:'loose',maxEdges:20000,"
    "maxTextSize:2000000,theme:dark?'dark':'neutral',flowchart:{htmlLabels:false,curve:'basis'}});\n"
    "</script>" % MERMAID
)


def en_fr(en: str, fr: str, tag: str = "span") -> str:
    return f'<{tag} lang="en">{en}</{tag}><{tag} lang="fr">{fr}</{tag}>'


def page(title_en: str, title_fr: str, body: str, mermaid: bool) -> str:
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title_en)}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{CSS}</style>
<script>{JS}</script>
<body><div class="wrap">
<div class="langsw" role="group" aria-label="Language / Langue"><button type="button" data-set-lang="en" aria-pressed="true">EN</button><button type="button" data-set-lang="fr" aria-pressed="false">FR</button></div>
<nav>{en_fr('<a href="../index.html">doc_dev index</a><a href="index.html">all subpackages</a>', '<a href="../index.html">Sommaire doc_dev</a><a href="index.html">Tous les sous-paquets</a>')}</nav>
{body}
</div>
{MERMAID_BOOT if mermaid else ""}
</body>
</html>
"""


def graph_block(svg: str | None, mer: str) -> str:
    if svg:
        return f'<div class="graph">{svg}</div>'
    return f'<div class="graph"><pre class="mermaid">\n{html.escape(mer, quote=False)}\n</pre></div>'


def cycle_html(title_en: str, title_fr: str, cycles: list[list[str]], pkg: str) -> str:
    if not cycles:
        return f"<h3>{en_fr(title_en, title_fr)}</h3><p>{en_fr('None.', 'Aucun.')}</p>"
    items = "".join(
        "<li>"
        + ", ".join(f"<code>{html.escape(short(m, pkg))}</code>" for m in c)
        + "</li>"
        for c in cycles
    )
    return f"<h3>{en_fr(title_en, title_fr)}</h3><ul>{items}</ul>"


def package_page(pkg_name, mods, edges, svg_ok) -> tuple[str, dict]:
    pkg = f"{TOP}.{pkg_name}"
    nodes = sorted(m for m in mods if m == pkg or m.startswith(pkg + "."))
    nodeset = set(nodes)
    sub = {e: k for e, k in edges.items() if e[0] in nodeset and e[1] in nodeset}
    cyc_top = cycles_of(nodes, sub, {"top"})
    cyc_all = cycles_of(nodes, sub, {"top", "lazy"})
    in_cycle = {m for c in cyc_top for m in c}
    fan_in: dict[str, int] = defaultdict(int)
    fan_out: dict[str, int] = defaultdict(int)
    for (a, b), k in sub.items():
        if k != "type":
            fan_out[a] += 1
            fan_in[b] += 1
    svg = dot_svg(pkg, nodes, sub, in_cycle) if svg_ok else None
    mer = mermaid_source(pkg, nodes, sub, in_cycle)
    counts = {
        k: sum(1 for v in sub.values() if v == k) for k in ("top", "lazy", "type")
    }
    hub = sorted(nodes, key=lambda n: (-fan_in[n], n))[:12]
    rows = "".join(
        f"<tr><td><code>{html.escape(short(n, pkg))}</code></td><td>{fan_in[n]}</td><td>{fan_out[n]}</td></tr>"
        for n in hub
    )
    body = f"""
<div class="eyebrow">scimba · jax · import graph</div>
<h1><code>{pkg_name}</code></h1>
<p>{
        en_fr(
            f"{len(nodes)} modules, {counts['top']} module-level imports, {counts['lazy']} lazy imports (dashed), {counts['type']} type-checking imports (dotted). Red: modules in an import cycle at module level. Generated by <code>python doc_dev/tools/import_graph.py</code>.",
            f"{len(nodes)} modules, {counts['top']} imports de module, {counts['lazy']} imports paresseux (tirets), {counts['type']} imports de typage (pointillés). Rouge : modules pris dans un cycle d'imports au niveau du module. Généré par <code>python doc_dev/tools/import_graph.py</code>.",
            "span",
        )
    }</p>
<h2>{en_fr("Cycles", "Cycles")}</h2>
{
        cycle_html(
            "At module level (can fail at import)",
            "Au niveau du module (peuvent échouer à l'import)",
            cyc_top,
            pkg,
        )
    }
{
        cycle_html(
            "Counting lazy imports too",
            "En comptant aussi les imports paresseux",
            cyc_all,
            pkg,
        )
    }
<h2>{en_fr("Most imported modules", "Modules les plus importés")}</h2>
<div class="tablewrap"><table><thead><tr><th>{en_fr("Module", "Module")}</th><th>{
        en_fr("imported by", "importé par")
    }</th><th>{en_fr("imports", "importe")}</th></tr></thead><tbody>{
        rows
    }</tbody></table></div>
<h2>{en_fr("Graph", "Graphe")}</h2>
{graph_block(svg, mer)}
"""
    info = dict(
        modules=len(nodes),
        top=counts["top"],
        lazy=counts["lazy"],
        cycles_top=len(cyc_top),
        cycles_all=len(cyc_all),
        svg=bool(svg),
    )
    return page(
        f"Import graph: {pkg_name}", f"Graphe d'imports : {pkg_name}", body, not svg
    ), info


def summary_page(mods, edges, packages, infos, svg_ok) -> tuple[str, int]:
    def top_of(m: str) -> str | None:
        parts = m.split(".")
        return parts[1] if len(parts) > 1 else None

    agg: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for (a, b), k in edges.items():
        ta, tb = top_of(a), top_of(b)
        if ta and tb and ta != tb and ta in packages and tb in packages and k != "type":
            agg[(ta, tb)][0 if k == "top" else 1] += 1
    succ_top = defaultdict(set)
    succ_all = defaultdict(set)
    for (a, b), (t, l) in agg.items():
        succ_all[a].add(b)
        if t:
            succ_top[a].add(b)
    cyc_top = sccs(sorted(packages), succ_top)
    cyc_all = sccs(sorted(packages), succ_all)
    in_cycle = {m for c in cyc_top for m in c}
    lines = ["flowchart LR"]
    for p in sorted(packages):
        lines.append(f'  {nid(p)}["{p}"]')
    links = []
    for i, ((a, b), (t, l)) in enumerate(sorted(agg.items())):
        arrow = "-->" if t else "-.->"
        lines.append(f"  {nid(a)} {arrow}|{t + l}| {nid(b)}")
        if a in in_cycle and b in in_cycle and t:
            links.append(i)
    if links:
        lines.append(
            f"  linkStyle {','.join(map(str, links))} stroke:#C0392B,stroke-width:2px"
        )
    mer = "\n".join(lines)
    svg = None
    if svg_ok and shutil.which("dot"):
        out = ["digraph G {", "rankdir=LR;", "node [shape=box,fontsize=11];"]
        for p in sorted(packages):
            out.append(f'"{p}" [URL="{p}.html"];')
        for (a, b), (t, l) in sorted(agg.items()):
            out.append(
                f'"{a}" -> "{b}" [label="{t + l}",style={"solid" if t else "dashed"}];'
            )
        out.append("}")
        try:
            r = subprocess.run(
                ["dot", "-Tsvg"],
                input="\n".join(out),
                capture_output=True,
                text=True,
                check=True,
            )
            svg = r.stdout[r.stdout.find("<svg") :]
        except (subprocess.CalledProcessError, OSError):
            svg = None
    rows = "".join(
        f'<tr><td><a href="{p}.html"><code>{p}</code></a></td><td>{i["modules"]}</td><td>{i["top"]}</td>'
        f"<td>{i['lazy']}</td><td>{i['cycles_top']}</td><td>{i['cycles_all']}</td></tr>"
        for p, i in sorted(infos.items())
    )

    def cyc(title_en, title_fr, cycles):
        if not cycles:
            return (
                f"<h3>{en_fr(title_en, title_fr)}</h3><p>{en_fr('None.', 'Aucun.')}</p>"
            )
        li = "".join(
            "<li>" + ", ".join(f"<code>{m}</code>" for m in c) + "</li>" for c in cycles
        )
        return f"<h3>{en_fr(title_en, title_fr)}</h3><ul>{li}</ul>"

    body = f"""
<div class="eyebrow">scimba · jax · import graph</div>
<h1>{en_fr("Imports between subpackages", "Imports entre sous-paquets")}</h1>
<p>{
        en_fr(
            "One page per top-level subpackage of <code>src/scimba_jax</code>; the arrows below count imports from one subpackage to another (solid: at least one module-level import, dashed: only lazy imports). Regenerate with <code>python doc_dev/tools/import_graph.py</code>.",
            "Une page par sous-paquet de premier niveau de <code>src/scimba_jax</code> ; les flèches comptent les imports d'un sous-paquet vers un autre (trait plein : au moins un import au niveau du module, tirets : imports paresseux seulement). Régénérer avec <code>python doc_dev/tools/import_graph.py</code>.",
        )
    }</p>
{
        cyc(
            "Cycles between subpackages (module level)",
            "Cycles entre sous-paquets (niveau du module)",
            cyc_top,
        )
    }
{cyc("Counting lazy imports too", "En comptant aussi les imports paresseux", cyc_all)}
<h2>{en_fr("Subpackages", "Sous-paquets")}</h2>
<div class="tablewrap"><table><thead><tr><th>{
        en_fr("Subpackage", "Sous-paquet")
    }</th><th>{en_fr("modules", "modules")}</th><th>{
        en_fr("module-level imports", "imports de module")
    }</th><th>{en_fr("lazy", "paresseux")}</th><th>{
        en_fr("cycles (module level)", "cycles (module)")
    }</th><th>{en_fr("cycles (all)", "cycles (tous)")}</th></tr></thead><tbody>{
        rows
    }</tbody></table></div>
<h2>{en_fr("Graph", "Graphe")}</h2>
{graph_block(svg, mer)}
"""
    return page(
        "Import graph: subpackages", "Graphe d'imports : sous-paquets", body, not svg
    ), len(cyc_top)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", default=os.path.join(ROOT, "src", TOP))
    ap.add_argument("--out", default=os.path.join(ROOT, "doc_dev", "graphs"))
    ap.add_argument("--no-svg", action="store_true")
    args = ap.parse_args()
    src = os.path.abspath(args.src)
    mods = collect_modules(src)
    edges = build_edges(mods)
    packages = sorted(
        d
        for d in os.listdir(src)
        if os.path.isdir(os.path.join(src, d))
        and d not in ("__pycache__",)
        and f"{TOP}.{d}" in mods
        or (
            os.path.isdir(os.path.join(src, d))
            and any(m.startswith(f"{TOP}.{d}.") for m in mods)
        )
    )
    packages = sorted(set(packages))
    os.makedirs(args.out, exist_ok=True)
    infos = {}
    for p in packages:
        text, info = package_page(p, mods, edges, not args.no_svg)
        infos[p] = info
        with open(os.path.join(args.out, f"{p}.html"), "w", encoding="utf-8") as fh:
            fh.write(text)
    text, n_cycles = summary_page(mods, edges, set(packages), infos, not args.no_svg)
    with open(os.path.join(args.out, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(text)
    for p, i in infos.items():
        print(
            f"{p:26s} modules={i['modules']:4d} top={i['top']:4d} lazy={i['lazy']:4d} "
            f"cycles(top)={i['cycles_top']} cycles(all)={i['cycles_all']}"
        )
    print(f"subpackage cycles at module level: {n_cycles}; pages in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
