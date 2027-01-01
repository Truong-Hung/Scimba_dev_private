# ruff: noqa: E501
"""Build ``src/scimba_jax/doc_math_index.html``: one page linking every doc_math folder.

Each module may keep HTML math docs in a ``doc_math/`` folder; this page lists
them by area with the title of each page, read from the pages themselves:
``python docs/scripts/build_doc_math_index.py``.
"""

import glob
import html
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src", "scimba_jax")
OUT = os.path.join(SRC, "doc_math_index.html")
#: Page head (fonts, colour tokens, light and dark themes) shared with the
#: doc_math pages; the ROM index is the reference.
HEAD_FROM = os.path.join(SRC, "rom", "doc_math", "index.html")

EXTRA_CSS = """
.area{margin-top:34px}
.area h2{font-family:"Source Serif 4","Iowan Old Style",Georgia,serif;font-weight:600;font-size:22px;margin:0 0 10px}
.mods{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,380px),1fr));gap:14px}
.mod{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;min-width:0}
.mod h3{font-size:15.5px;margin:0 0 2px}
.mod h3 a{color:var(--accent);text-decoration:none}
.mod h3 a:hover{text-decoration:underline}
.mod .path{font-family:"IBM Plex Mono",monospace;font-size:12px;color:var(--ink-3);margin-bottom:8px;overflow-wrap:anywhere}
.mod ol{margin:0;padding-left:20px;color:var(--ink-2);font-size:14px}
.mod li a{color:var(--ink-2);text-decoration:none}
.mod li a:hover{color:var(--accent)}
"""

AREAS = [
    ("Geometry and splines", ["domains", "mapping", "splines"]),
    ("Linear approximation", ["linear_approximation"]),
    ("Nonlinear approximation", ["nonlinear_approximation", "ode_approx"]),
    ("Physics", ["physical_models", "time_discrete"]),
    ("Model reduction and operators", ["rom", "neural_operator"]),
]


def _title(path):
    with open(path) as f:
        m = re.search(r"<title>(.*?)</title>", f.read(8192), re.S)
    return html.unescape(m.group(1).strip()) if m else os.path.basename(path)


def _head():
    with open(HEAD_FROM) as f:
        text = f.read()
    head = text[: text.index("</style>")]
    head = re.sub(r"<title>.*?</title>", "<title>scimba math docs</title>", head)
    # the language toggle of bilingual pages is not part of this page
    head = re.sub(r'<meta name="title-fr"[^>]*>\n?', "", head)
    head = re.sub(r"/\* lang-toggle:begin \*/.*?/\* lang-toggle:end \*/\n?", "", head, flags=re.S)
    return head + EXTRA_CSS + "</style>\n"


def main():
    """Write the index page."""
    folders = sorted(glob.glob(os.path.join(SRC, "**", "doc_math"), recursive=True))
    used, sections = set(), []
    for area, tops in AREAS:
        cards = []
        for folder in folders:
            rel = os.path.relpath(folder, SRC)
            if rel.split(os.sep)[0] not in tops:
                continue
            used.add(folder)
            pages = sorted(glob.glob(os.path.join(folder, "[0-9][0-9]_*.html")))
            items = "".join(
                f'<li><a href="{os.path.relpath(p, SRC)}">'
                f"{html.escape(_title(p))}</a></li>"
                for p in pages
            )
            module = os.path.dirname(rel).replace(os.sep, "/")
            index = os.path.join(rel, "index.html").replace(os.sep, "/")
            cards.append(
                f'<div class="mod"><h3><a href="{index}">'
                f"{html.escape(_title(os.path.join(folder, 'index.html')))}</a></h3>"
                f'<div class="path">{module}/</div><ol>{items}</ol></div>'
            )
        if cards:
            sections.append(
                f'<section class="area"><h2>{area}</h2>'
                f'<div class="mods">{"".join(cards)}</div></section>'
            )
    missing = [f for f in folders if f not in used]
    assert not missing, f"doc_math folders outside AREAS: {missing}"
    n_pages = sum(len(glob.glob(os.path.join(f, "[0-9][0-9]_*.html"))) for f in folders)
    body = (
        '<body><div class="wrap"><header>'
        '<div class="eyebrow">scimba · jax · math documentation</div>'
        '<h1 class="site">Math docs of the library</h1>'
        "<p>Each module keeps HTML pages next to its code that explain its "
        "mathematics and name the file and function implementing each piece. "
        f"{len(folders)} modules, {n_pages} pages. File:line references are "
        "refreshed by <code>python docs/scripts/update_doc_math_refs.py</code>.</p>"
        '<p>To learn how to code in scimba: <a href="../../doc_dev/index.html">'
        "developer documentation</a> (concept maps, decision trees, how-to guides).</p>"
        "</header>" + "".join(sections) + "</div></body></html>\n"
    )
    with open(OUT, "w") as f:
        f.write(_head() + body)
    print(
        "wrote", os.path.relpath(OUT, ROOT), len(folders), "modules", n_pages, "pages"
    )


if __name__ == "__main__":
    main()
