"""Refresh the ``file:line`` column of the reference tables of the doc_math pages.

Every module may keep HTML math docs in a ``doc_math/`` folder (see
``src/scimba_jax/rom/doc_math``). Each table row names a function
(``Class.method``, ``name``, or several joined by `` / ``) and the file it lives
in (a link relative to the page); the line is recomputed from the source, so
the pages can be updated after the code moves:
``python docs/scripts/update_doc_math_refs.py [doc_math folders]``
(no argument: every ``src/scimba_jax/**/doc_math`` folder).
"""

import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOC = ""
PAGE = ""
# (page, function cell, file) of every row whose name is no longer in its file
STALE = []
ROW = re.compile(
    r'<tr><td>(.*?)</td><td><code>(.*?)</code></td><td><a href="(.*?)">'
    r"<code>(.*?):([^<]*)</code></a></td></tr>"
)


def _lines(path):
    with open(os.path.normpath(DOC + path)) as f:
        return f.read().split("\n")


def find(path, name, cls=None):
    """The 1-based line of ``name`` (a ``Class.method`` or a top-level name)."""
    lines = _lines(path)
    if "." in name:
        cls, name = name.split(".", 1)
    if cls:
        start = next(
            i
            for i, text in enumerate(lines)
            if re.match(rf"class {re.escape(cls)}\b", text)
        )
        for i in range(start, len(lines)):
            if re.match(rf"    def {re.escape(name)}\(", lines[i]) or re.match(
                rf"    {re.escape(name)}\s*(:[^=]*)?=", lines[i]
            ):
                return i + 1
            if i > start and re.match(r"class \w", lines[i]):
                break
        raise KeyError((path, cls, name))
    for i, text in enumerate(lines):
        if re.match(rf"(def|class) {re.escape(name)}\b", text) or re.match(
            rf"{re.escape(name)}\s*(:[^=]*)?=", text
        ):
            return i + 1
    raise KeyError((path, name))


def _fix_table(table):
    context = [None]

    def replace(m):
        try:
            return _fix_row(m, context)
        except (KeyError, StopIteration, FileNotFoundError):
            STALE.append((os.path.relpath(PAGE, ROOT), m.group(2), m.group(3)))
            return m.group(0)

    return ROW.sub(replace, table)


def _fix_row(m, context):
    """One table row with its line column recomputed from the source."""
    what, fn, path, disp, _ = m.groups()
    # bilingual pages wrap the words of this cell in lang spans: logic reads the English
    en = re.sub(r"<[^>]+>", "", re.sub(r'<span lang="fr">.*?</span>', "", what))
    main = re.sub(r"\s*\(.*?\)", "", fn).strip()
    names = [n.strip() for n in main.split("/")]
    if en in ("the class", "the base class") or en.startswith("the builder"):
        context[0] = names[0]
    cls, found = None, []
    for n in names:
        if "." in n:
            cls = n.split(".")[0]
            found.append(find(path, n))
            continue
        owner = cls or context[0]
        try:
            found.append(
                find(path, n, owner) if owner and n != owner else find(path, n)
            )
        except (KeyError, StopIteration):
            found.append(find(path, n))
    line = ", ".join(map(str, found))
    for inner in re.findall(r"\((.*?)\)", fn):
        ids = re.findall(r"_?[a-z]\w*", inner.replace("kinds in", ""))
        if ids and ids[0] != "k":
            line += f" ({find(path, ids[0], cls)})"
    return (
        f'<tr><td>{what}</td><td><code>{fn}</code></td><td><a href="{path}">'
        f"<code>{disp}:{line}</code></a></td></tr>"
    )


def update_folder(folder):
    """Rewrite every page of one doc_math folder in place."""
    global DOC, PAGE
    DOC = os.path.abspath(folder) + os.sep
    for page in sorted(glob.glob(DOC + "*.html")):
        PAGE = page
        with open(page) as f:
            text = f.read()
        text = re.sub(
            r"<table>.*?</table>", lambda m: _fix_table(m.group(0)), text, flags=re.S
        )
        with open(page, "w") as f:
            f.write(text)
        print("updated", os.path.relpath(page, ROOT))


def main():
    """Update the folders given on the command line, or every doc_math folder."""
    folders = sys.argv[1:] or sorted(
        glob.glob(
            os.path.join(ROOT, "src", "scimba_jax", "**", "doc_math"), recursive=True
        )
    )
    for folder in folders:
        update_folder(folder)
    for page, fn, path in STALE:
        print(f"STALE {page}: {fn} not found in {path}")
    sys.exit(1 if STALE else 0)


if __name__ == "__main__":
    main()
