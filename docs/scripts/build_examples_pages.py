"""Build ``examples/examples_jax/<family>/index.html`` from the folders' READMEs.

Each example folder documents its cases in a ``README.md`` (problem,
discretisation, solver, results; math in ``$...$`` / ``$$...$$``, which GitLab
renders). This script renders one family's READMEs into one page, one tab per
folder, in ``examples_template.html``: MathJax for the math, file names linked
to the sources. Run it after editing a README (all families, or the ones named,
among the keys of ``FAMILIES``)::

    uv run python docs/scripts/build_examples_pages.py [fem] [dg] [vf] [pinns] [rom] ...
"""

import html
import posixpath
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("examples_template.html")
# The template is page content; a standalone file needs its own head.
HEAD = (
    '<!doctype html>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
)
# One page per family: its root, its header, its (tab key, folder) in order.
FAMILIES = {
    "fem": {
        "root": "examples/examples_jax/fem",
        "title": "scimba FEM examples",
        "eyebrow": "scimba · jax · finite-element examples",
        "heading": "FEM examples",
        "folders": [
            ("laplacian", "solve/classical_approach/laplacian"),
            ("stokes", "solve/classical_approach/stokes"),
            ("navier_stokes", "solve/classical_approach/navier_stokes"),
            ("helmholtz", "solve/classical_approach/helmholtz"),
            ("elasticity", "solve/classical_approach/elasticity"),
            ("divdiv_curlcurl", "solve/classical_approach/divdiv_curlcurl"),
            ("general_elliptic", "solve/classical_approach/general_elliptic"),
            ("multi_materials", "solve/classical_approach/multi_materials"),
            ("domain_decomposition", "solve/classical_approach/domain_decomposition"),
            ("time_dependent", "solve/time_dependent"),
            ("advanced", "solve/time_dependent/advanced_examples"),
            ("learnable", "learnable_approach"),
        ],
    },
    "dg": {
        "root": "examples/examples_jax/dg",
        "title": "scimba DG examples",
        "eyebrow": "scimba · jax · discontinuous Galerkin examples",
        "heading": "DG examples",
        "folders": [
            ("laplacian", "classical_approach/laplacian"),
            ("general_elliptic", "classical_approach/general_elliptic"),
            ("multi_materials", "classical_approach/multi_materials"),
            ("stokes", "classical_approach/stokes"),
            ("navier_stokes", "classical_approach/navier_stokes"),
            ("space_time", "classical_approach/space_time"),
            ("time_dependent", "time_dependent"),
            ("enriched", "enriched_approach"),
            ("learnable", "learnable_approach"),
        ],
    },
    "vf": {
        "root": "examples/examples_jax/vf",
        "title": "scimba finite-volume examples",
        "eyebrow": "scimba · jax · finite-volume examples",
        "heading": "Finite-volume examples",
        "folders": [("elliptic", "."), ("hyperbolic", "hyperbolic")],
    },
    "pinns": {
        "root": "examples/examples_jax/pinns",
        "title": "scimba PINN examples",
        "eyebrow": "scimba · jax · physics-informed neural network examples",
        "heading": "PINN examples",
        "folders": [
            ("elliptic_pdes", "stationary_pdes/elliptic_pdes"),
            ("elliptic_systems", "stationary_pdes/elliptic_systems"),
            ("parabolic_pdes", "time_dependent_pdes/parabolic_pdes"),
            ("parabolic_systems", "time_dependent_pdes/parabolic_systems"),
            ("hyperbolic_pdes", "time_dependent_pdes/hyperbolic_pdes"),
            ("hyperbolic_systems", "time_dependent_pdes/hyperbolic_systems"),
            ("dispersive", "time_dependent_pdes/dispersive_systems"),
            ("odes", "odes"),
            ("inverse_problems", "inverse_problems"),
            ("optimal_transport", "optimal_transport"),
        ],
    },
    "fbpinns": {
        "root": "examples/examples_jax/fbpinns",
        "title": "scimba FBPINN examples",
        "eyebrow": "scimba · jax · finite-basis PINN examples",
        "heading": "FBPINN examples",
        "folders": [("fbpinns", ".")],
    },
    "flows": {
        "root": "examples/examples_jax/flows",
        "title": "scimba Lagrangian PINN examples",
        "eyebrow": "scimba · jax · Lagrangian PINN (density flow) examples",
        "heading": "Lagrangian PINN examples",
        "folders": [("flows", ".")],
    },
    "kernel": {
        "root": "examples/examples_jax/kernel",
        "title": "scimba kernel collocation examples",
        "eyebrow": "scimba · jax · kernel collocation examples",
        "heading": "Kernel collocation examples",
        "folders": [("stationary", "."), ("time_dependent", "time_dependent")],
    },
    "rom": {
        "root": "examples/examples_jax/rom",
        "title": "scimba reduced-order model examples",
        "eyebrow": "scimba · jax · reduced-order model examples",
        "heading": "Reduced-order model examples",
        "folders": [("linear_rom", ".")],
    },
    "fine_tuning": {
        "root": "examples/examples_jax/fine_tuning",
        "title": "scimba fine-tuning examples",
        "eyebrow": "scimba · jax · fine-tuning examples",
        "heading": "Fine-tuning examples",
        "folders": [("fine_tuning", ".")],
    },
    "neural_operators": {
        "root": "examples/examples_jax/neural_operators",
        "title": "scimba neural operator examples",
        "eyebrow": "scimba · jax · neural operator examples",
        "heading": "Neural operator examples",
        "folders": [
            ("operators_1d", "."),
            ("physic_no", "physic_no"),
            ("discrete_no", "discrete_no"),
            ("graph_based", "graph_based"),
        ],
        "exclude": ["__init__.py"],
    },
}


_RELATION = re.compile(r"=|<|>|\\le|\\ge|\\approx|\\sim|\\to|\\leftarrow|\\mapsto")
_OPERATOR = re.compile(
    r"\\nabla|\\Delta|\\partial|\\operatorname|\\sum|\\int|\\frac|\\tfrac"
    r"|\\begin|\\big|\\sqrt|\\cdot"
)


def is_equation(tex: str) -> bool:
    """Whether an inline formula reads better on its own line.

    An equation is a relation that involves an operator, or a long one; a
    symbol or a parameter value (``p``, ``\\mathbb Q_2``, ``\\nu=1``) stays in
    the sentence.

    Args:
        tex: The formula.

    Returns:
        True to display it on its own line.
    """
    tex = tex.strip()
    # A parameter value ("\\Delta t=2\\cdot10^{-5}") is data, not an equation.
    power = r"10\^\{?-?\d+\}?"
    number = rf"(-?[\d.]+(\s*\\cdot\s*{power})?|{power})"
    if re.fullmatch(r"[^=]{1,16}=\s*" + number, tex):
        return False
    # What the reader sees: a command is one glyph, braces and spaces none.
    seen = len(re.sub(r"[{}\\s]", "", re.sub(r"\\[A-Za-z]+", "x", tex)))
    if re.search(r"\\frac|\\sum|\\int|\\begin", tex) or seen >= 28:
        return True
    # A short relation ("\\partial_n u=g") stays in the sentence even with an
    # operator: alone on its line it leaves the punctuation after it orphaned.
    return bool(_RELATION.search(tex)) and (
        seen >= 16 or (seen >= 10 and bool(_OPERATOR.search(tex)))
    )


def _markdown() -> MarkdownIt:
    """CommonMark with tables, and dollar math left to MathJax.

    Returns:
        The configured parser.
    """
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    dollarmath_plugin(md, allow_space=True, allow_digits=True, double_inline=True)

    def inline(self, tokens, idx, options, env):
        tex = tokens[idx].content
        if is_equation(tex):
            # On its own line, for reading; put back inline in tables below.
            return '<span class="mdisp">\\[' + html.escape(tex) + "\\]</span>"
        return "\\(" + html.escape(tex) + "\\)"

    def block(self, tokens, idx, options, env):
        return (
            '<div class="math">\\[' + html.escape(tokens[idx].content) + "\\]</div>\n"
        )

    md.add_render_rule("math_inline", inline)
    md.add_render_rule("math_inline_double", block)
    md.add_render_rule("math_block", block)
    md.add_render_rule("math_block_label", block)
    return md


def render_folder(md: MarkdownIt, base: Path, rel: str) -> tuple[str, str]:
    """One folder's README as ``(title, html body)``.

    Args:
        md: The parser.
        base: The family's root folder.
        rel: The folder, relative to ``base``.

    Returns:
        The README's first heading and the rest of it as HTML.
    """
    folder = base / rel
    body = md.render((folder / "README.md").read_text())
    title = re.search(r"<h1>(.*?)</h1>", body)
    body = re.sub(r"<h1>.*?</h1>\n", "", body, count=1)
    # In a table cell a displayed formula would break the row: back inline.
    body = re.sub(
        r"<td>.*?</td>",
        lambda cell: re.sub(
            r'<span class="mdisp">\\\[(.*?)\\\]</span>',
            r"\\(\1\\)",
            cell.group(0),
            flags=re.S,
        ),
        body,
        flags=re.S,
    )
    # Punctuation after a displayed formula goes inside it, as in print;
    # left outside it would open the next line on its own.
    body = re.sub(
        r'<span class="mdisp">\\\[(.*?)\\\]</span>([.,;:])',
        r'<span class="mdisp">\\[\1\\,\2\\]</span>',
        body,
        flags=re.S,
    )
    body = body.replace("<table>", '<div class="tablewrap"><table>')
    body = body.replace("</table>", "</table></div>")
    body = re.sub(r"<p>⚠\s*(.*?)</p>", r'<p class="warn">\1</p>', body, flags=re.S)
    # "**Problem.**" (or "Problems.", "Results") becomes a label: the whole
    # word goes in it, the closing period is dropped.
    body = re.sub(
        r"<p><strong>((?:Problem|Method|Result)s?)\.?</strong>",
        r'<p><span class="label">\1</span>',
        body,
    )

    def link(match):
        name = match.group(1)
        if (folder / name).exists():
            href = posixpath.normpath(f"{rel}/{name}")
            return f'<a href="{href}"><code>{name}</code></a>'
        return match.group(0)

    body = re.sub(r"<code>([\w./-]+\.py)</code>", link, body)
    return (title.group(1) if title else rel), body


def build(family: str) -> None:
    """Render one family's folders and write its page.

    Args:
        family: A key of ``FAMILIES``.
    """
    config = FAMILIES[family]
    base = ROOT / config["root"]
    md = _markdown()
    tabs, sections = [], []
    for key, rel in config["folders"]:
        if not (base / rel / "README.md").exists():
            print(f"skipped {config['root']}/{rel}: no README.md")
            continue
        title, body = render_folder(md, base, rel)
        excluded = set(config.get("exclude", []))
        n_files = len([p for p in (base / rel).glob("*.py") if p.name not in excluded])
        label = html.escape(key.replace("_", " "))
        path = posixpath.normpath(f"{config['root']}/{rel}")
        tabs.append(
            f'<a class="tab" href="#{key}" data-key="{key}">'
            f'{label}<span class="count">{n_files}</span></a>'
        )
        sections.append(
            f'<section id="{key}" class="folder">'
            f'<div class="path">{path}/</div>'
            f"<h1>{title}</h1>{body}</section>"
        )
    page = (
        TEMPLATE.read_text()
        .replace("{{TITLE}}", config["title"])
        .replace("{{EYEBROW}}", config["eyebrow"])
        .replace("{{HEADING}}", config["heading"])
        .replace("{{TABS}}", "\n".join(tabs))
        .replace("{{SECTIONS}}", "\n".join(sections))
    )
    output = base / "index.html"
    output.write_text(HEAD + page)
    print(f"wrote {output.relative_to(ROOT)} ({len(sections)} folders)")


if __name__ == "__main__":
    for name in sys.argv[1:] or list(FAMILIES):
        build(name)
