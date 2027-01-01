import shutil
import sys
from pathlib import Path

from scimba_common.version import __version__

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from sphinx.application import Sphinx


def copy_examples(app: Sphinx, exception: Exception | None) -> None:
    """
    Copy the examples directory to the build output directory after building HTML.

    Args:
        app: The Sphinx application instance.
        exception: Exception raised during build, or None if no exception.
    """
    if app.builder.name == "html" and not exception:
        src = (Path(app.srcdir).parent / "examples").resolve()
        dst = Path(app.outdir) / "examples"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def run_examples_index(app: Sphinx):
    """
    Generate _examples_torch_index.md and _examples_jax_index.md in docs/ only if content changes (avoid autobuild loop).

    Args:
        app: The Sphinx application instance.
    """
    import filecmp
    import sys
    import tempfile
    from pathlib import Path

    project_root = Path(app.srcdir).parent
    sys.path.insert(0, f"{app.srcdir}/scripts")
    from gen_examples_index import (
        generate_examples_jax_index,
        generate_examples_torch_index,
    )

    # Generate torch examples index
    # If examples/examples_torch exists, use it. Otherwise, use examples/ (minus examples_jax)
    torch_root = project_root / "examples" / "examples_torch"
    old_examples_root = project_root / "examples"

    if torch_root.exists():
        # New structure: examples/examples_torch/
        root = torch_root
    elif old_examples_root.exists():
        # Old structure: everything in examples/ except examples_jax is torch
        root = old_examples_root
    else:
        root = None

    if root is not None:
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            generate_examples_torch_index(
                out_path=tmp_path, root=root, project_root=project_root
            )
            tmp.flush()
        target_path = Path(app.srcdir) / "_examples_torch_index.md"
        if not target_path.exists() or not filecmp.cmp(
            tmp_path, target_path, shallow=False
        ):
            target_path.write_text(
                tmp_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
        tmp_path.unlink()

    # Generate jax examples index (if directory exists)
    jax_root = project_root / "examples" / "examples_jax"
    if jax_root.exists():
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            generate_examples_jax_index(
                out_path=tmp_path, root=jax_root, project_root=project_root
            )
            tmp.flush()
        target_path = Path(app.srcdir) / "_examples_jax_index.md"
        if not target_path.exists() or not filecmp.cmp(
            tmp_path, target_path, shallow=False
        ):
            target_path.write_text(
                tmp_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
        tmp_path.unlink()


def setup(app):
    app.connect("builder-inited", run_examples_index)
    app.connect("build-finished", copy_examples)


project = "Scimba"
copyright = "2025, IRMA"
author = "Emmanuel Franck, Rémi Imbach, Victor Michel-Dansac"
version = __version__
release = __version__

extensions = [
    "myst_parser",
    "sphinx_design",
    "nbsphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_autodoc_typehints",
]

myst_enable_extensions = [
    "amsmath",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]

autosummary_generate = True  # Turn on sphinx.ext.autosummary

# Configuration for nbsphinx - avoid Pygments warnings
# Use python3 instead of ipython3 to avoid the warning
nbsphinx_codecell_lexer = "python3"

templates_path = ["_templates"]
# Furo's default sidebar, plus a link to the experimental website right under
# the "Scimba" title (docs/_templates/sidebar/experimental-website.html).
html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/experimental-website.html",
        "sidebar/search.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/ethical-ads.html",
        "sidebar/scroll-end.html",
        "sidebar/variant-selector.html",
    ]
}
# The example folders' README.md are math notes rendered by
# docs/scripts/build_examples_pages.py into examples/examples_jax/*/index.html;
# `docs/examples` links to `../examples`, so without this Sphinx would pick them
# up as orphan documents (a warning each, fatal under --fail-on-warning).
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "examples/**/README.md",
]

html_theme = "furo"
html_theme_options = {
    "source_edit_link": "https://gitlab.com/scimba/scimba/-/edit/main/docs/{filename}",
    "source_view_link": "https://gitlab.com/scimba/scimba/-/blob/main/docs/{filename}",
    "footer_icons": [
        {
            "name": "GitLab",
            "url": "https://gitlab.com/scimba/scimba/",
            "html": "",
            "class": "fa-brands fa-solid fa-gitlab fa-2x",
        },
    ],
}
html_static_path = ["_static"]
html_css_files = [
    "styles/furo.css",
    "custom.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/fontawesome.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/solid.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/brands.min.css",
]
add_module_names = False
autodoc_default_options = {
    "members": True,  # documentation of all members
    "show-inheritance": True,
    "member-order": "bysource",
    "private-members": False,
}
