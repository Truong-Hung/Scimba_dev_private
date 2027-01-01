"""Untracked copies of the benchmarked examples, rewritten through the scimba layer.

Usage: make_scimba_copies.py FILE...   writes FILE with the suffix __scimba.py.
"""

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "double_backend_2026-10-05"))
from pass_a_codemod import rewrite  # noqa: E402

for name in sys.argv[1:]:
    path = pathlib.Path(name)
    out = path.with_name(path.stem + "__scimba.py")
    src = rewrite(path.read_text())
    # x.size: an attribute on JAX, a method on torch
    receiver = r"[A-Za-z_]\w*(?:\(\))?(?:\.[A-Za-z_]\w*(?:\(\))?)*"
    src = re.sub(rf"(?<![\w.])({receiver})\.size\b(?!\()", r"scimba.xp.size(\1)", src)
    out.write_text(src)
    print(out)
