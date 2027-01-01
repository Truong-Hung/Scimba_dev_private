"""Refresh the ``file:line`` column of these pages.

Thin wrapper of ``docs/scripts/update_doc_math_refs.py`` on this folder.
"""

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], HERE]
runpy.run_path(
    os.path.join(
        HERE, "..", "..", "..", "..", "docs", "scripts", "update_doc_math_refs.py"
    ),
    run_name="__main__",
)
