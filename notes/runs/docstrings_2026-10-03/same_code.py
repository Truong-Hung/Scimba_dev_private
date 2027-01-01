"""Check that a docstring/comment rewrite changed no code.

For each Python file changed against a git revision, compare the AST of the
old and new versions with every docstring removed (comments are not in the
AST). Any difference is printed and the exit status is 1.

Usage (from the repository root):
    python notes/runs/docstrings_2026-10-03/same_code.py [REV] [PATH ...]
REV defaults to HEAD; PATHs restrict the files checked.
"""

import ast
import subprocess
import sys


def stripped(source: str) -> str:
    """The AST dump of ``source`` without docstrings.

    Args:
        source: Python source.

    Returns:
        ``ast.dump`` of the tree, docstrings removed.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def main() -> int:
    """Compare every changed file; print the differing ones.

    Returns:
        0 when no code changed, 1 otherwise.
    """
    rev = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
    paths = sys.argv[2:]
    changed = subprocess.run(
        ["git", "diff", "--name-only", rev, "--", *paths],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    bad = 0
    checked = 0
    for path in changed:
        if not path.endswith(".py"):
            continue
        old = subprocess.run(
            ["git", "show", f"{rev}:{path}"], capture_output=True, text=True
        )
        if old.returncode != 0:
            continue  # a new file: nothing to compare
        checked += 1
        try:
            same = stripped(old.stdout) == stripped(open(path).read())
        except SyntaxError as error:
            print(f"SYNTAX {path}: {error}")
            bad += 1
            continue
        if not same:
            print(f"CODE CHANGED {path}")
            bad += 1
    print(f"{checked} files checked, {bad} with a code change")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
