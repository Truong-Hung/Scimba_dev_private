"""Reduce the docstrings of private functions and special methods to their summary.

A function whose name starts with ``_`` (private or dunder) keeps only the
first paragraph of its docstring, on one line when it fits. Run from the
repository root on the files to rewrite:
    python notes/runs/docstrings_2026-10-03/one_line_private.py FILE ...
"""

import ast
import inspect
import sys
import textwrap

WIDTH = 88


def summary(doc: str) -> str:
    """The first paragraph of a docstring, joined on one line.

    Args:
        doc: The raw docstring.

    Returns:
        The summary.
    """
    lines = inspect.cleandoc(doc).splitlines()
    out = []
    for line in lines:
        if not line.strip() or line.strip().rstrip(":") in ("Args", "Returns", "Raises", "Yields"):
            break
        out.append(line.strip())
    return " ".join(out)


def rewrite(path: str) -> int:
    """Rewrite one file in place.

    Args:
        path: The file.

    Returns:
        The number of docstrings rewritten.
    """
    source = open(path).read()
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    targets = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("_"):
            continue
        first = node.body[0] if node.body else None
        if not (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            continue
        text = summary(first.value.value)
        if not text:
            continue
        targets.append((first, text))
    count = 0
    for expr, text in sorted(targets, key=lambda t: -t[0].lineno):
        start, end = expr.lineno - 1, expr.end_lineno - 1
        indent = " " * expr.col_offset
        head = lines[start][expr.col_offset :]
        prefix = "r" if head[:1] in "rR" and "\\" in text else ""
        one = f'{indent}{prefix}"""{text}"""\n'
        if len(one) - 1 <= WIDTH and not text.endswith('"'):
            new = [one]
        else:
            wrapped = textwrap.wrap(text, WIDTH - len(indent) - 3)
            new = [f'{indent}{prefix}"""{wrapped[0]}\n']
            new += [f"{indent}{w}\n" for w in wrapped[1:]]
            new.append(f'{indent}"""\n')
        tail = lines[end][expr.end_col_offset :]
        if tail.strip():
            raise ValueError(f"{path}:{expr.lineno}: code after the docstring")
        if lines[start : end + 1] != new:
            lines[start : end + 1] = new
            count += 1
    open(path, "w").write("".join(lines))
    return count


if __name__ == "__main__":
    total = sum(rewrite(p) for p in sys.argv[1:])
    print(f"{total} docstrings rewritten")
