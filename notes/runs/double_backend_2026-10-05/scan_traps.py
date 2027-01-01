"""List the silent torch traps of pass B in scimba_jax (array methods whose
torch meaning differs from jax.numpy without raising).

Run: python scan_traps.py [--all]   (from the repository root)
A receiver assigned from np.* in the same function is skipped (numpy keeps the
numpy meaning); everything else is listed, for review by hand.
"""

import ast
import pathlib
import subprocess
import sys
from collections import defaultdict

FILES = [
    f
    for f in subprocess.run(
        ["git", "ls-files", "src/scimba_jax"], capture_output=True, text=True, check=True
    ).stdout.split()
    if f.endswith(".py")
]
NP_ROOTS = {"np", "numpy", "math", "scimba"}  # scimba.xp.* already has the jnp meaning


def root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return node.id if isinstance(node, ast.Name) else None


def is_numpy_expr(node, np_names):
    root = root_name(node)
    if root in NP_ROOTS or root in np_names:
        return True
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
        "numpy",
        "tolist",
    )


class Scanner(ast.NodeVisitor):
    def __init__(self, path, lines):
        self.path, self.lines, self.hits = path, lines, defaultdict(list)
        self.np_names = [set()]

    def hit(self, kind, node):
        self.hits[kind].append((node.lineno, self.lines[node.lineno - 1].strip()))

    def visit_FunctionDef(self, node):
        self.np_names.append(set())
        self.generic_visit(node)
        self.np_names.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def np_ok(self, node):
        return is_numpy_expr(node, set().union(*self.np_names))

    def visit_Assign(self, node):
        if self.np_ok(node.value):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        self.np_names[-1].add(n.id)
        self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Attribute) and not self.np_ok(f.value):
            has_axis = any(k.arg in ("axis", "keepdims") for k in node.keywords) or bool(node.args)
            if f.attr in ("max", "min") and has_axis:
                self.hit(".max/.min(axis)", node)
            elif f.attr in ("sort", "argsort") and root_name(f.value) not in ("self",):
                if not isinstance(f.value, (ast.List, ast.Name)) or True:
                    self.hit(".sort()", node)
            elif f.attr == "repeat":
                self.hit(".repeat()", node)
            elif f.attr == "split" and not isinstance(f.value, ast.Constant):
                self.hit(".split()", node)
            elif f.attr in ("std", "var"):
                self.hit(".std/.var()", node)
        self.generic_visit(node)

    def visit_Compare(self, node):
        for side in (node.left, *node.comparators):
            if isinstance(side, ast.Attribute) and side.attr == "size" and not self.np_ok(side.value):
                self.hit(".size in a comparison", node)
            if isinstance(side, ast.Attribute) and side.attr == "dtype":
                others = [s for s in (node.left, *node.comparators) if s is not side]
                if any(root_name(o) in NP_ROOTS for o in others):
                    self.hit("dtype == np.*", node)
        self.generic_visit(node)

    def visit_If(self, node):
        t = node.test
        if isinstance(t, ast.UnaryOp):
            t = t.operand
        if isinstance(t, ast.Attribute) and t.attr == "size" and not self.np_ok(t.value):
            self.hit(".size as a truth value", node)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        v = node.value
        simple = (
            isinstance(v, (ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.ListComp))
            or (isinstance(v, ast.Call) and root_name(v) in ("len", "int", "str", "float", "list", "tuple", "sum"))
            or (isinstance(v, ast.BinOp) and any(isinstance(x, (ast.Constant, ast.JoinedStr)) and isinstance(getattr(x, "value", None), str) for x in (v.left, v.right)))
        )
        if not simple and not self.np_ok(node.target) and not self.np_ok(v):
            self.hit("augmented assignment", node)
        self.generic_visit(node)

    def visit_Subscript(self, node):
        s = node.slice
        for sl in (s.elts if isinstance(s, ast.Tuple) else [s]):
            if isinstance(sl, ast.Slice) and isinstance(sl.step, ast.UnaryOp) and not self.np_ok(node.value):
                self.hit("negative-step slice", node)
        self.generic_visit(node)


totals = defaultdict(int)
report = defaultdict(list)
for f in FILES:
    src = pathlib.Path(f).read_text()
    sc = Scanner(f, src.splitlines())
    sc.visit(ast.parse(src))
    for kind, hits in sc.hits.items():
        totals[kind] += len(hits)
        report[kind] += [(f, ln, code) for ln, code in hits]
for kind in sorted(totals, key=lambda k: -totals[k]):
    print(f"{totals[kind]:4d}  {kind}")
if "--all" in sys.argv:
    for kind in sorted(report):
        print(f"\n=== {kind}")
        for f, ln, code in report[kind]:
            print(f"{f.replace('src/scimba_jax/', '')}:{ln}: {code[:110]}")
