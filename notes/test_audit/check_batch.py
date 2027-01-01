"""Check that a test-reduction batch keeps the src coverage.

Usage (same src revision for both runs, -n 2, fresh process each):
  COVERAGE_FILE=$S/before.cov .venv/bin/python -m pytest tests/test_jax/<dir> -n 2 -p no:cacheprovider --cov=src/scimba_jax --cov-report=
  ... apply the batch ...
  COVERAGE_FILE=$S/after.cov  .venv/bin/python -m pytest tests/test_jax/<dir> -n 2 -p no:cacheprovider --cov=src/scimba_jax --cov-report=
  .venv/bin/python check_batch.py $S/before.cov $S/after.cov [other.cov ...]
Lines are keyed by (file, enclosing function, stripped source text), so the
check is insensitive to line shifts. Only lines inside function bodies count.
Lines lost by the batch are listed; pass coverage files of other directories
(same src revision) as extra arguments to accept lines they cover.
"""
import ast, sys, pathlib
from coverage import CoverageData
SRC = pathlib.Path("/Users/franck/Desktop/projets/Gitlab_SciML/scimba/src/scimba_jax")
_cache = {}
def keyer(path):
    if path not in _cache:
        p = pathlib.Path(path); text = p.read_text().splitlines(); m = {}
        def visit(node, prefix):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    q = prefix + ch.name
                    for l in range(ch.body[0].lineno, ch.end_lineno + 1): m[l] = q
                    visit(ch, q + ".")
                elif isinstance(ch, ast.ClassDef): visit(ch, prefix + ch.name + ".")
                else: visit(ch, prefix)
        visit(ast.parse("\n".join(text)), "")
        _cache[path] = (m, text)
    return _cache[path]
def keys(cov):
    cd = CoverageData(basename=cov); cd.read(); out = set()
    for f in cd.measured_files():
        if not f.startswith(str(SRC)): continue
        m, text = keyer(f)
        for l in cd.lines(f) or ():
            if l in m: out.add((f.replace(str(SRC) + "/", ""), m[l], text[l - 1].strip()))
    return out
before, after = keys(sys.argv[1]), keys(sys.argv[2])
for extra in sys.argv[3:]: after |= keys(extra)
lost = sorted(before - after)
print(f"before {len(before)}  after {len(after)}  lost {len(lost)}")
for k in lost[:200]: print("LOST", *k)
sys.exit(1 if lost else 0)
