#!/bin/zsh
# compile the FEM residual on torch; show the error and where the unknown int u0 was made
S=/private/tmp/claude-502/-Users-franck-Desktop-projets-Gitlab-SciML-scimba/a5db905e-2039-4e40-9928-717eb313e7f2/scratchpad
cd /Users/franck/Desktop/projets/Gitlab_SciML/scimba
: "the Python part is compile_residual.py"; true <<'PY'
import sys, torch, warnings, time
warnings.filterwarnings("ignore")
import scimba
scimba.set_backend("torch")
src = open("notes/runs/double_backend_2026-10-05/fem_prototype.py").read()
ns = {}; exec(compile(src[: src.index("# ── Matrix-free solve")], "fem_head", "exec"), ns)
scheme = ns["make_assembler"](); cls = type(scheme)
f = scimba.jit(lambda s, d: cls._assembly_scheme_pure(s, d), torch_compile=True)
t0 = time.perf_counter(); r = f(scheme, scheme.variables.dofsl); t1 = time.perf_counter()
r = f(scheme, scheme.variables.dofsl); t2 = time.perf_counter()
ref = cls._assembly_scheme_pure(scheme, scheme.variables.dofsl)
print(f"COMPILED OK first {t1-t0:.1f}s second {1e3*(t2-t1):.1f}ms max|diff| {float((r-ref).abs().max()):.2e}")
PY
TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL="u0" TORCH_LOGS="dynamic" SCIMBA_TORCH_STRICT_JIT=1 timeout 900 .venv/bin/python notes/runs/double_backend_2026-10-05/compile_residual.py > $S/cr.log 2>&1
grep -E "COMPILED OK|^[a-zA-Z_.]*(Error|Unsupported)" $S/cr.log | head -3 | cut -c1-220
L=$(grep -n "create_unbacked_symint u0 " $S/cr.log | head -1 | cut -d: -f1)
if [ -n "$L" ]; then sed -n "${L}p" $S/cr.log | sed -E 's/.*create_unbacked_symint/u0:/' | cut -c1-220; sed -n "$L,$((L+70))p" $S/cr.log | grep -E "File \".*src/scimba" | sed -E 's#.*/src/##' | tail -4; fi
