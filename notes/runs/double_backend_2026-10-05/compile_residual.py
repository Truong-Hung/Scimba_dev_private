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
