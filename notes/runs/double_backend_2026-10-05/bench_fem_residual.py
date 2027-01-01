import time, statistics, warnings, torch
warnings.filterwarnings("ignore")
import scimba
scimba.set_backend("torch")
src = open("notes/runs/double_backend_2026-10-05/fem_prototype.py").read()
ns = {}; exec(compile(src[: src.index("# ── Matrix-free solve")], "fem_head", "exec"), ns)
scheme = ns["make_assembler"](); cls = type(scheme); d = scheme.variables.dofsl
eager = lambda: cls._assembly_scheme_pure(scheme, d)
comp = scimba.jit(lambda s, x: cls._assembly_scheme_pure(s, x), torch_compile=True)
t0 = time.perf_counter(); r = comp(scheme, d); t_first = time.perf_counter() - t0
def timed(f, n=10):
    f(); ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return 1e3 * statistics.median(ts)
print(f"compile (first call): {t_first:.1f} s")
print(f"residual eager:    {timed(eager):8.2f} ms")
print(f"residual compiled: {timed(lambda: comp(scheme, d)):8.2f} ms")
print(f"max |compiled - eager| = {float((comp(scheme, d) - eager()).abs().max()):.2e}")
