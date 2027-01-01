"""First call (compile) and steady time of the FEM solves, with chosen functions compiled."""
import os, time, statistics, warnings
warnings.filterwarnings("ignore")
import scimba
scimba.set_backend(os.environ.get("SCIMBA_BACKEND", "torch"))
if scimba.get_backend() == "torch" and os.environ.get("WRAP"):
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme as C1
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import EllipticFEschemeMonoSpace as C2
    for name in os.environ["WRAP"].split(","):
        for cls in (C2, C1):
            if name in cls.__dict__:
                raw = cls.__dict__[name]
                setattr(cls, name, staticmethod(scimba.jit(raw.__func__, torch_compile=True)))
src = open("notes/runs/double_backend_2026-10-05/fem_prototype.py").read()
ns = {}; exec(compile(src[: src.index("# ── Matrix-free solve")], "fem_head", "exec"), ns)
EFS, make = ns["EllipticFEscheme"], ns["make_assembler"]
for tag, kw in [("matrix-free", dict(matrix_free=True, max_iter=1, tol=1e-10)), ("assembled", dict(max_iter=1))]:
    a = make()
    zeros = scimba.xp.zeros_like(a.variables.dofsl)
    t0 = time.perf_counter(); a = EFS.solve(a, **kw); scimba.block_until_ready(a.variables.dofsl); first = time.perf_counter() - t0
    ts = []
    for _ in range(5):
        a.variables.dofsl = zeros  # the same scheme, solved again from zero
        t0 = time.perf_counter(); a = EFS.solve(a, **kw); scimba.block_until_ready(a.variables.dofsl); ts.append(time.perf_counter() - t0)
    print(f"{scimba.get_backend():5s} {tag:12s} first call {first:6.2f} s   steady {1e3*statistics.median(ts):8.1f} ms")
