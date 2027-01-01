import sys, json
sys.path.insert(0, ".")
import jax
jax.config.update("jax_enable_x64", True)
from benchmark_utils import geometries
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import EllipticFEscheme_fast
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
cases = {"square": geometries.case_square, "mapped_disk": geometries.case_mapped_disk, "unstructured_disk": geometries.case_unstructured_disk}
precs = ["none", "jacobi", "mg-jacobi", "mg-cheb", "mg-schwarz"]
geometries.FAMILY = "lagrange"
for cname, build in cases.items():
    for prec in precs:
        row = {}
        for lab, cls in [("general", EllipticFEscheme), ("fast", EllipticFEscheme_fast)]:
            geometries.EllipticFEscheme = cls
            geometries.size_for.cache_clear()
            n_levels = geometries.levels_for(TARGET)
            gran = 2 ** (n_levels - 1) if prec in geometries.SMOOTHERS else 1
            n = geometries.size_for(build, "fem", 2, TARGET, gran)
            try:
                r = geometries.measure(build, n, "fem", 2, prec, n_levels)
                row[lab] = r
            except Exception as e:
                row[lab] = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
        g, f = row["general"], row["fast"]
        if "error" in g or "error" in f:
            print(f"{cname:18s} {prec:11s} ERROR general={g.get('error')} fast={f.get('error')}", flush=True)
            continue
        print(f"{cname:18s} {prec:11s} dofs {g['n_dofs']:6d} it {g['n_iter']:4d}/{f['n_iter']:4d} | setup {g['setup']:6.2f} -> {f['setup']:6.2f} s | "
              f"compile {g['first']-g['second']:5.2f} -> {f['first']-f['second']:5.2f} s | solve {g['second']:6.3f} -> {f['second']:6.3f} s | "
              f"total {g['setup']+g['first']:6.2f} -> {f['setup']+f['first']:6.2f} s", flush=True)
