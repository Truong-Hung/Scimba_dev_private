import sys, time
sys.path.insert(0, ".")
import jax
jax.config.update("jax_enable_x64", True)
from benchmark_utils import geometries
from scimba_jax.linear_approximation.galerkin.fem import elliptic_fe_scheme_fast as M
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.transfer import hierarchy as H
geometries.FAMILY = "lagrange"
T = {}
def wrap(obj, name, label):
    orig = getattr(obj, name)
    def w(*a, **k):
        t = time.perf_counter(); out = orig(*a, **k)
        try: jax.block_until_ready(out)
        except Exception: pass
        T[label] = T.get(label, 0) + time.perf_counter() - t
        return out
    setattr(obj, name, w)
wrap(M.EllipticFEscheme, "__init__", "scheme constructions (all levels)")
wrap(H, "galerkin_coarse_blocks", "galerkin coarse blocks")
wrap(H.Level, "__init__", "Level init (fine blocks or none)")
wrap(H.BlockMatvec, "inverse_diagonal", "smoother: inverse diagonal")
wrap(H, "assemble_level_operator", "coarse: dense assembly")
for label, cls in [("general", M.EllipticFEscheme), ("fast", M.EllipticFEscheme_fast)]:
    geometries.EllipticFEscheme = cls
    for case in ["case_square", "case_unstructured_disk"]:
        build = getattr(geometries, case)
        geometries.size_for.cache_clear()
        nl = geometries.levels_for(16000)
        n = geometries.size_for(build, "fem", 2, 16000, 2 ** (nl - 1))
        jax.clear_caches(); T.clear()
        t = time.perf_counter(); h = geometries.hierarchy_for(build, n, "fem", 2, nl); th = time.perf_counter() - t
        t = time.perf_counter(); mg = MG(h, geometries.SMOOTHERS["mg-jacobi"][1](), nu_pre=geometries.NU, nu_post=geometries.NU); tm = time.perf_counter() - t
        print(f"{label:8s} {case:24s} levels {nl}: hierarchy {th:.2f} s, MG(...) {tm:.2f} s |", {k: round(v, 2) for k, v in T.items()})
