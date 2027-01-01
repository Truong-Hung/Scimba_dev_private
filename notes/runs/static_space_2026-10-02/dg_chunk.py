"""DG block assembly: batch size (512, the column rule, all at once), time and memory.

Usage: python dg_chunk.py ORDER N   (from the repository root)
"""
import sys, time
sys.argv = ["x", sys.argv[1], sys.argv[2]]
src = open("notes/runs/static_space_2026-10-02/dg_profile.py").read()
exec(src[: src.index("for taylor in")])
sp = T._scheme(2, ORDER, N, T._laplacian(2))
d = 0.1 + 0.0 * sp.variables.dofsl
n_faces = sp.variables.mesh.internal_faces_idx.shape[0]
out = []
for chunk in (512, None, 0):
    f = jax.jit(lambda s, dd, c=chunk: cls.element_matrices_and_residual(s, dd, c))
    lowered = f.lower(sp, d).compile()
    mem = lowered.memory_analysis()
    temp = getattr(mem, "temp_size_in_bytes", 0) / 2**20
    out.append(f"chunk {'rule' if chunk is None else (chunk or 'all')}: {bench(f, sp, d)[1]:.1f} ms, temp {temp:.0f} MB")
print(f"Q{ORDER} {N}^2 ({n_faces} int. faces, block width {2*sp.variables.dofsl.shape[1]}) | " + " | ".join(out))
