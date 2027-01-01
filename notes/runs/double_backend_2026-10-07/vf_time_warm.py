"""Rotating-Gaussian FV transport: first and second solve on the same objects.

Usage: vf_time_warm.py LEVEL   (backend from SCIMBA_BACKEND; examples/examples_jax/
vf/hyperbolic/transport_rotating_gaussian_2d.py, a __scimba copy when measured)
"""

import importlib.util
import pathlib
import sys
import time

import scimba

path = pathlib.Path(__file__).parents[3] / (
    "examples/examples_jax/vf/hyperbolic/transport_rotating_gaussian_2d.py"
)
spec = importlib.util.spec_from_file_location("vf_example", path)
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

level = int(sys.argv[1])
for name in ("unstructured", "blocks"):
    if name == "blocks":
        block_mesh = ex.BlockStructuredMesh(
            ex.macro_mesh_ogrid_disk(n=1, order=ex.GEOMETRY_ORDER),
            n_cells=(level, level),
            ref_quad=ex.UnitSquareTensorized(dim=2, order=ex.QUADRATURE_ORDER),
        )
        flux = ex.UpwindFlux(ex.normal_speed)
        patches = [ex.patch_scheme(mesh, flux) for mesh in block_mesh.meshes]
        spatial, meshes = ex.BlockFiniteVolumeScheme(block_mesh, patches), block_mesh.meshes
    else:
        macro = ex.macro_mesh_from_curve(
            ex.disk_boundary, order=ex.GEOMETRY_ORDER, mesh_size=1.0 / level
        )
        mesh = ex.UnstructuredMesh.from_macro_mesh(
            macro, ex.UnitSquareTensorized(dim=2, order=ex.QUADRATURE_ORDER)
        )
        spatial, meshes = ex.patch_scheme(mesh, ex.UpwindFlux(ex.normal_speed)), [mesh]
    nt, _, _ = ex.time_step_count(meshes)
    scheme = ex.TimeDiscreteFVscheme(
        spatial, ex.build_explicit_euler_tableau(), dt=ex.T_FINAL / nt
    )
    initial = scimba.block_until_ready(scheme.initialize(ex.gaussian))
    times = []
    for _ in range(2):
        t = time.perf_counter()
        final = scimba.block_until_ready(scheme.solve_final(initial, t0=0.0, nt=nt))
        times.append(time.perf_counter() - t)
    out = final if isinstance(final, tuple) else (final,)
    total = sum(float(scimba.xp.sum(scimba.xp.abs(f))) for f in out)
    print(
        f"{name:12s} {level:3d} steps {nt:4d}  first {times[0]:6.2f} s  "
        f"second {times[1]:6.2f} s ({1e3 * times[1] / nt:6.2f} ms/step)  "
        f"sum|u| {total:.10e}",
        flush=True,
    )
