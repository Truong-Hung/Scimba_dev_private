"""X4 cross-mesh transfer (P1): PointNet + decoder trained on 33 x 33 nodes, used
on a 49 x 49 Cartesian mesh and on an unstructured quad mesh of the square.

No retraining: the encoder reads the new mesh's nodes and FOM values as a point
cloud; the decoder is evaluated at the new nodes. The POD encoder cannot be
used across meshes (its modes live on the training mesh), so it has no entry.
"""

from __future__ import annotations

import numpy as np

import scimba
from experiments.continuous_decoder import common as C
from experiments.continuous_decoder.run import _run_dir, train_run
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.rom.manifold.continuous import dof_coordinates
from scimba_jax.rom.manifold.continuous_io import load_model
from scimba_jax.rom.problem import ParametricProblem
from tests.test_jax.helpers import rom_continuous_cases as cc


def unstructured_square(mesh_size: float):
    """P1 Lagrange on an unstructured recombined-quad mesh of ``(-pi/2, pi/2)^2``."""
    from scimba_jax.linear_approximation.meshes.gmsh_shapes import _finish, _name
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.mapping.macro_mesh import _apply_quad_mesh_options, _gmsh_session

    h = np.pi / 2
    with _gmsh_session("square", "unstructured_square") as gmsh:
        s = gmsh.model.occ.addRectangle(-h, -h, 0.0, 2 * h, 2 * h)
        gmsh.model.occ.synchronize()
        _name(gmsh, 2, [s], "domain")
        _apply_quad_mesh_options(mesh_size)
        gm = _finish(gmsh, 2, 1, None, "unstructured square", True)
    mesh = gm.unstructured_mesh(UnitSquareTensorized(dim=2, order=3))
    return lagrange_space(mesh, 1, dof_map=UnstructuredLagrangeDofMap)


def _targets():
    yield "cartesian49", cc.p1(49)
    yield (
        "unstructured",
        ParametricProblem(
            cc.build_p1,
            shared=unstructured_square(np.pi / 40),
            solver=NewtonSolver(max_iter=3, tol=1e-12),
            matrix_free=False,
        ),
    )


def transfer(seed: int = 0) -> None:
    out = _run_dir(f"P1_transfer_s{seed}")
    if (out / "metrics.json").exists():
        print("skip", out.name)
        return
    src = train_run("P1", "pointnet", 0.0, seed, mesh={"n_nodes": 33}, tag="_n33")
    base = cc.p1(33)
    free = base.free(scimba.xp.zeros(2))
    manifold, encoder, spec = load_model(src, base.shared, free)
    sets = C.splits(
        "P1", **{k: C.PROBLEMS["P1"][k] for k in ("n_train", "n_val", "n_test")}
    )
    test = sets["test"]
    src_data = C.fom_data("P1", base, {"n_nodes": 33}, sets)
    z_src = np.asarray(
        scimba.vmap(encoder)(scimba.xp.asarray(src_data["test"]["homogeneous"]))
    )
    rows, metrics = [], {"source_run": src.name, "n_source_dofs": int(free.shape[0])}
    phi = manifold.phi
    for label, problem in _targets():
        coords = dof_coordinates(problem.shared)
        snaps = problem.snapshots(scimba.xp.asarray(test))
        hom = np.asarray(snaps.values).T
        free_t = np.asarray(problem.free(scimba.xp.asarray(test[0])))
        mass = C.mass_matrix(problem)
        enc_t = scimba.jit(scimba.vmap(lambda u: encoder.encode_points(coords, u)))
        z_t = np.asarray(enc_t(scimba.xp.asarray(hom)))
        dec = scimba.jit(scimba.vmap(lambda z: phi.evaluate(z, coords)))
        u_t = free_t * np.asarray(dec(scimba.xp.asarray(z_t)))
        u_src = free_t * np.asarray(dec(scimba.xp.asarray(z_src)))
        err_t = C.rel_errors(u_t, hom, mass)
        err_src = C.rel_errors(u_src, hom, mass)
        z_err = np.linalg.norm(z_t - z_src, axis=1) / np.linalg.norm(z_src, axis=1)
        metrics[label] = {
            "n_dofs": int(coords.shape[0]),
            "field_error_encoded_on_target_mean": float(err_t.mean()),
            "field_error_source_latent_mean": float(err_src.mean()),
            "latent_relative_gap_mean": float(z_err.mean()),
        }
        rows += [
            {
                "mesh": label,
                "mu_index": i,
                "field_error": err_t[i],
                "field_error_source_latent": err_src[i],
                "latent_gap": z_err[i],
            }
            for i in range(len(test))
        ]
        print(label, metrics[label], flush=True)
    C.write_csv(out / "figures" / "transfer.csv", rows)
    C.write_json(
        out / "config.json",
        {
            "source_run": src.name,
            "targets": ["cartesian49", "unstructured h=pi/40"],
            "seed": seed,
        },
    )
    C.write_json(out / "env.json", C.environment())
    C.write_json(out / "metrics.json", metrics)
    (out / "report.md").write_text(
        "# P1 cross-mesh transfer\n\nPointNet + decoder trained on 33x33 nodes; "
        "encoded and decoded on other meshes with no retraining.\n"
    )
