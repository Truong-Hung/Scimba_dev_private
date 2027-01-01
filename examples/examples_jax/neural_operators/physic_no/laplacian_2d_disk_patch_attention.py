r"""A physics-informed patched-attention operator on a disk: data, then a strong residual.

    -Delta u = f    in the unit disk,    u = 0 on the circle

The family, the FEM reference and the physical models are those of
``laplacian_2d_disk_geofno.py`` (a Gaussian source whose centre and width
move). The operator is :class:`PatchAttentionPhysicNO`:

* the disk is split into the 45 macro-cells of an O-grid macro-mesh, each the
  image of the reference square, sampled at the same 4x4 Gauss nodes;
* the encoder reads the source at those nodes, the propagator is the patched
  attention of arXiv 2406.06486 (sec. 4.3) in ``mode="no"`` (the inner
  products between patches are integrals on the reference square);
* the decoder is :class:`ContinuousPatchAttention`: a point ``x`` asks the
  patches through two functions of ``(x, xi)`` on the reference square, so the
  output is smooth in ``x`` and ``-Delta u`` is taken by autodiff.

The boundary condition is imposed: ``u(x) = (1 - |x|^2) N(x)``, zero on the
circle by construction. Two stages, as ``laplacian_2d_strong_residual_fno.py``:
data alone, then data and the strong residual at random collocation points.

Run:  python laplacian_2d_disk_patch_attention.py
"""

import time

import numpy as np
from laplacian_2d_disk_geofno import (
    MU_HIGH,
    MU_LOW,
    N_MU,
    RADIUS,
    GaussianSource,
    LaplacianOnDisk,
    boundary_value,
    reference_values,
    relative_errors,
)

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.neural_operator.data_for_no.macro_patch_data import MacroPatchData
from scimba_jax.neural_operator.physic_no.pointcloud_based.attention_physic_no import (
    PatchAttentionPhysicNO,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import ScimbaMSE

N_TRAIN, N_TEST = 128, 32
N_PER_DIM = 4  # Gauss nodes per direction in each macro-cell
STEPS_DATA, STEPS_PHYSICS, BATCH_SIZE = 1500, 300, 8
LEARNING_RATE = 3e-3
N_COLLOC = 256
# Measured (2026-10-13, CPU): data alone 4.7 % test error in 94 s; with the
# residual at weight 1e-2 the residual term outweighed the data tenfold and the
# error rose to 6.0 %; at 1e-3 it stays at 4.8 %. With 720 sensors per PDE
# the residual adds little information; |u| on the circle is 1e-17 throughout.
WEIGHT_DATA, WEIGHT_RESIDUAL = 1.0, 1e-3
SEED = 0


def dirichlet(x, value):
    """``(1 - |x|^2 / R^2) value``: zero on the circle by construction.

    Args:
        x: one point.
        value: the network's value there.

    Returns:
        The solution's value.
    """
    return (1.0 - scimba.xp.sum(x**2) / RADIUS**2) * value


def report(projector, label, train_models, test_models, train_exact, test_exact, at):
    """Print the train and test errors and the largest ``|u|`` on the circle.

    Args:
        projector: the trained projector.
        label: what to call the stage.
        train_models: the training models.
        test_models: the test models.
        train_exact: their FEM values.
        test_exact: their FEM values.
        at: where the values are read.

    Returns:
        The mean test error.
    """
    train = relative_errors(projector, train_models, train_exact, at).mean()
    test = relative_errors(projector, test_models, test_exact, at).mean()
    print(f"\n### {label}")
    print(f"  train relative L2 : {train:.3e}")
    print(f"  test  relative L2 : {test:.3e}")
    print(f"  |u| on the circle : {boundary_value(projector, test_models[0]):.1e}")
    history = projector.losses.losses_history
    for name, values in history.items():
        print(f"  loss {name:12s}: {float(scimba.xp.asarray(values)[-1].sum()):.3e}")
    return test


def main():
    """FEM data, the operator, two stages of training."""
    key = scimba.random.key(SEED)
    disk = Disk2D((0.0, 0.0), RADIUS, is_main_domain=True)
    patches = MacroPatchData.from_macro_mesh(
        macro_mesh_ogrid_disk(radius=RADIUS, n=3, order=2), N_PER_DIM
    )
    sensors = patches.flat_points()
    print(
        f"{patches.n_patches} macro-cells x {patches.n_nodes} nodes = "
        f"{sensors.shape[0]} points, area {float(scimba.xp.sum(patches.weights)):.5f} "
        f"(pi = {np.pi:.5f})"
    )

    key, sub = scimba.random.split(key)
    mus = MU_LOW + scimba.random.uniform(sub, (N_TRAIN + N_TEST, N_MU)) * (
        MU_HIGH - MU_LOW
    )
    start = time.perf_counter()
    exact = scimba.block_until_ready(reference_values(mus, sensors))
    print(f"FEM reference: {time.perf_counter() - start:.1f} s for {len(mus)} PDEs")
    models = [
        LaplacianOnDisk(disk, mu, (sensors, exact[i])) for i, mu in enumerate(mus)
    ]
    train_models, test_models = models[:N_TRAIN], models[N_TRAIN:]
    train_exact, test_exact = exact[:N_TRAIN], exact[N_TRAIN:]
    input_scale = float(
        scimba.xp.std(
            scimba.xp.stack(
                [scimba.vmap(GaussianSource(mu))(sensors) for mu in mus[:32]]
            )
        )
    )

    key, key_net = scimba.random.split(key)
    operator = PatchAttentionPhysicNO(
        patches,
        1,
        1,
        key_net,
        d_model=32,
        n_layers=3,
        n_heads=4,
        mode="no",
        input_scale=input_scale,
        boundary=dirichlet,
    )
    space = PhysicNOApproximationSpace(
        dims={"x": 2}, list_models=[operator], model_type="x"
    )
    print(f"PatchAttentionPhysicNO: {operator.ndof()} parameters")
    sampler = TensorizedSampler([DomainSampler(disk)], model_type="x", bc=False)
    errors = (train_models, test_models, train_exact, test_exact, sensors)

    # Stage one: data only (no Hessian is computed).
    projector = ContinuousBatchedProjector(
        train_models,
        space,
        sampler,
        optimizer="Adam",
        learning_rate=LEARNING_RATE,
        only_data=True,
        weights={"data": [WEIGHT_DATA]},
    )
    start = time.perf_counter()
    key, projector = projector.project(
        key,
        space,
        STEPS_DATA,
        BATCH_SIZE,
        n_colloc=0,
        n_bc_colloc=0,
        n_dl_colloc=sensors.shape[0],
    )
    print(f"  stage 1: {time.perf_counter() - start:.0f} s")
    data_error = report(projector, "stage 1 -- data only", *errors)

    # Stage two: data and the strong residual -Delta u = f.
    physics = ContinuousBatchedProjector(
        train_models,
        projector.space,
        sampler,
        optimizer="Adam",
        learning_rate=LEARNING_RATE / 3,
        losses={
            disk.get_label(): (ScimbaMSE(WEIGHT_RESIDUAL),),
            "data": (ScimbaMSE(WEIGHT_DATA),),
        },
    )
    start = time.perf_counter()
    key, physics = physics.project(
        key,
        projector.space,
        STEPS_PHYSICS,
        BATCH_SIZE,
        n_colloc=N_COLLOC,
        n_bc_colloc=0,
        n_dl_colloc=sensors.shape[0],
    )
    print(f"  stage 2: {time.perf_counter() - start:.0f} s")
    physics_error = report(physics, "stage 2 -- data + strong residual", *errors)
    print(f"\ntest error: data only {data_error:.3e}, with physics {physics_error:.3e}")


if __name__ == "__main__":
    main()
