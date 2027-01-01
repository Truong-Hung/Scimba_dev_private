"""A stationary Navier-Stokes PINN with a residual on one boundary group only.

The setting of the aneurysm WS-PINN (``examples/examples_jax/pinns/
stationary_pdes/elliptic_systems/navier_stokes_3d_aneurysm.py``): no-slip on
the wall, nothing on the inlet and outlet, velocity measurements through
``CollocComponentsDataResidual``. Tiny sizes: the test checks the wiring
(labels, weights, point counts per group, the optimizer's ``n_theta``), not
an accuracy.
"""

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_3d import (
    TUBE_BOUNDARIES,
    FusiformAneurysm3D,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.data_residuals import CollocComponentsDataResidual
from scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary import (
    NavierStokesND,
)
from scimba_jax.physical_models.temporal_pde.navier_stokes import (
    VelocityDirichletResidual,
)


def test_wall_only_navier_stokes_with_velocity_data_trains():
    """Three residual labels (interior, wall, data) and no inlet or outlet
    term; ``n_theta`` is the network's parameter count and the loss decreases
    over ten ENG steps on fixed points. Measured 6.0 to 3.7 with these sizes
    (a wiring check: the threshold 0.85 leaves room, the rate is not tested)."""
    domain = FusiformAneurysm3D(length=4.0, z_center=2.0, is_main_domain=True)
    domain.set_boundaries_dict(TUBE_BOUNDARIES)
    wall = VelocityDirichletResidual(
        domain=domain.get_all_boundaries()["wall"], dim=3, model_type="x"
    )
    model = NavierStokesND(domain, dim=3, nu=0.1, bc_residuals={"wall": wall})
    rng = np.random.default_rng(0)
    z = rng.uniform(0.5, 3.5, 64)
    points = np.stack(
        [0.3 * rng.uniform(-1, 1, 64), 0.3 * rng.uniform(-1, 1, 64), z], 1
    )
    axial = 2.0 * (1.0 - (points[:, 0] ** 2 + points[:, 1] ** 2))
    velocities = np.stack([0.0 * axial, 0.0 * axial, axial], 1)
    model.add_data_residual(
        "data",
        CollocComponentsDataResidual(
            (0, 1, 2), model_type="x", data=(points, velocities)
        ),
    )
    assert set(model.physical_residuals) == {domain.get_label(), "wall"}

    bounds = tuple((float(lo), float(hi)) for lo, hi in np.asarray(domain.bounds))
    network = MLP(
        in_size=3,
        out_size=4,
        hidden_sizes=[8],
        key=scimba.random.key(0),
        embedding="box",
        domain_bounds=bounds,
    )
    space = ApproximationSpace({"x": 3}, [(network, "vec", 4)], model_type="x")
    sampler = TensorizedSampler(
        [DomainSampler(domain)], model_type="x", data_samplers=model.data_residuals
    )
    weights = {domain.get_label(): [1.0] * 4, "wall": [10.0] * 3, "data": [1.0] * 3}
    projector = Projector(model, space, sampler, weights=weights)
    assert projector.optimizer.n_theta == n_trainable(space) == 3 * 8 + 8 + 8 * 4 + 4
    n_bc = {"wall": 32, "inlet": 1, "outlet": 1}
    _, trained = projector.project(
        scimba.random.key(1), space, 10, 64, n_bc, 0, 32, resample=False
    )
    history = np.asarray(trained.losses.losses_history["total"])
    assert np.all(np.isfinite(history)) and history[-1] < 0.85 * history[0], history
