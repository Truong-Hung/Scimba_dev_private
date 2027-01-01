"""The fusiform aneurysm PINNs: reference reading, network, models, stages, errors.

Shared by ``navier_stokes_3d_aneurysm.py`` (step 2, WS-PINN: wall no-slip and
slice measurements, no inlet or outlet condition) and
``navier_stokes_3d_aneurysm_transfer.py`` (step 3, transfer to a stretched
bulge). Not a script.

The reference is the ``.npz`` written by
``examples/examples_jax/fem/solve/classical_approach/navier_stokes/solve_aneurysm_3d.py``
(Taylor-Hood ``Q2 / Q1``): the geometry options, ``nu``, a validation cloud
with ``(u, v, w, p)`` and the full-density slices ``z = const`` from which the
measurements are drawn (:func:`~scimba_jax.physical_models.synthetic_data.noisy_subset`).

Every training stage is a :class:`Projector` (ENG by default) on a physical
model:

* data only: :class:`CollocComponentsDataResidual` on the velocity
  ``(u, v, w)`` of the network ``x -> (u, v, w, p)``;
* boundary warm-up: the same data plus the no-slip residual on the wall;
* physics: :class:`NavierStokesND` (momentum and continuity) with the wall
  no-slip residual only (``bc_residuals``) plus the data.
"""

from __future__ import annotations

import time

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_3d import (
    TUBE_BOUNDARIES,
    FusiformAneurysm3D,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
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
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocComponentsDataResidual
from scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary import (
    NavierStokesND,
)
from scimba_jax.physical_models.synthetic_data import noisy_subset
from scimba_jax.physical_models.temporal_pde.navier_stokes import (
    VelocityDirichletResidual,
)

VELOCITY = (0, 1, 2)
HIDDEN = [16] * 5  # the 5 x 16 budget of the aneurysm PINNs (1236 parameters)


class Reference:
    """A saved FEM reference: geometry, viscosity, validation cloud, slices.

    Args:
        path: The ``.npz`` of ``solve_aneurysm_3d.py``.
    """

    def __init__(self, path: str):
        data = np.load(path)
        self.path = path
        self.stretch = float(data["stretch"])
        self.offset = float(data["offset"])
        self.viscosity = float(data["viscosity"])
        self.reynolds = float(data["reynolds"])
        self.validation_points = data["validation_points"]
        self.validation_values = data["validation_values"]
        self.slice_points = data["slice_points"]
        self.slice_values = data["slice_values"]
        self.slice_plane = data["slice_plane"]
        self.slice_positions = data["slice_positions"]
        # The plane y = 0, saved by the references written after 2026-11-29.
        self.midplane_points = data.get("midplane_points")
        self.midplane_values = data.get("midplane_values")

    def domain(self) -> FusiformAneurysm3D:
        """The meshless aneurysm, its boundary split into wall, inlet, outlet.

        Returns:
            The main domain of the PINNs.
        """
        domain = FusiformAneurysm3D(
            stretch=self.stretch, offset=self.offset, is_main_domain=True
        )
        domain.set_boundaries_dict(TUBE_BOUNDARIES)
        return domain

    def measurements(
        self, fraction: float = 1.0, noise: float = 0.0, seed: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Velocity measurements on the slices: a share of each plane, noisy.

        Args:
            fraction: Share of the points of each slice that is kept.
            noise: Gaussian noise, relative to the peak speed.
            seed: Seed of the draw.

        Returns:
            ``(points, velocities)``, numpy ``(n, 3)`` each.
        """
        return noisy_subset(
            self.slice_points,
            self.slice_values[:, :3],
            noise=noise,
            fraction=fraction,
            seed=seed,
            groups=self.slice_plane,
        )

    def describe(self) -> str:
        """One line: geometry, Reynolds number, validation and slice sizes.

        Returns:
            The description.
        """
        return (
            f"stretch {self.stretch:g}, offset {self.offset:g}, Re {self.reynolds:g} "
            f"(nu {self.viscosity:g}); {self.validation_points.shape[0]} validation "
            f"points, {self.slice_points.shape[0]} slice points on "
            f"{self.slice_positions.size} planes"
        )


def make_space(domain: FusiformAneurysm3D, hidden=HIDDEN, key=None):
    """One MLP ``x -> (u, v, w, p)``, its input rescaled from the domain's box.

    The ``"box"`` embedding maps the bounding box onto ``[-1, 1]^3`` (the tube
    is 12 long and 3.2 wide): a frozen part of the network, kept by a
    transfer to another geometry.

    Args:
        domain: The aneurysm.
        hidden: Hidden layer sizes.
        key: Random key of the initialisation.

    Returns:
        The approximation space.
    """
    key = scimba.random.key(0) if key is None else key
    bounds = tuple((float(lo), float(hi)) for lo, hi in np.asarray(domain.bounds))
    network = MLP(
        in_size=3,
        out_size=4,
        hidden_sizes=list(hidden),
        key=key,
        embedding="box",
        domain_bounds=bounds,
    )
    return ApproximationSpace({"x": 3}, [(network, "vec", 4)], model_type="x")


def _data_residual(points: np.ndarray, velocities: np.ndarray):
    # numpy observations: shared by a batch, not duplicated (DataResidual).
    return CollocComponentsDataResidual(
        VELOCITY, model_type="x", data=(np.asarray(points), np.asarray(velocities))
    )


def _wall_residual(domain: FusiformAneurysm3D) -> VelocityDirichletResidual:
    return VelocityDirichletResidual(
        domain=domain.get_all_boundaries()["wall"], dim=3, model_type="x"
    )


def data_model(domain, points, velocities, wall: bool = False):
    """The measurements alone, or with the wall no-slip residual (``wall``).

    Args:
        domain: The aneurysm.
        points: Measurement points ``(n, 3)``.
        velocities: Measured velocities ``(n, 3)``.
        wall: Whether to add the no-slip residual on the wall.

    Returns:
        The physical model.
    """
    model = AbstractPhysicalModel(main_domain=domain)
    if wall:
        model.physical_residuals["wall"] = _wall_residual(domain)
    model.add_data_residual("data", _data_residual(points, velocities))
    return model


def physics_model(domain, viscosity, points, velocities):
    """Stationary Navier-Stokes, wall no-slip, measurements; no inlet or outlet.

    Args:
        domain: The aneurysm.
        viscosity: Kinematic viscosity ``nu``.
        points: Measurement points ``(n, 3)``.
        velocities: Measured velocities ``(n, 3)``.

    Returns:
        The physical model.
    """
    model = NavierStokesND(
        domain,
        dim=3,
        nu=viscosity,
        mode="vec",
        bc_residuals={"wall": _wall_residual(domain)},
    )
    model.add_data_residual("data", _data_residual(points, velocities))
    return model


def weights_of(model, data=1.0, wall=10.0, momentum=1.0, continuity=1.0) -> dict:
    """The loss weights of the residuals present in ``model``.

    Args:
        model: A model of this module.
        data: Weight of each velocity component of the measurements.
        wall: Weight of each component of the no-slip residual.
        momentum: Weight of each momentum component.
        continuity: Weight of the continuity residual.

    Returns:
        The ``weights`` of the :class:`Projector`.
    """
    weights = {"data": [data] * 3}
    for label in model.physical_residuals:
        if label == "wall":
            weights[label] = [wall] * 3
        else:
            weights[label] = [momentum] * 3 + [continuity]
    return weights


class Stage:
    """One training stage: a model, its weights and its point counts.

    Args:
        name: Printed name.
        model: The physical model.
        weights: The loss weights (:func:`weights_of`).
        epochs: Optimisation steps.
        n_colloc: Interior points per epoch (physics only).
        n_wall: Wall points per epoch (models with a wall residual).
        n_data: Measurements drawn per epoch.
    """

    def __init__(
        self, name, model, weights, epochs, n_colloc=2000, n_wall=1000, n_data=2000
    ):
        self.name, self.model, self.weights = name, model, weights
        self.epochs, self.n_colloc = int(epochs), int(n_colloc)
        self.n_wall, self.n_data = int(n_wall), int(n_data)

    def run(self, space, key, optimizer="ENG", **options):
        """Train ``space`` on this stage, from where it is.

        Args:
            space: The approximation space (its trainable leaves move).
            key: Random key.
            optimizer: Optimizer name of the :class:`Projector`.
            **options: Optimizer options (``second_order_options`` for an
                adapted space).

        Returns:
            ``(key, trained space, seconds, best loss)``.
        """
        has_wall = "wall" in self.model.physical_residuals
        sampler = TensorizedSampler(
            [DomainSampler(self.model.main_domain)],
            model_type="x",
            bc=has_wall,
            data_samplers=self.model.data_residuals,
        )
        projector = Projector(
            self.model,
            space,
            sampler,
            optimizer=optimizer,
            weights=self.weights,
            **options,
        )
        # Only the wall carries a residual; the inlet and outlet draws are
        # minimal (the sampler draws every boundary group).
        n_bc = {"wall": self.n_wall, "inlet": 1, "outlet": 1}
        start = time.perf_counter()
        key, projector = projector.project(
            key, space, self.epochs, self.n_colloc, n_bc, 0, self.n_data
        )
        scimba.block_until_ready(scimba.tree.leaves(projector.space))
        seconds = time.perf_counter() - start
        return key, projector.space, seconds, float(projector.best_loss["total"])


def errors(space, reference: Reference) -> dict[str, float]:
    """Relative L2 errors on the validation cloud of a reference.

    The pressure has no condition here (no inlet, no outlet): it is compared
    up to its mean on the cloud.

    Args:
        space: The trained space.
        reference: The FEM reference.

    Returns:
        ``velocity`` (``(u, v, w)`` together), ``bulge`` (the velocity on
        ``3 < z < 7``) and ``pressure``.
    """
    points = reference.validation_points
    exact = reference.validation_values
    pred = np.asarray(space.evaluate(scimba.xp.asarray(points)))
    du = np.linalg.norm(pred[:, :3] - exact[:, :3], axis=1)
    nu = np.linalg.norm(exact[:, :3], axis=1)
    bulge = (points[:, 2] > 3.0) & (points[:, 2] < 7.0)
    p, q = pred[:, 3] - pred[:, 3].mean(), exact[:, 3] - exact[:, 3].mean()
    return {
        "velocity": float(np.linalg.norm(du) / np.linalg.norm(nu)),
        "bulge": float(np.linalg.norm(du[bulge]) / np.linalg.norm(nu[bulge])),
        "pressure": float(np.linalg.norm(p - q) / np.linalg.norm(q)),
    }


def format_errors(err: dict[str, float]) -> str:
    """``velocity 1.2e-02 (bulge 2.0e-02), pressure 3.0e-02``.

    Args:
        err: The output of :func:`errors`.

    Returns:
        The line.
    """
    return (
        f"velocity {err['velocity']:.2e} (bulge {err['bulge']:.2e}), "
        f"pressure {err['pressure']:.2e}"
    )


def midplane_figure(space, reference: Reference, title: str, path: str) -> None:
    """``|u|`` of the PINN and of the reference on ``y = 0``, and the gap.

    Needs the midplane fields of the reference (saved since 2026-11-29); only
    the PINN is drawn otherwise.

    Args:
        space: The trained space.
        reference: The FEM reference.
        title: Figure title.
        path: Output file.
    """
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    domain = reference.domain()
    if reference.midplane_points is not None:
        points, exact = reference.midplane_points, reference.midplane_values
    else:
        x, z = np.meshgrid(np.linspace(-1.6, 1.6, 81), np.linspace(0, 12, 241))
        points = np.stack([x.ravel(), 0.0 * x.ravel(), z.ravel()], axis=1)
        inside = np.asarray(domain.sdf(scimba.xp.asarray(points))).reshape(-1) < 0
        points, exact = points[inside], None
    # Triangles of the convex hull whose centroid is outside the vessel are
    # masked (the bulge is not convex in the plane).
    mesh = Triangulation(points[:, 2], points[:, 0])
    centroids = points[mesh.triangles].mean(axis=1)
    outside = np.asarray(domain.sdf(scimba.xp.asarray(centroids))).reshape(-1) > 0
    mesh.set_mask(outside)
    pred = np.asarray(space.evaluate(scimba.xp.asarray(points)))
    panels = [(np.linalg.norm(pred[:, :3], axis=1), "PINN |u|")]
    if exact is not None:
        panels += [
            (np.linalg.norm(exact[:, :3], axis=1), "FEM |u|"),
            (np.linalg.norm(pred[:, :3] - exact[:, :3], axis=1), "|u - u_FEM|"),
        ]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(10, 2.2 * len(panels)), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for ax, (values, label) in zip(axes, panels):
        image = ax.tricontourf(mesh, values, levels=40)
        ax.set_aspect("equal")
        ax.set_ylabel("x")
        ax.set_title(label, fontsize=9)
        fig.colorbar(image, ax=ax, shrink=0.9)
    axes[-1].set_xlabel("z")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parameter_count(space) -> int:
    """Trainable reals of a space (the optimizer's ``n_theta``).

    Args:
        space: An approximation space, adapted or not.

    Returns:
        The count.
    """
    return int(n_trainable(space))
