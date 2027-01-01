r"""PINN of ``advection_3D_fem_patchwise.py``: strong against weak Dirichlet condition.

The PDE, the manufactured solution, the domain and the error measure are the
ones of ``advection_3D_fem_patchwise.py`` (imported, not copied):

    -eps Laplace(u) + b(x) . grad(u) = f   in (0, 1)^3,    u = 0 on the boundary,

at ``mu = "left"``. The PINN is an MLP trained by dense ENG on the strong
residual of :class:`GeneralElliptic`. Two ways of imposing ``u = 0``:

* ``strong``: ``GeneralElliptic(bc="strong")`` and the network output
  multiplied by ``prod_i x_i (1 - x_i)`` (``dirichlet_multiplier``), interior
  points only;
* ``weak``: ``GeneralElliptic(bc="weak")`` (a Robin residual with ``alpha = 0``,
  ``beta = 1``, i.e. ``u = 0``, on each of the 6 faces), no multiplier, boundary
  points sampled by ``TensorizedSampler(..., bc=True)`` and a boundary weight
  ``w`` in the ``Projector`` loss.

The relative L2 error is computed on the Gauss quadrature of an 8^3 mesh, as
in ``solve_pinn``. Every run is cold, in its own process. The script runs one
case (``CASE``: weak, MLP [12, 12, 12, 12], 1200 epochs); edit it to try
another (``bc="strong"`` for the multiplier).

Measured (2026-10-30, laptop CPU, 2 threads, 1000 boundary points per epoch;
time = set-up, compilation and training):

* [8, 10, 8], 6000 epochs, 5000 points: strong 1.4e-3 (62 s); weak 8.8e-3,
  3.0e-3, 3.2e-3 for w = 1, 10, 100 (65 s);
* [20, 20, 20], 600 epochs, 6000 points: strong 3.3e-2 (39 s); weak 4.4e-4,
  2.1e-4, 7.8e-5 for w = 1, 10, 100 (47 to 50 s);
* [16, 16, 16], 2000 epochs, 5000 points: strong 2.6e-2 (75 s), weak w = 10
  1.7e-4 (80 s).

The multiplier helps the small network and hampers the wider ones: with the
weak condition the wide MLP reaches 7.8e-5 in 600 epochs, 18 times below the
best strong run, in less time.

Run from this directory: ``python advection_3D_pinn_bc_study.py``.
"""

from __future__ import annotations

import os
import sys
import time

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.physical_models.boundary_residuals import BoundaryResidual
from scimba_jax.physical_models.elliptic_pde.general_elliptic import GeneralElliptic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import advection_3D_fem_patchwise as adv  # noqa: E402

DIM = adv.DIM
MU = dict(adv.MUS)["left"]


def solve_pinn_bc(
    bc: str,
    hidden: list[int],
    n_epochs: int,
    n_colloc: int,
    n_bc_colloc: int = 0,
    bc_weight: float = 1.0,
    optimizer_kwargs: dict | None = None,
) -> dict:
    """``adv.solve_pinn`` with the Dirichlet condition imposed ``bc``-ly.

    Args:
        bc: ``"strong"`` (multiplier) or ``"weak"`` (boundary loss).
        hidden: Hidden sizes of the MLP.
        n_epochs: ENG epochs.
        n_colloc: Interior points per epoch (resampled every epoch).
        n_bc_colloc: Boundary points per epoch, split over the 6 faces (weak).
        bc_weight: Weight of every boundary residual in the loss (weak).
        optimizer_kwargs: Extra ENG keyword arguments.

    Returns:
        ``errL2``, ``t_train``, ``n_params``, ``loss``.
    """
    scimba.clear_caches()
    t0 = time.perf_counter()
    source = adv.f_manufactured_of(MU)
    domain = adv.build_domain()
    net = MLP(in_size=DIM, out_size=1, hidden_sizes=hidden, key=scimba.random.key(0))
    strong = bc == "strong"
    space = ApproximationSpace(
        {"x": DIM},
        [(net, "scalar", None)],
        model_type="x",
        **({"post_processing": adv.dirichlet_multiplier} if strong else {}),
    )
    model = GeneralElliptic(
        main_domain=domain,
        model_type="x",
        f_rhs=lambda x: source(x)[None],
        bc=bc,
        # A jnp array: the weak variant's Robin residual takes it as a value
        # (a numpy array would be wrapped as a function and fail).
        A=adv.EPS * scimba.xp.eye(DIM),
        b=adv.b_of(MU),
    )
    weights = {
        label: [bc_weight if isinstance(res, BoundaryResidual) else 1.0] * res.size
        for label, res in model.physical_residuals.items()
    }
    sampler = TensorizedSampler([DomainSampler(domain)], bc=not strong)
    projector = Projector(
        model,
        space,
        sampler,
        optimizer="ENG",
        weights=weights,
        **(optimizer_kwargs or {}),
    )
    _, projector = projector.project(
        scimba.random.key(1),
        space,
        n_epochs,
        n_colloc,
        n_bc_colloc if not strong else 0,
        verbose=True,
        scan_chunk=1000,
    )
    weights_q, points = adv.build_mesh(
        adv.PINN_ERROR_CELLS, 2
    ).evaluate_mesh_weights_points()
    points = points.reshape(-1, DIM)
    u_pinn = projector.evaluate(points).reshape(weights_q.shape)
    t_train = time.perf_counter() - t0
    u_ref = scimba.vmap(adv.u_exact_manufactured_of(MU))(points).reshape(
        weights_q.shape
    )
    err = scimba.xp.sqrt(
        scimba.xp.sum(weights_q * (u_pinn - u_ref) ** 2)
        / scimba.xp.sum(weights_q * u_ref**2)
    )
    return {
        "errL2": float(err),
        "t_train": t_train,
        "n_params": sum(
            int(scimba.xp.size(p)) for p in scimba.tree_util.tree_leaves(net)
        ),
        "loss": float(projector.best_loss["total"]),
    }


def _cold(kwargs: dict) -> dict:
    """:func:`solve_pinn_bc` in the measuring process (OOM returned, not raised)."""
    return adv._oom_guard(lambda: solve_pinn_bc(**kwargs))


#: The one case run: weak Dirichlet, MLP [12, 12, 12, 12], 1200 ENG epochs,
#: 6000 interior and N_BC boundary points per epoch, boundary weight BC_WEIGHT.
CASE = {
    "bc": "weak",
    "hidden": [12, 12, 12, 12],
    "n_epochs": 1200,
    "n_colloc": 6000,
}
#: Boundary points per epoch (about 170 per face).
N_BC = int(os.environ.get("N_BC", 1000))
#: Weight of the boundary residuals (100 was the best of 1, 10, 100).
BC_WEIGHT = float(os.environ.get("BC_WEIGHT", 100.0))


def runs() -> list[tuple[str, dict]]:
    """The (label, kwargs) list of the study: the one case."""
    weak = dict(CASE, n_bc_colloc=N_BC, bc_weight=BC_WEIGHT)
    return [(CASE["bc"], weak)]


def main() -> None:
    """Run every configuration cold, then print the table."""
    rows = []
    for label, kwargs in runs():
        print(f"[{label}] {kwargs}", flush=True)
        try:
            row = adv._in_fresh_process(_cold, kwargs)
        except MemoryError as err:
            print(f"  OOM: {err}", flush=True)
            continue
        print(f"  L2 {row['errL2']:.2e}  {row['t_train']:.0f} s", flush=True)
        rows.append((label, kwargs, row))
    header = (
        f"{'variant':<8} {'MLP':<14} {'params':>6} {'epochs':>6} {'points':>6} "
        f"{'bc pts, w':>11} {'L2 error':>9} {'time (s)':>8} {'loss':>9}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for label, kw, row in rows:
        bc_info = (
            f"{kw['n_bc_colloc']}, {kw['bc_weight']:g}" if label == "weak" else "-"
        )
        print(
            f"{label:<8} {str(kw['hidden']):<14} {row['n_params']:>6} "
            f"{kw['n_epochs']:>6} {kw['n_colloc']:>6} {bc_info:>11} "
            f"{row['errL2']:>9.2e} {row['t_train']:>8.1f} {row['loss']:>9.2e}"
        )


if __name__ == "__main__":
    main()
