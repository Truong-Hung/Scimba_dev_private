r"""Stationary 3D flow in an idealised fusiform aneurysm: the FEM reference.

.. math::

    (\mathbf u \cdot \nabla) \mathbf u - \nu \Delta \mathbf u + \nabla p = 0,
    \qquad \nabla \cdot \mathbf u = 0

in the tube ``|(x, y) - c(z)| < R(z)``, ``0 < z < 12``, of radius
``R(z) = 1 + 0.6 exp(-((z - 5) / (1.25 lambda))^2)`` (``lambda`` the stretch
of the bulge, ``c(z)`` its lateral offset, 0 by default; see
:class:`~scimba_jax.domains.meshless_domains.domains_3d.FusiformAneurysm3D`).
Poiseuille inflow ``u = 2 (1 - r^2) e_z`` (mean velocity 1) at ``z = 0``,
no-slip wall, do-nothing outflow at ``z = 12``; ``Re = U_mean D / nu = 2 / nu``
(default 100: the flow separates in the bulge and recirculates along its
wall).

Discretisation: Taylor-Hood ``Q2 / Q1`` on the O-grid hexahedral mesh of the
tube (``macro_mesh_ogrid_tube``: 5 blocks per segment, geometry of degree 4,
``--segments`` segments) and its nested refinements (``--levels``).
Solver: Newton-Krylov, FGMRES, block-triangular preconditioner (one V-cycle
of the vector Laplacian with multiplicative Schwarz on the cell closures,
LSC on the Schur complement), natural continuation in Re (``--continuation``).

Outputs: the ``.npz`` read by the PINN examples (``--output``): the options,
the DOFs (``aneurysm.load_reference`` rebuilds the spaces, then evaluates
anywhere), a validation cloud (uniform points of the volume with
``u, v, w, p``), the values on the plane ``y = 0`` (``midplane_points``,
``midplane_values``: the PINN figures compare with them) and full-density
slices ``z = const`` (``plane_points``; the PINNs subsample them and add
noise with ``noisy_subset``); a figure of ``|u|`` and the streamlines on the
plane ``y = 0``.

Measured 2026-11-29 (CPU, 12 cores, float64), Re 100 (continuation 50,
100): see the table in this folder's README.

Usage::

    python solve_aneurysm_3d.py [--stretch 1.0] [--offset 0.0] [--re 100]
        [--segments 8] [--levels 3] [--output aneurysm_reference.npz]
        [--compare other.npz] [--quick] [--no-plot]
"""

import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aneurysm import U_MEAN, Vessel, load_reference, peak_memory_gb  # noqa: E402

import scimba  # noqa: E402
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (  # noqa: E402
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.solvers import (  # noqa: E402
    NewtonKrylov,
    natural_continuation,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (  # noqa: E402
    DomainSampler,
)
from scimba_jax.physical_models.synthetic_data import plane_points  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--stretch", type=float, default=1.0, help="bulge stretch lambda")
parser.add_argument(
    "--offset", type=float, default=0.0, help="lateral offset in [0, 1]"
)
parser.add_argument("--re", type=float, default=100.0, help="U_mean D / nu")
parser.add_argument("--continuation", default="50", help="Re values before --re")
parser.add_argument("--segments", type=int, default=6, help="coarse segments along z")
parser.add_argument("--levels", type=int, default=3, help="nested mesh levels")
parser.add_argument("--n-validation", type=int, default=20000)
parser.add_argument("--n-slices", type=int, default=23, help="planes z = const")
parser.add_argument("--slice-spacing", type=float, default=0.1)
parser.add_argument("--output", default="aneurysm_reference.npz")
parser.add_argument("--compare", default=None, help="another reference to compare")
parser.add_argument("--quick", action="store_true", help="coarse mesh, Re 50")
parser.add_argument("--no-plot", action="store_true")
args = parser.parse_args()
if args.quick:
    args.segments, args.levels, args.re, args.continuation = 6, 2, 50.0, ""
REYNOLDS = sorted({float(r) for r in args.continuation.split(",") if r} | {args.re})
REYNOLDS = [r for r in REYNOLDS if r <= args.re]

t_start = time.perf_counter()
vessel = Vessel(args.stretch, args.offset, args.segments, args.levels)
geometry = vessel.geometry
print(f"mesh: {vessel.describe()}")
t0 = time.perf_counter()
preconditioner = vessel.block_preconditioner()
print(f"set-up {t0 - t_start:.1f} s, preconditioner {time.perf_counter() - t0:.1f} s")
solver = NewtonKrylov(
    max_iter=20,
    tol=1e-9,
    cg_solver="fgmres:60",
    preconditioner=preconditioner,
    max_iter_linear=600,
    rebuild_preconditioner=True,
    forcing="none",  # LSC needs the linear steps solved
)
schemes = {}


def solve_at(reynolds, dofsl_init):
    t0 = time.perf_counter()
    scheme = vessel.navier_stokes(2.0 * U_MEAN / reynolds)
    dofsl, report = EllipticSaddleScheme.solve_pure(
        scheme, dofsl_init=dofsl_init, solver=solver
    )
    scimba.block_until_ready(dofsl)
    print(
        f"  Re {reynolds:g}: Newton {int(report.n_iter)}, FGMRES "
        f"{int(report.n_linear)}, ||F|| {float(report.residual):.1e}, "
        f"{time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    schemes[reynolds] = scheme
    return dofsl, report


t0 = time.perf_counter()
path = natural_continuation(
    solve_at,
    REYNOLDS[0],
    REYNOLDS[-1],
    step=max(np.diff(REYNOLDS), default=1.0),
    stops=tuple(REYNOLDS[1:-1]),
)
assert path.stopped == "end", f"continuation stopped at Re {path.mu[-1]}"
velocity_dofs, pressure_dofs = schemes[path.mu[-1]]._split_dofs(path.dofsl[-1])
vessel.set_dofs(velocity_dofs, pressure_dofs)
print(
    f"solve {time.perf_counter() - t0:.1f} s (compilation included), total "
    f"{time.perf_counter() - t_start:.1f} s, peak memory {peak_memory_gb():.2f} GB"
)

# -- Checks -------------------------------------------------------------------

# Upstream of the bulge the flow is the inflow's Poiseuille profile.
r = np.linspace(0.0, 0.95, 20)
upstream = np.stack([r, 0.0 * r, np.full_like(r, 1.0)], axis=1)
axial = vessel.evaluate(upstream)[:, 2]
gap = np.abs(axial - 2.0 * U_MEAN * (1.0 - r**2)).max() / (2.0 * U_MEAN)
print(f"z = 1: max |u_z - Poiseuille| / u_max = {gap:.2e}")

# Recirculation: where the axial velocity is negative on the plane y = 0.
x_line = np.linspace(-1.6, 1.6, 161)
z_line = np.linspace(0.0, geometry.length, 241)
X, Z = np.meshgrid(x_line, z_line, indexing="ij")
plane = np.stack([X.ravel(), 0.0 * X.ravel(), Z.ravel()], axis=1)
inside = vessel.inside(plane, margin=2e-3)
fields = np.full((plane.shape[0], 4), np.nan)
fields[inside] = vessel.evaluate(plane[inside])
backward = inside & (fields[:, 2] < 0.0)
if backward.any():
    z_back = plane[backward, 2]
    print(
        f"recirculation on y = 0: min u_z {np.nanmin(fields[:, 2]):.3f}, "
        f"z in [{z_back.min():.2f}, {z_back.max():.2f}]"
    )
else:
    print("no recirculation on y = 0")

# -- The reference for the PINNs ------------------------------------------------

domain = type(geometry)(stretch=args.stretch, offset=args.offset, is_main_domain=True)
_, cloud = DomainSampler(domain).sample(scimba.random.key(1), 2 * args.n_validation)
cloud = np.asarray(cloud[domain.get_label()]).reshape(-1, 3)  # by subdomain label
cloud = cloud[vessel.inside(cloud, margin=2e-3)][: args.n_validation]
cloud_values = vessel.evaluate(cloud)
positions = np.linspace(0.5, geometry.length - 0.5, args.n_slices)
slice_points, slice_plane = plane_points(
    geometry, positions, args.slice_spacing, margin=2e-3 * geometry.r0
)
slice_values = vessel.evaluate(slice_points)
np.savez(
    args.output,
    **{k: np.asarray(v) for k, v in vessel.options.items()},
    reynolds=args.re,
    viscosity=2.0 * U_MEAN / args.re,
    velocity_dofs=np.asarray(velocity_dofs),
    pressure_dofs=np.asarray(pressure_dofs),
    validation_points=cloud,
    validation_values=cloud_values,
    slice_points=slice_points,
    slice_plane=slice_plane,
    slice_positions=positions,
    slice_values=slice_values,
    midplane_points=plane[inside],
    midplane_values=fields[inside],
)
print(
    f"saved {args.output}: {cloud.shape[0]} validation points, "
    f"{slice_points.shape[0]} slice points on {args.n_slices} planes"
)

if args.compare:
    other, _ = load_reference(args.compare)
    theirs = other.evaluate(cloud)
    du = np.linalg.norm(theirs[:, :3] - cloud_values[:, :3])
    print(
        f"against {args.compare} ({other.describe()}): velocity relative L2 "
        f"{du / np.linalg.norm(cloud_values[:, :3]):.2e}, pressure "
        f"{np.linalg.norm(theirs[:, 3] - cloud_values[:, 3]) / np.linalg.norm(cloud_values[:, 3]):.2e}"
    )

# -- Figure ---------------------------------------------------------------------

if not args.no_plot:
    speed = np.linalg.norm(fields[:, :3], axis=1).reshape(X.shape)
    ux = np.ma.masked_invalid(fields[:, 0].reshape(X.shape))
    uz = np.ma.masked_invalid(fields[:, 2].reshape(X.shape))
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), constrained_layout=True)
    for ax, (z_low, z_high) in zip(axes, ((0.0, geometry.length), (2.0, 8.5))):
        image = ax.pcolormesh(Z, X, speed, shading="auto", cmap="viridis")
        ax.streamplot(z_line, x_line, uz, ux, color="white", density=1.6, linewidth=0.6)
        zz = np.linspace(0.0, geometry.length, 400)
        cx = np.asarray(geometry.center(zz))[:, 0]
        for sign in (-1.0, 1.0):
            ax.plot(zz, cx + sign * geometry.radius(zz), color="k", lw=1.0)
        ax.set_xlim(z_low, z_high)
        ax.set_aspect("equal")
        ax.set_xlabel("z")
        ax.set_ylabel("x")
        fig.colorbar(image, ax=ax, label="|u|", shrink=0.8)
    axes[0].set_title(
        f"aneurysm, Re {args.re:g}, stretch {args.stretch:g}: |u| and "
        f"streamlines on y = 0 (bottom: the bulge)"
    )
    name = os.path.splitext(args.output)[0] + ".png"
    fig.savefig(name, dpi=130)
    print(f"figure saved to {name}")
