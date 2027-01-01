r"""WS-PINN: 3D flow in a fusiform aneurysm from wall no-slip and slice data.

.. math::

    (\mathbf u \cdot \nabla) \mathbf u - \nu \Delta \mathbf u + \nabla p = 0,
    \qquad \nabla \cdot \mathbf u = 0

in the tube ``|(x, y) - c(z)| < R(z)``, ``0 < z < 12``,
``R(z) = 1 + 0.6 exp(-((z - 5) / (1.25 lambda))^2)``
(:class:`~scimba_jax.domains.meshless_domains.domains_3d.FusiformAneurysm3D`),
``nu = 0.02`` (Re 100). The PINN knows neither the inflow nor the outflow:
its only conditions are the no-slip on the wall and velocity measurements on
slices ``z = const`` (the setting of a phase-contrast MRI, as in the
"wall-and-slices" PINNs of the cardiovascular literature). The slices are
drawn from the FEM reference (``--reference``, written by
``examples/examples_jax/fem/solve/classical_approach/navier_stokes/solve_aneurysm_3d.py``):
23 planes ``z = 0.5 .. 11.5``, in-plane step 0.1, a share ``--fraction`` of
each plane, Gaussian noise ``--noise`` relative to the peak speed
(:func:`~scimba_jax.physical_models.synthetic_data.noisy_subset`).

Network: one MLP 5 x 16 tanh ``x -> (u, v, w, p)`` (1220 parameters), its
input rescaled from the bounding box (``"box"`` embedding).

Training, two stages, each a ``Projector`` (ENG):

1. data warm-up: the measurements alone
   (``CollocComponentsDataResidual`` on ``u, v, w``);
2. physics: :class:`NavierStokesND` (momentum and continuity, continuity
   weight ``--continuity-weight``) with the wall no-slip residual only
   (``bc_residuals``), plus the measurements.

Errors: relative L2 of the velocity on the 20 000 validation points of the
reference (and on the bulge ``3 < z < 7`` alone); the pressure, defined up to
a constant without an outlet condition, up to its mean. The error after
stage 1 is the data-only fit, the one after stage 2 the WS-PINN.

Measured 2026-11-29 (Apple M-series CPU, 12 cores, float64), reference
``aneurysm_s6_l3.npz`` (51 764 DOFs), default options (300 + 1000 ENG
epochs; per epoch 2000 interior, 1000 wall and 2000 data points):

=========================  ==============  ======  ======  ========  ========  ========
measurements               stage           epochs  time    velocity  (bulge)   pressure
=========================  ==============  ======  ======  ========  ========  ========
100 %, no noise (9211)     data only          300  16.7 s  3.9e-03   6.6e-03   0.98
\                          data + physics    1000  250 s   2.7e-03   4.4e-03   5.3e-03
20 %, noise 15 % (1836)    data only          300  17.0 s  0.62      0.59      1.3
\                          data + physics    1000  246 s   7.1e-02   7.6e-02   6.9e-02
=========================  ==============  ======  ======  ========  ========  ========

Peak memory 0.64 GB. With dense clean slices the data alone already give
the velocity to 0.4 % (the planes are 0.5 apart, the flow is smooth) and
the physics gains a factor 1.4, but it is the only source of the pressure.
With 20 % of the points and 15 % noise (a per-component standard deviation
of 0.3, 52 % of the velocity in relative L2), the data-only fit
follows the noise and is worse than the measurements between the planes;
momentum, continuity and the wall bring the velocity to 7 %, well below the
noise level.

Options: ``--reference`` (required), ``--fraction`` (share of each slice,
1.0 / 0.6 / 0.2), ``--noise`` (0 / 0.05 / 0.15), ``--seed`` (of the draw),
``--epochs-data``, ``--epochs-physics``, ``--continuity-weight``,
``--wall-weight``, ``--data-weight``, ``--n-colloc``, ``--n-wall``,
``--n-data``, ``--hidden``, ``--save-network DIR`` (the trained space, read
back by ``navier_stokes_3d_aneurysm_transfer.py --source DIR``), ``--quick``
(smoke test), ``--no-plot``.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aneurysm_pinn as ap  # noqa: E402

import scimba  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--reference", required=True, help="FEM reference .npz")
parser.add_argument("--fraction", type=float, default=1.0, help="share of a slice")
parser.add_argument("--noise", type=float, default=0.0, help="relative to max |u|")
parser.add_argument("--seed", type=int, default=0, help="seed of the measurements")
parser.add_argument("--epochs-data", type=int, default=300)
parser.add_argument("--epochs-physics", type=int, default=1000)
parser.add_argument("--continuity-weight", type=float, default=1.0)
parser.add_argument("--wall-weight", type=float, default=10.0)
parser.add_argument("--data-weight", type=float, default=1.0)
parser.add_argument("--n-colloc", type=int, default=2000, help="interior points")
parser.add_argument("--n-wall", type=int, default=1000, help="wall points")
parser.add_argument("--n-data", type=int, default=2000, help="measurements per epoch")
parser.add_argument("--hidden", default="16,16,16,16,16")
parser.add_argument("--save-network", default=None, help="directory")
parser.add_argument("--quick", action="store_true", help="tiny run (smoke test)")
parser.add_argument("--no-plot", action="store_true")
args = parser.parse_args()
if args.quick:
    args.epochs_data, args.epochs_physics = 10, 10
    args.n_colloc, args.n_wall, args.n_data = 200, 100, 200

reference = ap.Reference(args.reference)
domain = reference.domain()
points, velocities = reference.measurements(args.fraction, args.noise, args.seed)
print(f"reference {reference.describe()}")
print(
    f"measurements: {points.shape[0]} points ({100 * args.fraction:g} % of each "
    f"slice), noise {100 * args.noise:g} % of max |u|"
)
hidden = [int(h) for h in args.hidden.split(",")]
space = ap.make_space(domain, hidden, key=scimba.random.key(0))
print(f"network MLP {hidden}, {ap.parameter_count(space)} parameters")
counts = dict(n_colloc=args.n_colloc, n_wall=args.n_wall, n_data=args.n_data)

key = scimba.random.key(1)
results = []

warm = ap.data_model(domain, points, velocities)
stage = ap.Stage(
    "data only",
    warm,
    ap.weights_of(warm, data=args.data_weight),
    args.epochs_data,
    **counts,
)
key, space, seconds, loss = stage.run(space, key)
results.append((stage.name, stage.epochs, seconds, loss, ap.errors(space, reference)))

physics = ap.physics_model(domain, reference.viscosity, points, velocities)
stage = ap.Stage(
    "data + physics",
    physics,
    ap.weights_of(
        physics,
        data=args.data_weight,
        wall=args.wall_weight,
        continuity=args.continuity_weight,
    ),
    args.epochs_physics,
    **counts,
)
key, space, seconds, loss = stage.run(space, key)
results.append((stage.name, stage.epochs, seconds, loss, ap.errors(space, reference)))

print("\nstage            epochs   time     loss      errors (relative L2)")
for name, epochs, seconds, loss, err in results:
    print(
        f"{name:15s}  {epochs:6d}  {seconds:6.1f} s  {loss:.2e}  "
        f"{ap.format_errors(err)}"
    )

if args.save_network:
    space.save("aneurysm_pinn", path=args.save_network)
    print(f"network saved under {args.save_network}")

if not args.no_plot:
    name = os.path.splitext(os.path.basename(__file__))[0] + ".png"
    ap.midplane_figure(
        space,
        reference,
        f"WS-PINN, {100 * args.fraction:g} % of the slices, noise "
        f"{100 * args.noise:g} %: plane y = 0",
        name,
    )
    print(f"figure saved to {name}")
