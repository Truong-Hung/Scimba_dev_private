r"""Transfer of the aneurysm WS-PINN to a stretched bulge: full weights or adapters.

The source is the WS-PINN of ``navier_stokes_3d_aneurysm.py`` on the
reference geometry (``--source-reference``, bulge stretch 1): trained here
with that script's defaults, or read back from its ``--save-network``
directory (``--source``). The target is the same vessel with the bulge
stretched by ``lambda`` (``--reference``, a FEM reference computed with
``solve_aneurysm_3d.py --stretch 1.3``): same tube length, inlet and outlet,
a longer bulge and a weaker ring vortex.

Transfer, three stages on the target, each a ``Projector`` (ENG):

1. boundary warm-up: the no-slip residual on the NEW wall and the OLD slices
   (the source's measurements, all inside the larger target vessel);
2. new slices: the target's measurements, with the wall;
3. physics: :class:`NavierStokesND` with the wall no-slip residual and the
   target's measurements (the WS-PINN of step 2 on the target).

Variants (``--variants``): ``full`` (every weight trained), ``pissa`` and
``lora`` (rank ``--rank`` adapters on every layer through
:func:`~scimba_jax.nonlinear_approximation.fine_tuning.fine_tune`, the base
weights frozen, ENG damped by ``second_order_options("ENG")``), and
``scratch`` (the step 2 pipeline on the target from a new network, the
baseline). Errors: relative L2 of the velocity on the target's validation
cloud (and on the bulge ``3 < z < 7``), the pressure up to its mean.

Measured 2026-11-29 (Apple M-series CPU, 12 cores, float64, peak memory
1.1 GB), stretch 1.3 (reference ``aneurysm_stretch13_s6_l3.npz``), 100 % of
the slices, no noise. Source: the step 2 network (300 + 1000 epochs,
velocity 2.7e-03 on its own geometry), read with ``--source``; on the
target, before any transfer, velocity 7.3e-02 (bulge 0.11), pressure 0.15.
Stage times include their compilation:

=======  =====================  ======  ======  ======  ========  ========  ========
variant  stage                  epochs  time    params  velocity  (bulge)   pressure
=======  =====================  ======  ======  ======  ========  ========  ========
full     new wall + old slices     100  9.2 s     1220  5.9e-02   8.5e-02   0.53
\        new wall + new slices     100  8.8 s     1220  3.0e-03   4.7e-03   0.36
\        physics                   300  80.3 s    1220  2.16e-03  3.19e-03  4.1e-03
pissa    new wall + old slices     100  4.7 s      649  5.5e-02   7.7e-02   0.17
\        new wall + new slices     100  4.3 s      649  3.4e-03   4.8e-03   0.14
\        physics                   300  49.2 s     649  2.23e-03  3.29e-03  3.9e-03
lora     new wall + old slices     100  4.7 s      649  5.2e-02   7.2e-02   0.17
\        new wall + new slices     100  4.7 s      649  3.6e-03   5.3e-03   0.19
\        physics                   300  50.1 s     649  2.26e-03  3.32e-03  3.8e-03
scratch  WS-PINN (step 2)         1300  266.9 s   1220  2.15e-03  3.16e-03  4.0e-03
=======  =====================  ======  ======  ======  ========  ========  ========

The three transfers reach the accuracy of a training from scratch in 98 s
(full weights) and 58-60 s (rank 4 adapters, 649 trainable reals: the
first layer has rank 3), against 267 s: an ENG step costs about the square
of the trainable count. On clean dense slices the measurements already fix
the velocity (3e-03 after stage 2); the physics stage brings the pressure
(0.14-0.36 to 4e-03) and the last third of the velocity error.

Options: ``--source-reference``, ``--reference`` (both required),
``--source DIR``, ``--variants full,pissa,lora,scratch``, ``--rank``,
``--epochs-boundary``, ``--epochs-data``, ``--epochs-physics`` (transfer
stages), ``--scratch-epochs-data``, ``--scratch-epochs-physics``,
``--fraction``, ``--noise``, ``--seed`` (target measurements; the old slices
use the same share and noise), ``--continuity-weight``, ``--wall-weight``,
``--data-weight``, ``--n-colloc``, ``--n-wall``, ``--n-data``, ``--quick``.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aneurysm_pinn as ap  # noqa: E402

import scimba  # noqa: E402
from scimba_jax.nonlinear_approximation.fine_tuning import (  # noqa: E402
    fine_tune,
    second_order_options,
)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--source-reference", required=True, help="stretch 1 .npz")
parser.add_argument("--reference", required=True, help="target (stretched) .npz")
parser.add_argument("--source", default=None, help="saved source network dir")
parser.add_argument("--variants", default="full,pissa,lora,scratch")
parser.add_argument("--rank", type=int, default=4, help="adapter rank")
parser.add_argument("--epochs-boundary", type=int, default=100)
parser.add_argument("--epochs-data", type=int, default=100)
parser.add_argument("--epochs-physics", type=int, default=300)
parser.add_argument("--source-epochs-data", type=int, default=300)
parser.add_argument("--source-epochs-physics", type=int, default=1000)
parser.add_argument("--scratch-epochs-data", type=int, default=300)
parser.add_argument("--scratch-epochs-physics", type=int, default=1000)
parser.add_argument("--fraction", type=float, default=1.0)
parser.add_argument("--noise", type=float, default=0.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--continuity-weight", type=float, default=1.0)
parser.add_argument("--wall-weight", type=float, default=10.0)
parser.add_argument("--data-weight", type=float, default=1.0)
parser.add_argument("--n-colloc", type=int, default=2000)
parser.add_argument("--n-wall", type=int, default=1000)
parser.add_argument("--n-data", type=int, default=2000)
parser.add_argument("--quick", action="store_true", help="tiny run (smoke test)")
args = parser.parse_args()
if args.quick:
    for name in (
        "epochs_boundary",
        "epochs_data",
        "epochs_physics",
        "source_epochs_data",
        "source_epochs_physics",
        "scratch_epochs_data",
        "scratch_epochs_physics",
    ):
        setattr(args, name, 5)
    args.n_colloc, args.n_wall, args.n_data = 200, 100, 200
variants = [v for v in args.variants.split(",") if v]
counts = dict(n_colloc=args.n_colloc, n_wall=args.n_wall, n_data=args.n_data)
weights = dict(
    data=args.data_weight, wall=args.wall_weight, continuity=args.continuity_weight
)

source = ap.Reference(args.source_reference)
target = ap.Reference(args.reference)
source_domain, target_domain = source.domain(), target.domain()
old_points, old_velocities = source.measurements(args.fraction, args.noise, args.seed)
new_points, new_velocities = target.measurements(args.fraction, args.noise, args.seed)
print(f"source {source.describe()}")
print(f"target {target.describe()}")
print(
    f"measurements: {old_points.shape[0]} old and {new_points.shape[0]} new points "
    f"({100 * args.fraction:g} % of each slice, noise {100 * args.noise:g} %)"
)


def ws_pinn(reference, domain, points, velocities, epochs_data, epochs_physics, key):
    """The step 2 pipeline from a new network: data only, then physics."""
    space = ap.make_space(domain, key=scimba.random.key(0))
    warm = ap.data_model(domain, points, velocities)
    stage = ap.Stage(
        "data", warm, ap.weights_of(warm, data=args.data_weight), epochs_data, **counts
    )
    key, space, t_data, _ = stage.run(space, key)
    physics = ap.physics_model(domain, reference.viscosity, points, velocities)
    stage = ap.Stage(
        "physics", physics, ap.weights_of(physics, **weights), epochs_physics, **counts
    )
    key, space, t_physics, _ = stage.run(space, key)
    return key, space, t_data + t_physics


key = scimba.random.key(1)

# -- The source network ---------------------------------------------------------
if args.source:
    template = ap.make_space(source_domain, key=scimba.random.key(0))
    found, source_space = template.load("aneurysm_pinn", path=args.source)
    assert found, f"no saved network under {args.source}"
    t_source = 0.0
else:
    key, source_space, t_source = ws_pinn(
        source,
        source_domain,
        old_points,
        old_velocities,
        args.source_epochs_data,
        args.source_epochs_physics,
        key,
    )
print(
    f"source WS-PINN ({t_source:.0f} s): on the source {ap.format_errors(ap.errors(source_space, source))}; "
    f"on the target, before transfer, {ap.format_errors(ap.errors(source_space, target))}",
    flush=True,
)

# -- The transfer stages ----------------------------------------------------------
boundary = ap.data_model(target_domain, old_points, old_velocities, wall=True)
new_data = ap.data_model(target_domain, new_points, new_velocities, wall=True)
physics = ap.physics_model(target_domain, target.viscosity, new_points, new_velocities)
stages = [
    ap.Stage(
        "new wall + old slices",
        boundary,
        ap.weights_of(boundary, **weights),
        args.epochs_boundary,
        **counts,
    ),
    ap.Stage(
        "new wall + new slices",
        new_data,
        ap.weights_of(new_data, **weights),
        args.epochs_data,
        **counts,
    ),
    ap.Stage(
        "physics",
        physics,
        ap.weights_of(physics, **weights),
        args.epochs_physics,
        **counts,
    ),
]

rows = []
for variant in variants:
    if variant == "scratch":
        key, space, seconds = ws_pinn(
            target,
            target_domain,
            new_points,
            new_velocities,
            args.scratch_epochs_data,
            args.scratch_epochs_physics,
            key,
        )
        epochs = args.scratch_epochs_data + args.scratch_epochs_physics
        rows.append(
            ("scratch", "WS-PINN", epochs, seconds, ap.parameter_count(space),
             ap.errors(space, target))
        )  # fmt: skip
        print(f"scratch: {seconds:.1f} s, {ap.format_errors(rows[-1][-1])}", flush=True)
        continue
    if variant == "full":
        space, options = source_space, {}
    elif variant in ("pissa", "lora"):
        space = fine_tune(source_space, variant, r=args.rank)
        options = second_order_options("ENG")
    else:
        raise ValueError(f"unknown variant {variant!r}")
    n_theta = ap.parameter_count(space)
    total = 0.0
    for stage in stages:
        start = time.perf_counter()
        key, space, seconds, _ = stage.run(space, key, **options)
        total += seconds
        err = ap.errors(space, target)
        rows.append((variant, stage.name, stage.epochs, seconds, n_theta, err))
        print(
            f"{variant}, {stage.name}: {seconds:.1f} s, {ap.format_errors(err)}",
            flush=True,
        )
    print(f"{variant}: {total:.1f} s in all", flush=True)

print(
    "\nvariant  stage                   epochs   time    params  errors (relative L2)"
)
for variant, name, epochs, seconds, n_theta, err in rows:
    print(
        f"{variant:7s}  {name:22s}  {epochs:6d}  {seconds:6.1f} s  {n_theta:5d}  "
        f"{ap.format_errors(err)}"
    )
