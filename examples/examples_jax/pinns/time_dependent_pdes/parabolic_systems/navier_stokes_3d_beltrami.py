r"""Unsteady 3D Navier-Stokes PINN on the Ethier-Steinman (Beltrami) flow.

.. math::

    \partial_t \mathbf u + (\mathbf u \cdot \nabla) \mathbf u - \nu \Delta \mathbf u
    + \nabla p = 0, \qquad \nabla \cdot \mathbf u = 0
    \qquad \text{in } (-1, 1)^3 \times (0, 1),

with ``rho = 1``, ``nu = 1`` and the exact solution of Ethier and Steinman,
"Exact fully 3D Navier-Stokes solutions for benchmarking", Int. J. Numer.
Methods Fluids 19 (1994):

.. math::

    u &= -a \left[e^{ax} \sin(ay + dz) + e^{az} \cos(ax + dy)\right]
    e^{-\nu d^2 t}, \\
    v &= -a \left[e^{ay} \sin(az + dx) + e^{ax} \cos(ay + dz)\right]
    e^{-\nu d^2 t}, \\
    w &= -a \left[e^{az} \sin(ax + dy) + e^{ay} \cos(az + dx)\right]
    e^{-\nu d^2 t}, \\
    p &= -\frac{a^2}{2} \Big[e^{2ax} + e^{2ay} + e^{2az}
    + 2 \sin(ax + dy) \cos(az + dx) e^{a(y + z)}
    + 2 \sin(ay + dz) \cos(ax + dy) e^{a(z + x)} \\
    &\qquad + 2 \sin(az + dx) \cos(ay + dz) e^{a(x + y)}\Big]
    e^{-2 \nu d^2 t}.

Ethier and Steinman take ``a = pi / 4``, ``d = pi / 2`` (the default here);
NSFnets (Jin et al., J. Comput. Phys. 426, 2021, section 3.3) take
``a = d = 1`` on the same cube and time interval (``--a 1 --d 1``). The
formulas are those of :func:`ethier_steinman_solution`; their momentum and
continuity residuals, read through the model of this example, are at
round-off (``tests/test_jax/physical_models/test_navier_stokes_unsteady.py``).

Model: :class:`IncompressibleNavierStokesND`, one network
``(t, x, y, z) -> (u, v, w, p)``. Velocity Dirichlet data on the six faces
and the initial velocity are weak residuals, from the exact solution; the
pressure has neither, it is defined up to a constant and compared after
subtracting the mean on the test grid (as NSFnets do). Default weights: 1 on
the interior residual, 10 on the boundary and initial ones.

Errors: relative L2 of ``u, v, w`` and of ``p - mean(p)`` on a ``21^3``
grid at ``t = 0, 0.5, 1``. Figure (saved in the working directory): ``|u|``, the
exact ``|u|`` and ``|u - u_exact|`` on the slice ``z = 0`` at ``t = 1``.

Default network: MLP 5 x 16 tanh (1236 parameters), the network budget of
the 3D aneurysm PINN examples; ``--hidden 32,32,32,32`` gives the 4 x 32
network (3460 parameters) of the comparison below.

Measured 2026-11-29 (Apple M-series CPU, 12 cores, float64,
``a = pi/4, d = pi/2``), 2000 interior, 1000 boundary and 1000 initial
points, one run each. Relative L2 errors:

==============================  =========  =========  =========  =========
run, time                         t          u          v, w       p
==============================  =========  =========  =========  =========
5 x 16, ENG, 1000 epochs, 223 s   0          3.6e-04    3.2e-04    6.5e-03
(default, points redrawn,         0.5        8.8e-04    8.0e-04    2.5e-02
peak memory 0.6 GB)               1          6.0e-03    4.3-6.0e-3 6.5e-01
4 x 32, ENG, 300 epochs, 335 s    0          6.0e-05    7e-05      1.7e-03
(points redrawn every epoch)      0.5        1.3e-04    1.2-1.6e-4 5.4e-03
                                  1          7.6e-04    0.7-1e-3   1.1e-01
4 x 32, SS-BFGS, 4000 epochs,     0          1.1e-04    1.1e-04    3.1e-03
164 s (fixed points)              0.5        3.0e-04    2.4-2.8e-4 8.2e-03
                                  1          1.5e-03    1.4e-03    1.4e-01
==============================  =========  =========  =========  =========

The pressure at ``t = 1`` is small (``e^{-2 d^2} = 7e-3`` of its initial
size), hence its larger relative error. For orientation only, NSFnets
(``a = d = 1``, a 10 x 100 network, Adam then L-BFGS-B) report 0.06-0.07 %
on the velocity and 0.7 % on the pressure at ``t = 0``, 0.4-0.6 % and 4.8 %
at ``t = 1`` (their Table 3, VP form).

Cost of one ENG epoch (warm, ``--scaling``), 3460 parameters: 0.57, 1.09,
2.26 and 4.70 s for 1000, 2000, 4000 and 8000 interior points (7000 to
56 000 residual rows), peak memory 0.83, 1.13, 1.75 and 3.02 GB: linear in
the number of rows. At 4000 points, 1420 parameters cost 0.40 s and
8900 parameters 12.3 s (4.3 GB), about the square of the parameter count:
the Gram product ``A^T A`` dominates.

Options: ``--quick`` (tiny run, a smoke test), ``--optimizer``
(``ENG``, ``SS-BFGS``, ``Adam``...), ``--epochs``, ``--n-colloc`` (interior
points; boundary and initial points get half as many each), ``--hidden``,
``--a``, ``--d``, ``--scaling 1000,2000,4000`` (warm time per ENG epoch for
each number of interior points, then exit).
"""

import argparse
import os
import timeit

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.temporal_pde.navier_stokes import (
    IncompressibleNavierStokesND,
    ethier_steinman_solution,
)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--quick", action="store_true", help="tiny run (smoke test)")
parser.add_argument("--optimizer", default="ENG")
parser.add_argument("--epochs", type=int, default=None)
parser.add_argument("--n-colloc", type=int, default=None)
parser.add_argument("--hidden", default="16,16,16,16,16")
parser.add_argument("--a", type=float, default=np.pi / 4)
parser.add_argument("--d", type=float, default=np.pi / 2)
parser.add_argument("--learning-rate", type=float, default=None, help="Adam only")
parser.add_argument("--scaling", default=None, help="comma-separated n_colloc list")
parser.add_argument("--no-plot", action="store_true")
args = parser.parse_args()

A, D, NU = args.a, args.d, 1.0
T_MIN, T_MAX = 0.0, 1.0
HIDDEN = [int(h) for h in args.hidden.split(",")]
DEFAULT_EPOCHS = {"ENG": 1000, "SS-BFGS": 4000}.get(args.optimizer, 20000)
N_EPOCHS = args.epochs or (20 if args.quick else DEFAULT_EPOCHS)
N_COLLOC = args.n_colloc or (500 if args.quick else 2000)
# Quasi-Newton methods keep one set of points (their curvature pairs compare
# gradients of the same loss); first-order and natural-gradient methods draw
# new points at every epoch.
RESAMPLE = args.optimizer not in ("L-BFGS", "SS-BFGS", "SS-Broyden")
if args.quick:
    HIDDEN = [16, 16]


def exact(t, x):
    """``(u, v, w, p)`` at ``t`` (shape ``(..., 1)``) and ``x`` (``(..., 3)``)."""
    return ethier_steinman_solution(t, x, A, D, NU)


def f_bc_rhs(t, x, n):
    return exact(t, x)[:3]


def f_ic_rhs(x):
    return exact(scimba.xp.zeros(1), x)[:3]


domain_x = HypercubeND([(-1.0, 1.0)] * 3, is_main_domain=True)
domain_t = (T_MIN, T_MAX)
sampler = TensorizedSampler(
    [UniformTimeSampler(domain_t), DomainSampler(domain_x)],
    model_type="t_x",
    bc=True,
    ic=True,
)
model = IncompressibleNavierStokesND(
    domain_x,
    domain_t,
    dim=3,
    nu=NU,
    f_bc_rhs=f_bc_rhs,
    f_ic_rhs=f_ic_rhs,
)


def make_projector(optimizer, key):
    """A fresh network and its projector."""
    nn = MLP(in_size=4, out_size=4, hidden_sizes=HIDDEN, key=key)
    space = ApproximationSpace({"t": 1, "x": 3}, [(nn, "vec", 4)], model_type="t_x")
    kwargs = {}
    if optimizer == "Adam" and args.learning_rate is not None:
        kwargs["learning_rate"] = args.learning_rate
    return space, Projector(model, space, sampler, optimizer=optimizer, **kwargs)


def n_params(space):
    return sum(int(np.size(leaf)) for leaf in scimba.tree.leaves(space.models))


key = scimba.random.key(0)

# ── cost per epoch against the number of points (ENG), then exit ─────────────
if args.scaling is not None:
    for n in [int(s) for s in args.scaling.split(",")]:
        space, pinn = make_projector("ENG", key)
        chunk = 5
        t0 = timeit.default_timer()
        _, trained = pinn.project(key, space, chunk, n, n // 2, n // 2)
        cold = timeit.default_timer() - t0
        t0 = timeit.default_timer()
        trained.project(key, trained.space, chunk, n, n // 2, n // 2)
        warm = (timeit.default_timer() - t0) / chunk
        rows = 4 * n + 3 * (n // 2) * 2
        print(
            f"n_colloc {n:6d}  rows {rows:7d}  params {n_params(space)}  "
            f"first call {cold:6.1f} s  warm {warm * 1e3:8.1f} ms/epoch",
            flush=True,
        )
    raise SystemExit(0)

# ── training ─────────────────────────────────────────────────────────────────
space, pinn = make_projector(args.optimizer, key)
P = n_params(space)
print(
    f"optimizer {args.optimizer}, MLP {HIDDEN}, {P} parameters, "
    f"{N_COLLOC} interior + {N_COLLOC // 2} boundary + {N_COLLOC // 2} initial "
    f"points ({'redrawn every epoch' if RESAMPLE else 'fixed'}), {N_EPOCHS} epochs, a = {A:.4f}, d = {D:.4f}"
)
start = timeit.default_timer()
key, pinn = pinn.project(
    key,
    space,
    N_EPOCHS,
    N_COLLOC,
    N_COLLOC // 2,
    N_COLLOC // 2,
    resample=RESAMPLE,
)
train_time = timeit.default_timer() - start
print(f"training time {train_time:.1f} s, best loss {pinn.best_loss}")

# ── errors on a 21^3 grid ───────────────────────────────────────────────────
evaluate = ParamVecFunction.cat(
    pinn.space.create_variables()
).vmap_on_physical_variables()
g = np.linspace(-1.0, 1.0, 21)
grid = scimba.xp.asarray(
    np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
)
print("relative L2 errors (pressure up to its mean on the grid):")
print("   t       u         v         w         p")
for t_val in (0.0, 0.5, 1.0):
    t = scimba.xp.full((grid.shape[0], 1), t_val)
    pred = np.array(evaluate(pinn.space, t, grid))
    ref = np.array(exact(t, grid))
    pred[:, 3] -= pred[:, 3].mean()
    ref[:, 3] -= ref[:, 3].mean()
    errs = np.linalg.norm(pred - ref, axis=0) / np.linalg.norm(ref, axis=0)
    print(f"  {t_val:3.1f}  " + "  ".join(f"{e:.2e}" for e in errs))

# ── figure: slice z = 0 at t = 1 ────────────────────────────────────────────
if not args.no_plot:
    s = np.linspace(-1.0, 1.0, 101)
    X, Y = np.meshgrid(s, s, indexing="ij")
    pts = scimba.xp.asarray(np.stack([X.ravel(), Y.ravel(), 0.0 * X.ravel()], -1))
    t = scimba.xp.full((pts.shape[0], 1), T_MAX)
    pred = np.asarray(evaluate(pinn.space, t, pts))[:, :3]
    ref = np.asarray(exact(t, pts))[:, :3]
    fields = [
        (np.linalg.norm(pred, axis=1), "PINN $|\\mathbf{u}|$"),
        (np.linalg.norm(ref, axis=1), "exact $|\\mathbf{u}|$"),
        (np.linalg.norm(pred - ref, axis=1), "$|\\mathbf{u} - \\mathbf{u}_{ex}|$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, (val, title) in zip(axes, fields):
        im = ax.pcolormesh(X, Y, val.reshape(X.shape), shading="auto", cmap="viridis")
        ax.set_title(f"{title}, $z = 0$, $t = {T_MAX:g}$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax)
    out = os.path.splitext(os.path.basename(__file__))[0] + ".png"
    fig.savefig(out, dpi=110)
    print(f"figure saved to {out}")
    plt.show()
