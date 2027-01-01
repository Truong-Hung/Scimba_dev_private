r"""Specialises a parametric PINN to one parameter value with a few adapter weights.

A parametric PINN :math:`u_\theta(x; \mu)` is trained over a whole parameter box
(moderate accuracy), then refined at ONE value :math:`\mu^*` by fine-tuning a few
adapter weights only. Problem:

.. math::

    -\delta u = f \text{ in } \Omega = (-1, 1)^2, \quad u = 0 \text{ on } \partial\Omega,

with the manufactured solution
:math:`u(x_1, x_2; \mu) = \sin(\pi x_1) \sin(\pi x_2) (1 + a \sin(k \pi (x_1 - c)))`,
:math:`\mu = (k, c, a) \in [2, 4] \times [-0.3, 0.3] \times [0.3, 0.7]`
(frequency, shift and amplitude of the oscillation), :math:`f = -\delta u`
(weak boundary conditions).

Steps:

1. pre-train an MLP :math:`(x, \mu) \mapsto u` (2337 parameters) with ENG over the
   whole box;
2. at :math:`\mu^*`, the same ``Projector`` with a degenerate parameter box
   ``UniformParametricSampler([(v, v), ...])`` (every sampled parameter is
   :math:`\mu^*`): ``fine_tune(space, "pissa", ...)`` then ENG with
   ``second_order_options`` on the adapters only;
3. references from the same start: all the weights trained (ENG), and a small
   non-parametric PINN of about 1000 parameters trained from scratch at
   :math:`\mu^*` (the cost reference).

The training runs by chunks of 20 epochs; the compilation (first chunk minus the
following ones) is reported apart from the run time. Single seed, CPU float64:
see ``doc_math/06_parametric_pinn.html`` of the fine-tuning package for the
statistics over three seeds and for the reading of the table.
"""

import timeit

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    fine_tune,
    second_order_options,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

import jax  # isort: skip

jax.config.update("jax_enable_x64", True)

BOX = [(2.0, 4.0), (-0.3, 0.3), (0.3, 0.7)]  # k, c, a
MU_STAR = {"interior": (3.0, 0.0, 0.5), "near the edge": (3.85, 0.27, 0.65)}
N_PRETRAIN = 500
N_FINE_TUNE = 100
CHUNK = 20
TARGET = 1.0e-3  # relative L2 error whose time is reported
WEIGHTS = {"interior": [1.0], "boundary": [40.0]}
PI = scimba.xp.pi


def exact_sol(xy, mu):
    x, y = xy[..., 0:1], xy[..., 1:2]
    k, c, a = mu[0], mu[1], mu[2]
    return (
        scimba.xp.sin(PI * x)
        * scimba.xp.sin(PI * y)
        * (1.0 + a * scimba.xp.sin(k * PI * (x - c)))
    )


def f_rhs(xy, mu):
    hess = jax.hessian(lambda z: exact_sol(z, mu)[0])(xy)
    return -(hess[0, 0] + hess[1, 1])[None]


def rel_l2_error(space, mu, n=40):
    t = scimba.xp.linspace(-1.0, 1.0, n)
    xy = scimba.xp.stack(scimba.xp.meshgrid(t, t), -1).reshape(-1, 2)
    if space.dims.get("mu", 0):  # parametric space
        mus = scimba.xp.tile(scimba.xp.asarray(mu)[None, :], (xy.shape[0], 1))
        u = space.evaluate(xy, mus)
    else:
        u = space.evaluate(xy)
    ex = exact_sol(xy, mu)
    return float(scimba.xp.linalg.norm(u - ex) / scimba.xp.linalg.norm(ex))


def train_by_chunks(projector, key, n_epochs, mu):
    """Runs the projector by chunks; returns the error curve and the timings."""
    times, errors = [], []
    for _ in range(n_epochs // CHUNK):
        start = timeit.default_timer()
        key, projector = projector.project(key, projector.space, CHUNK, 1000, 1000)
        times.append(timeit.default_timer() - start)
        errors.append(rel_l2_error(projector.space, mu))
    compile_time = max(times[0] - float(np.median(times[1:])), 0.0)
    run_time = np.cumsum(times) - compile_time  # cumulated run time per chunk
    run_time[0] = max(times[0] - compile_time, 0.0)
    return key, projector, errors, run_time, compile_time


def time_to_target(errors, run_time):
    hit = [t for e, t in zip(errors, run_time) if e <= TARGET]
    return "%.2f" % hit[0] if hit else "not reached"


def report(label, n_theta, errors, run_time, compile_time):
    print(
        "%-34s n_theta %5d  error %.1e  run time %5.2f s  compile %4.2f s"
        "  time to %.0e: %s"
        % (
            label,
            n_theta,
            errors[-1],
            run_time[-1],
            compile_time,
            TARGET,
            time_to_target(errors, run_time),
        )
    )


dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
model = LaplacianDirichletND(dx, f_rhs, bc="weak", model_type="x_mu")
eng = second_order_options("ENG")

print("@@@@@@@@@@@@@@@ parametric pre-training with ENG @@@@@@@@@@@@@@@@@@@@@")
key = scimba.random.key(0)
key, key_net = scimba.random.split(key)
nn = MLP(in_size=5, out_size=1, hidden_sizes=[32, 32, 32], key=key_net)
space = ApproximationSpace({"x": 2, "mu": 3}, [(nn, "scalar", 3)], model_type="x_mu")
sampler = TensorizedSampler([DomainSampler(dx), UniformParametricSampler(BOX)], bc=True)
pre = Projector(model, space, sampler, optimizer="ENG", weights=WEIGHTS, **eng)
start = timeit.default_timer()
for _ in range(N_PRETRAIN // 100):
    key, pre = pre.project(key, pre.space, 100, 2000, 2000)
print(
    "n_theta %d, %d epochs, %.1f s"
    % (n_trainable(pre.space), N_PRETRAIN, (timeit.default_timer() - start))
)
base = pre.space
rng = np.random.default_rng(1)
test_mus = [tuple(rng.uniform(lo, hi) for lo, hi in BOX) for _ in range(20)]
errs = [rel_l2_error(base, mu, 30) for mu in test_mus]
print("error over 20 random mu: mean %.1e, max %.1e" % (np.mean(errs), np.max(errs)))

for where, mu in MU_STAR.items():
    print("\n@@@@@@@@@@@@@@@ mu* %s = %s @@@@@@@@@@@@@@@@@@@@@" % (where, mu))
    print("parametric PINN before: error %.1e" % rel_l2_error(base, mu))
    # a point as parameter domain: every parameter sample equals mu*
    point_sampler = TensorizedSampler(
        [DomainSampler(dx), UniformParametricSampler([(v, v) for v in mu])], bc=True
    )

    for label, family, targets, cfg in [
        ("adapters PiSSA r=1 (layers 1, 2)", "pissa", [1, 2], {"r": 1}),
        ("adapters PiSSA r=4 (all layers)", "pissa", None, {"r": 4}),
    ]:
        adapted = fine_tune(base, family, targets=targets, key=key, **cfg)
        ft = Projector(
            model, adapted, point_sampler, optimizer="ENG", weights=WEIGHTS, **eng
        )
        key, ft, e, t, c = train_by_chunks(ft, key, N_FINE_TUNE, mu)
        report(label, n_trainable(adapted), e, t, c)

    full = Projector(
        model, base, point_sampler, optimizer="ENG", weights=WEIGHTS, **eng
    )
    key, full, e, t, c = train_by_chunks(full, key, N_FINE_TUNE, mu)
    report("all weights, same start", n_trainable(base), e, t, c)

    # the cost reference: a small non-parametric PINN trained from scratch at mu*
    small_model = LaplacianDirichletND(
        dx,
        lambda xy, mu=mu: f_rhs(xy, scimba.xp.asarray(mu)),
        bc="weak",
        model_type="x",
    )
    key, key_net = scimba.random.split(key)
    small_nn = MLP(in_size=2, out_size=1, hidden_sizes=[22, 22, 16], key=key_net)
    small = ApproximationSpace({"x": 2}, [(small_nn, "scalar", None)], model_type="x")
    small_sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
    scratch = Projector(
        small_model, small, small_sampler, optimizer="ENG", weights=WEIGHTS, **eng
    )
    key, scratch, e, t, c = train_by_chunks(scratch, key, N_FINE_TUNE, mu)
    report("small PINN from scratch at mu*", n_trainable(small), e, t, c)
