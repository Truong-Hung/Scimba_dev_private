r"""Fine-tunes a pre-trained PINN with a PiSSA adapter and a second-order optimizer.

Same problem as ``pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py``:

.. math::

    -\delta u = f \text{ in } \Omega = (-1, 1)^2, \quad u = 0 \text{ on } \partial\Omega,

with :math:`u(x_1, x_2) = \sin(\pi x_1) \sin(\pi x_2)` (weak boundary conditions).

Steps:

1. pre-train an MLP PINN with Adam (the usual first-order optimizer);
2. ``fine_tune(space, "pissa", r=...)``: every Linear layer gets a rank-r adapter,
   its base weight and bias and all the other parameters are frozen, the output is
   unchanged;
3. rebuild the projector on the adapted space (standard way) and train it with
   SS-BFGS: only the adapter parameters are optimized (``n_theta`` of the
   optimizer is the adapter parameter count);
4. the same fine-tuning with the energy natural gradient (ENG) and the damping
   recommended for adapted spaces (``second_order_options``): the Gram is dense
   and small (``n_theta`` x ``n_theta``), and its known kernel (the gauge of the
   low-rank pairs) is printed by ``adapter_summary``;
5. ``merge_adapters``: a classic space again, same output.
"""

import jax

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    adapter_summary,
    fine_tune,
    merge_adapters,
    second_order_options,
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
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

jax.config.update("jax_enable_x64", True)

N_COLLOC = 1000
N_BC_COLLOC = 2000
N_EPOCHS_ADAM = 500
N_EPOCHS_SSBFGS = 100
N_EPOCHS_ENG = 40
RANK = 4
WEIGHTS = {"interior": [1.0], "boundary": [40.0]}


def f_rhs(xy):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def exact_sol(xy):
    x, y = xy[:, 0:1], xy[:, 1:2]
    return scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


def rel_l2_error(space, n=40):
    t = scimba.xp.linspace(-1.0, 1.0, n)
    xy = scimba.xp.stack(scimba.xp.meshgrid(t, t), -1).reshape(-1, 2)
    err = space.evaluate(xy) - exact_sol(xy)
    return float(scimba.xp.linalg.norm(err) / scimba.xp.linalg.norm(exact_sol(xy)))


key = scimba.random.key(0)
dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
model = LaplacianDirichletND(dx, f_rhs, bc="weak", model_type="x")

print("@@@@@@@@@@@@@@@ pre-training with Adam @@@@@@@@@@@@@@@@@@@@@")
nn = MLP(in_size=2, out_size=1, hidden_sizes=[32, 32], key=key)
space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x")
pre = Projector(model, space, sampler, optimizer="Adam", weights=WEIGHTS)
key, pre = pre.project(key, space, N_EPOCHS_ADAM, N_COLLOC, N_BC_COLLOC)
print("pre-trained: loss", pre.best_loss["total"], "error", rel_l2_error(pre.space))

print("@@@@@@@@@@@@@@@ fine-tuning with PiSSA and SS-BFGS @@@@@@@@@@@@@@@@@@@@@")
adapted = fine_tune(pre.space, "pissa", r=RANK)
print("trainable parameters: %d -> %d" % (n_trainable(pre.space), n_trainable(adapted)))

# the projector is rebuilt on the adapted space, the standard way
ft = Projector(model, adapted, sampler, optimizer="SS-BFGS", weights=WEIGHTS)
print("n_theta of the optimizer:", ft.optimizer.n_theta)
key, ft = ft.project(key, adapted, N_EPOCHS_SSBFGS, N_COLLOC, N_BC_COLLOC)
print("fine-tuned: loss", ft.best_loss["total"], "error", rel_l2_error(ft.space))

print("@@@@@@@@@@@@@@@ fine-tuning with PiSSA and ENG @@@@@@@@@@@@@@@@@@@@@")
print(adapter_summary(adapted))
eng = Projector(
    model,
    adapted,
    sampler,
    optimizer="ENG",
    weights=WEIGHTS,
    **second_order_options("ENG"),
)
key, eng = eng.project(key, adapted, N_EPOCHS_ENG, N_COLLOC, N_BC_COLLOC)
print("ENG fine-tuned: loss", eng.best_loss["total"], "error", rel_l2_error(eng.space))

print("@@@@@@@@@@@@@@@ merge the adapters @@@@@@@@@@@@@@@@@@@@@")
merged = merge_adapters(ft.space)
print("trainable parameters:", n_trainable(merged))
print("merged error", rel_l2_error(merged))
