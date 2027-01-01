r"""Solves a 2D Poisson PDE with Dirichlet and Neumann BCs using PINNs.

.. math::

    -\mu \delta u & = f in \Omega \times M \\
    u = g_D & on \Gamma_D \\
    \frac{\partial u}{\partial n} = g_N & on \Gamma_N

where :math:`x = (x_1, x_2) \in \Omega = \mathcal{D}` (with \mathcal{D} being the disk with center :math:`(x_1^0, x_2^0) = (0, 0)`), :math:`f`, :math:`g_D`, and :math:`g_N` such that :math:`u(x_1, x_2, \mu) = \log(1 + x_1^2 + x_2^2 + x_1 x_2)`, and :math:`\mu \in M = [1, 2]`.

The mixed boundary conditions (Dirichlet on the bottom boundary :math:`\Gamma_D` of the disk, Neumann on its top boundary :math:`\Gamma_N`) are enforced weakly.

The neural network used is a simple MLP (Multilayer Perceptron), and the optimization is done using SSBFGS and Natural Gradient Descent (ENG).
"""

import timeit

import scimba
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_2d import ArcCircle2D, Disk2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.physical_models.boundary_residuals import (
    DirichletResidual,
    NeumannResidual,
)
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_spaces,
)

#
N_COLLOC = 2000
N_BC_COLLOC = 3000
N_EPOCHS_ENG = 50
N_EPOCHS_SSBFGS = 500

key = scimba.random.PRNGKey(0)


def f_rhs(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    numer = 4 - x**2 - y**2 - 4 * x * y
    denom = (1 + x**2 + y**2 + x * y) ** 2
    return -mu[0:1] * numer / denom


def exact_solution(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[..., 0:1], xy[..., 1:2]
    return scimba.xp.log(1 + x**2 + y**2 + x * y)


def f_bc_rhs_s(x, n, mu):
    x, y = x[..., 0:1], x[..., 1:2]
    return scimba.xp.log(2 + x * y)


def f_bc_rhs_n(x, n, mu):
    x, y = x[..., 0:1], x[..., 1:2]
    return 2 * (1 + x * y) / (2 + x * y)


f_bc_rhs = {"S": f_bc_rhs_s, "N": f_bc_rhs_n}


class ParametricLaplacianResidual(InteriorResidual):
    def __init__(self, domain, f_rhs):
        super().__init__(domain=domain, size=1, model_type="x_mu", f_rhs=f_rhs)

    def construct_residual(self, *vars):
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        lap = rho.laplacian("x")
        return -lap * (lambda x, mu: mu)


class MixedBCLaplacian(AbstractPhysicalModel):
    def __init__(self, main_domain, f_rhs, f_bc_rhs):
        super().__init__(main_domain=main_domain)

        self.physical_residuals = {
            "interior": ParametricLaplacianResidual(main_domain, f_rhs),
            "S": DirichletResidual(domain=self.boundaries["S"], f_rhs=f_bc_rhs["S"]),
            "N": NeumannResidual(domain=self.boundaries["N"], f_rhs=f_bc_rhs["N"]),
        }


domain_mu = [(1.0, 2.0)]
domain_x = Disk2D((0.0, 0.0), 1, is_main_domain=True)
disk_up = ArcCircle2D((0.0, 0.0), 1, (0.0, scimba.xp.pi), label_str="bc north")
disk_do = ArcCircle2D((0.0, 0.0), 1, (scimba.xp.pi, 2 * scimba.xp.pi), label_str="bc south")
domain_x.add_bc_domain(disk_up)
domain_x.add_bc_domain(disk_do)
domain_x.set_boundaries_dict(
    {
        "S": ["bc south"],
        "N": ["bc north"],
    }
)

sampler = TensorizedSampler(
    [
        DomainSampler(domain_x),
        UniformParametricSampler(domain_mu),
    ],
    bc=True,
)
key = scimba.random.PRNGKey(0)

nn = MLP(in_size=3, out_size=1, hidden_sizes=[20] * 3, key=key)
space = ApproximationSpace({"x": 2, "mu": 1}, [(nn, "scalar", 1)], model_type="x_mu")

model = MixedBCLaplacian(domain_x, f_rhs, f_bc_rhs)

weights = {"interior": [1.0], "S": [30.0], "N": [30.0]}


import sys, cProfile, pstats
def run(opt, n_first, n_steady, prof=None):
    global key
    nn = MLP(in_size=3, out_size=1, hidden_sizes=[20] * 3, key=scimba.random.PRNGKey(1))
    sp = ApproximationSpace({"x": 2, "mu": 1}, [(nn, "scalar", 1)], model_type="x_mu")
    kw = {} if opt == "ENG" else {"optimizer": opt}
    p = Projector(model, sp, sampler, weights=weights, **kw)
    t = timeit.default_timer()
    key, p = p.project(key, sp, n_first, N_COLLOC, N_BC_COLLOC)
    t1 = timeit.default_timer() - t
    t = timeit.default_timer()
    if prof:
        pr = cProfile.Profile(); pr.enable()
    key, p = p.project(key, p.space, n_steady, N_COLLOC, N_BC_COLLOC)
    if prof:
        pr.disable(); pstats.Stats(pr).sort_stats("tottime").print_stats(25)
    t2 = timeit.default_timer() - t
    print(f"{opt}: first {n_first} epochs {t1:.2f} s, then {1000*t2/n_steady:.1f} ms/epoch", flush=True)

prof = len(sys.argv) > 1 and sys.argv[1] == "prof"
run("SS-BFGS", 5, 100, prof)
run("ENG", 3, 20, prof)
if scimba.get_backend() == "torch":
    import torch._dynamo.utils as du
    print(du.compile_times(repr="str", aggregate=True))
    from torch._dynamo.utils import counters
    for k in ("aot_autograd", "inductor"):
        print(k, dict(counters[k]))
