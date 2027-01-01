# %%

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxvSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.features import (
    FourierMLP,
    PeriodicResNet,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.neural_nets.coordinates_based_nets.res_net import GenericResNet
from scimba_torch.numerical_solvers.collocation_projector import (
    NaturalGradientProjector,
)
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian1DDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor

torch.set_default_dtype(torch.float64)

X_MIN = 0.0
X_MAX = 10 * np.pi
V_MIN = -9
V_MAX = 9

DOMAIN_X = Segment1D((X_MIN, X_MAX), is_main_domain=True)
X_SAMPLER = DomainSampler(DOMAIN_X)

DOMAIN_V = Segment1D((V_MIN, V_MAX), is_main_domain=True)
V_SAMPLER = DomainSampler(DOMAIN_V)

DOMAIN_MU = []
MU_SAMPLER = UniformParametricSampler(DOMAIN_MU)

SAMPLER = TensorizedSampler([X_SAMPLER, V_SAMPLER, MU_SAMPLER])

SHIFT = 0  # shift the distribution function to avoid negative values
EPS_BOT = 0.1
F_AVERAGE = 1 + SHIFT * (V_MAX - V_MIN) + EPS_BOT

# %%

# file_name = "data/BOT_eps0.03_t20.0_Nx128_Nv64.h5"
# file_name = "data/BOT_eps0.03_t20.0_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime2001_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime10001_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime50001_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_Nx512_Nv256.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime501_Nx512_Nv256.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime2001_Nx512_Nv256.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime10001_Nx512_Nv256.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_Nx1024_Nv512.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime501_Nx1024_Nv512.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime2001_Nx1024_Nv512.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime5001_Nx2048_Nv1024.h5"  # about 100 minutes
# file_name = "data/BOT_1_eps0.03_t40.0_ntime1001_Nx512_Nv256.h5"
# file_name = "data/BOT_1_eps0.03_t40.0_ntime201_Nx2048_Nv1024.h5"
file_name = "data/BOT_1_eps0.03_t40.0_ntime10001_Nx2048_Nv1024.h5"  # about 2.5 hours
# file_name = "data/BOT_1_eps0.03_t40.0_ntime5001_Nx4096_Nv2048.h5"
# file_name = "data/BOT_eps0.03_t30.0_Nx1024_Nv512.h5"
# file_name = "data/BOT_eps0.03_t40.0_Nx1024_Nv512.h5"

data = h5py.File(f"../classical_sl/{file_name}", "r")

fdistribu = data["fdistribu_period"][()]
efield = data["efield_period"][()]
timegrid = data["timegrid"][()]

x_grid = data["xgrid_period"][()]
v_grid = data["vgrid_period"][()]

x_grid_tensor = torch.tensor(x_grid, dtype=torch.float64)
v_grid_tensor = torch.tensor(v_grid, dtype=torch.float64)

T = timegrid[-1]
dt = timegrid[1] - timegrid[0]

# create a spline interpolator for the distribution function
f_final_spline = RegularGridInterpolator(
    (x_grid, v_grid),
    # fdistribu[-6],
    fdistribu[-1],
    # fdistribu[40],
    method="cubic",
    bounds_error=False,
    fill_value=None,
)

# create a spline interpolator for the electric field
e_final_spline = RegularGridInterpolator(
    (x_grid,),
    # efield[-6],
    efield[-1],
    # efield[40],
    method="cubic",
    bounds_error=False,
    fill_value=None,
)

# %%


def compute_initial_condition(X, V, use_torch=True):
    cos = torch.cos if use_torch else np.cos
    exp = torch.exp if use_torch else np.exp
    pi = torch.pi if use_torch else np.pi

    Teq = 1
    T_bot = 0.2
    V_bot = 3.8
    epsilon = 0.03
    kx = 0.4

    factor1 = (1 - EPS_BOT) / (2 * pi * Teq) ** 0.5
    factor2 = 2 * EPS_BOT / (2 * pi * T_bot) ** 0.5

    f1_eq = factor1 * exp(-0.5 * V**2 / Teq)
    f2_eq = factor2 * exp(-((V - V_bot) ** 2) / (2 * T_bot))

    feq = f1_eq + f2_eq
    return SHIFT + feq * (1 + epsilon * cos(kx * X))


def initial_condition(x, v, mu):
    # evaluate the initial condition at the input collocation points (x, v, mu)
    x_ = x.get_components()
    v_ = v.get_components()
    return compute_initial_condition(x_, v_)


def final_condition(x, v, mu):
    # evaluate the spline interpolator at the input collocation points (x, v, mu)
    x_ = x.get_components().squeeze().detach().cpu().numpy()
    v_ = v.get_components().squeeze().detach().cpu().numpy()
    pts = np.stack((x_, v_), axis=1)
    interp = SHIFT + f_final_spline(pts)
    return torch.tensor(interp).unsqueeze(1)


class LaplacianFromDistributionFunction(Laplacian1DDirichletStrongForm):
    r"""
    $-\Delta \varphi = f(x, \mu)$ with Dirichlet boundary conditions.
    """

    def __init__(self, space_Φ, space_f, n_collocation_v=64, **kwargs):
        super().__init__(
            space_Φ,
            f=None,
            g=lambda x, mu: torch.zeros_like(x.get_components()),
            **kwargs,
        )
        self.f_space = space_f
        self.n_collocation_v = n_collocation_v
        self.linear = True

    def rhs(self, w, x, mu):
        r"""
        Compute the right-hand side (RHS) of the PDE.
        """

        nx, nv = x.shape[0], self.n_collocation_v

        v = torch.linspace(V_MIN, V_MAX, nv + 1)[:-1]

        x_ = x.get_components().squeeze()

        x_, v_ = torch.meshgrid(x_, v, indexing="ij")

        x_ = x_.flatten().unsqueeze(1)
        v_ = v_.flatten().unsqueeze(1)

        mu_ = torch.ones((nx * nv, 0))

        x_ = LabelTensor(x_)
        v_ = LabelTensor(v_)
        mu_ = LabelTensor(mu_)

        f = self.f_space.evaluate(x_, v_, mu_).w

        rho = torch.sum(f.reshape((nx, nv, 1)), dim=1) * (V_MAX - V_MIN) / nv

        return rho - F_AVERAGE

    def operator(self, w, x, mu):
        r"""
        Compute the differential operator of the PDE.
        """
        Φ = w.get_components()
        return self.grad(self.grad(Φ, x), x)

    def functional_operator(self, func, x, mu, theta):
        r"""
        Compute the differential operator of the PDE, in functional form.
        """
        grad_u = torch.func.jacrev(func, 0)
        grad_grad_u = torch.func.jacrev(grad_u, 0)(x, mu, theta)
        return grad_grad_u[..., 0, 0]

    def functional_operator_bc(self, func, x, n, mu, theta):
        return func(x, mu, theta)


# %%


def plot_f(evaluate, sampler, n_samples=100_000):
    # Create meshgrid over the domain
    nx, nv = 384, 384  # resolution of the grid
    x_lin = torch.linspace(0, 10 * np.pi, nx)
    v_lin = torch.linspace(-9, 9, nv)
    X, V = torch.meshgrid(x_lin, v_lin, indexing="ij")

    # Flatten grid for evaluation
    x_flat = X.reshape(-1, 1)
    v_flat = V.reshape(-1, 1)
    mu = torch.full((x_flat.shape[0], 0), fill_value=0)
    x_flat = LabelTensor(x_flat)
    v_flat = LabelTensor(v_flat)
    mu = LabelTensor(mu)

    # Evaluate model and exact solution
    sol_exact = final_condition(x_flat, v_flat, mu).reshape(nx, nv)
    res = evaluate(x_flat, v_flat, mu).w.reshape(nx, nv)
    error = torch.abs(sol_exact - res)
    L2_error = torch.sqrt(torch.mean(error**2)).item()

    # Convert tensors to CPU numpy arrays for plotting
    X = X.cpu().numpy()
    V = V.cpu().numpy()
    sol_exact = sol_exact.detach().cpu().numpy()
    res = res.detach().cpu().numpy()
    error = error.detach().cpu().numpy()

    # Plot with contourf and contour
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    n_contour = 200
    n_drawn_contours = n_contour // 10

    cf0 = axes[0].contourf(X, V, res, levels=200, cmap="turbo")
    fig.colorbar(cf0, ax=axes[0])
    axes[0].set_title("Approximation")
    axes[0].contour(
        cf0,
        levels=cf0.levels[::n_drawn_contours],
        colors="w",
        alpha=0.5,
        linewidths=0.8,
    )

    cf1 = axes[1].contourf(X, V, sol_exact, levels=200, cmap="turbo")
    fig.colorbar(cf1, ax=axes[1])
    axes[1].set_title("Exact Solution")
    axes[1].contour(
        cf1,
        levels=cf1.levels[::n_drawn_contours],
        colors="w",
        alpha=0.5,
        linewidths=0.8,
    )

    cf2 = axes[2].contourf(X, V, error, levels=200, cmap="jet")
    fig.colorbar(cf2, ax=axes[2])
    axes[2].set_title(f"Error (relative L2: {L2_error:.2e})")
    axes[2].contour(
        cf2,
        levels=cf2.levels[::n_drawn_contours],
        colors="w",
        alpha=0.5,
        linewidths=0.8,
    )

    plt.tight_layout()
    plt.savefig(f"{file_name[:-3]}_sol_and_error_final_resnet.png")
    plt.show()
    plt.close()


def plot_Φ(pinn_Φ, sampler, n_samples=16 * 2048):  # noqa: N802
    x, v, mu = sampler.sample(16 * 2048)
    x_ = x.get_components().squeeze().detach().cpu()

    phi = pinn_Φ.space.evaluate(x, mu)
    E = pinn_Φ.space.grad(phi, x)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    E_approx = E.squeeze().detach().cpu().numpy()
    E_ref = e_final_spline(x_)
    ax[0].scatter(x_, E_approx, s=1)
    ax[0].scatter(x_, E_ref, s=1, label="exact")
    ax[0].legend()
    ax[1].scatter(x_, E_approx - E_ref, s=1)
    plt.savefig(f"{file_name[:-3]}_Electric_field_final_resnet.png")
    plt.show()
    plt.close()


# %%


def plot_from_neural_sl(
    n_collocation_Φ_v: int = 128,
    layer_sizes_f: list = [30, 30, 30],
    layer_sizes_Φ: list = [30, 30],
    net_f=GenericMLP,
    net_Φ=FourierMLP,
    layer_structure_f: list = [30, 3],
    layer_structure_Φ: list = [30, 2],
    plot: bool = True,
    iter: str = -1,
    file_name_ending: str = "",
):
    """
    Solves the Vlasov-Poisson equation with a neural semi-Lagrangian scheme .
    """

    torch.random.manual_seed(0)

    # create the approximation space, based on the chosen MLP
    space_f = NNxvSpace(
        1,
        0,
        net_f,
        DOMAIN_X,
        DOMAIN_V,
        SAMPLER,
        layer_sizes=layer_sizes_f,
        layer_structure=layer_structure_f,
        activation_type="sine",
        activation_output="relu4",
        nb_features=15,
        mean=0,
        std=1 / 2.5,
    )

    # create the space for the potential

    sampler_Φ = TensorizedSampler(
        [DomainSampler(DOMAIN_X), UniformParametricSampler([])]
    )

    def post_processing(inputs, x, mu):
        x1 = x.get_components()
        phi = 4 * (X_MAX - x1) * (x1 - X_MIN) / (X_MAX - X_MIN) ** 2
        return inputs * phi

    def functional_post_processing(func, x, mu, theta):
        phi = 4 * (X_MAX - x[0]) * (x[0] - X_MIN) / (X_MAX - X_MIN) ** 2
        return func(x, mu, theta) * phi

    space_Φ = NNxSpace(
        1,
        0,
        net_Φ,
        DOMAIN_X,
        sampler_Φ,
        layer_sizes=layer_sizes_Φ,
        layer_structure=layer_structure_Φ,
        activation_type="sine",
        post_processing=post_processing,
        nb_features=15,
        mean=0,
        std=1 / 2.5,
    )
    pde_Φ = LaplacianFromDistributionFunction(
        space_Φ, space_f, n_collocation_v=n_collocation_Φ_v
    )
    pinn_Φ = NaturalGradientPinnsElliptic(
        pde_Φ,
        bc_type="strong",
        functional_post_processing=functional_post_processing,
    )

    # define the function computing the electric field

    def electric_field(t, x, mu):
        """Computes the electric field at time t  and position x using a piece-wise constant approximation in time"""
        Φ = pinn_Φ.pde.space.evaluate(x, mu).w
        return pinn_Φ.pde.space.grad(Φ, x)

    # create the projector onto the approximation space
    # when the projection is applied, rhs will be projected onto the approximation space
    # rhs will be modified through the iterations of the neural SL method
    projector = NaturalGradientProjector(space_f, rhs=initial_condition)

    # load the final projector for f
    if iter >= 0:
        name = iter if iter > 0 else "initial"
        projector.load(f"data/BOT_{name}_resnet_order2_nt_400_T_40")
        pinn_Φ.load(f"data/BOT_efield_{name}_resnet_order2_nt_400_T_40")
        return space_f, pinn_Φ

    projector.load(f"data/BOT_final_{file_name_ending}")
    # projector.load(f"data/BOT_90_resnet_order2_nt_150_T_30-40")
    # projector.load("data/BOT_final_resnet_order2_nt_100_low_colloc")
    # projector.load("data/BOT_final_resnet_order2_high_dt_lower_colloc")
    # projector.load("data/bump_on_tail_982_periodic_f_resnet_E_resnet_lower_dt_lower_colloc")
    # projector.load("data/bump_on_tail_initial_periodic_f_resnet_E_resnet_lower_dt_higher_colloc")
    # projector.load("data/bump_on_tail_final_periodic_f_resnet_E_resnet_lower_dt")
    # projector.load("data/bump_on_tail_490_periodic_f_resnet_E_resnet_lower_colloc")
    # projector.load("data/bump_on_tail_485_periodic_f_resnet_E_resnet_lower_dt_normal_colloc")
    # projector.load("data/bump_on_tail_final_periodic_f_resnet_E_resnet")
    # projector.load("data/bump_on_tail_493_periodic_resnet_500_steps")
    # projector.load("data/bump_on_tail_final_periodic_resnet_500_steps")

    # plot the distribution function at the final time
    plot_f(space_f.evaluate, SAMPLER)

    # load the final projector for Φ
    pinn_Φ.load(f"data/BOT_efield_final_{file_name_ending}")
    # pinn_Φ.load(f"data/BOT_efield_90_resnet_order2_nt_150_T_30-40")
    # pinn_Φ.load("data/BOT_efield_final_resnet_order2_nt_100_low_colloc")
    # pinn_Φ.load("data/BOT_efield_final_resnet_order2_high_dt_lower_colloc")
    # pinn_Φ.load("data/bump_on_tail_efield_982_periodic_f_resnet_E_resnet_lower_dt_lower_colloc")
    # pinn_Φ.load("data/bump_on_tail_efield_initial_periodic_f_resnet_E_resnet_lower_dt_higher_colloc")
    # pinn_Φ.load("data/bump_on_tail_efield_final_periodic_f_resnet_E_resnet_lower_dt")
    # pinn_Φ.load("data/bump_on_tail_efield_490_periodic_f_resnet_E_resnet_lower_colloc")
    # pinn_Φ.load("data/bump_on_tail_efield_485_periodic_f_resnet_E_resnet_lower_dt_normal_colloc")
    # pinn_Φ.load("data/bump_on_tail_efield_final_periodic_f_resnet_E_resnet")
    # pinn_Φ.load("data/bump_on_tail_efield_493_periodic_resnet_500_steps")
    # pinn_Φ.load("data/bump_on_tail_efield_final_periodic_resnet_500_steps")

    # plot the potential at the final time
    plot_Φ(pinn_Φ, SAMPLER)

    return space_f, pinn_Φ


# %%

if __name__ == "__main__":
    space_f, pinn = plot_from_neural_sl(
        # file_name_ending="resnet_adap_order2_nt_200_T_40",
        file_name_ending="resnet_order2_nt_400_T_40",
        # file_name_ending="resnet_order2_nt_200_T_40",
        # file_name_ending="{file_name_ending}",
        # file_name_ending="resnet_order2_nt_50_high_colloc_T_30-40",
        n_collocation_Φ_v=256 - 1,
        # net_f=FourierMLP,
        # net_f=GenericResNet,
        net_f=PeriodicResNet,
        layer_sizes_f=[30] * 3,
        layer_structure_f=[30, 9, [1, 3], [4, 6], [7, 9]],
        # layer_structure_f=[30, 6, [1, 3], [4, 6]],
        # layer_structure_f=[25, 6, [1, 3], [4, 6]],
        # net_Φ=FourierMLP,
        net_Φ=GenericResNet,
        layer_sizes_Φ=[30] * 3,
        layer_structure_Φ=[20, 6, [1, 3], [4, 6]],
        # layer_structure_Φ=[30, 6, [1, 3], [4, 6]],
    )

# %%

# plot a slice

n = 50_000
v = torch.linspace(-2.5, 6, n)[:, None]
x = torch.ones_like(v) * 5 * np.pi
mu = torch.zeros((n, 0))
v, x, mu = LabelTensor(v), LabelTensor(x), LabelTensor(mu)

exact = final_condition(x, v, mu)
approx = space_f.evaluate(x, v, mu).w

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
with torch.no_grad():
    ax[0].plot(v.x, approx, label="approx")
    ax[0].plot(v.x, exact, label="exact")
    ax[0].legend()
    ax[1].plot(v.x, approx - exact, label="error")
    ax[1].legend()
plt.show()

# %%

# plot energy

dx = x_grid[1] - x_grid[0]
dv = v_grid[1] - v_grid[0]

electric_nrj_ex = []
for E in efield:
    electric_nrj_ex.append(0.5 * (np.sum(E[:-1] * E[:-1]) * dx))

kinetic_nrj_ex = []
for f in fdistribu:
    vf2 = v_grid[None, :-1] ** 2 * f[:-1, :-1]
    kinetic_nrj_ex.append(0.5 * dx * dv * vf2.sum())

electric_nrj_approx = []
kinetic_nrj_approx = []

for i in range(1, 200):
    space_f, pinn = plot_from_neural_sl(
        n_collocation_Φ_v=256 - 1,
        net_f=PeriodicResNet,
        layer_sizes_f=[30] * 3,
        # layer_structure_f=[30, 6, [1, 3], [4, 6]],
        layer_structure_f=[30, 9, [1, 3], [4, 6], [7, 9]],
        net_Φ=GenericResNet,
        layer_sizes_Φ=[30] * 3,
        layer_structure_Φ=[20, 6, [1, 3], [4, 6]],
        iter=i,
    )

    x = LabelTensor(torch.linspace(X_MIN, X_MAX, 2501, requires_grad=True)[:-1, None])
    dx = (x[1] - x[0]).x.item()
    mu = LabelTensor(torch.zeros((x.shape[0], 0)))

    Phi = pinn.pde.space.evaluate(x, mu).w
    E = pinn.pde.space.grad(Phi, x)
    electric_nrj_approx.append(0.5 * (torch.sum(E * E) * dx).item())

    x = torch.linspace(X_MIN, X_MAX, 513, requires_grad=True)[:-1]
    dx = (x[1] - x[0]).item()
    v = torch.linspace(V_MIN, V_MAX, 513, requires_grad=True)[:-1]
    dv = (v[1] - v[0]).item()

    x_, v_ = torch.meshgrid(x, v, indexing="ij")
    x_ = LabelTensor(x_.flatten().unsqueeze(1))
    v_ = LabelTensor(v_.flatten().unsqueeze(1))
    mu = LabelTensor(torch.zeros((x_.shape[0], 0)))
    f = space_f.evaluate(x_, v_, mu).w
    kinetic_nrj_approx.append(0.5 * (torch.sum(f * v_.x**2) * dx * dv).item())

t_ = timegrid[:: 201 // 50]

plt.plot(t_, electric_nrj_ex, label="exact", linestyle="None", marker="x")
plt.plot(np.linspace(t_[1], t_[-1], 199), electric_nrj_approx, label="approx")
plt.legend()

plt.figure()

plt.plot(t_, kinetic_nrj_ex, label="exact", linestyle="None", marker="x")
plt.plot(np.linspace(t_[1], t_[-1], 199), kinetic_nrj_approx, label="approx")
plt.legend()

plt.figure()

plt.plot(t_, kinetic_nrj_ex, label="kinetic", linestyle="None", marker="x")
plt.plot(
    t_,
    [e + k for e, k in zip(electric_nrj_ex, kinetic_nrj_ex)],
    label="total",
    linestyle="None",
    marker="x",
)
plt.legend()

plt.figure()

plt.plot(
    np.linspace(t_[1], t_[-1], 199),
    kinetic_nrj_approx,
    label="kinetic",
    linestyle="None",
    marker="x",
)
plt.plot(
    np.linspace(t_[1], t_[-1], 199),
    [e + k for e, k in zip(electric_nrj_approx, kinetic_nrj_approx)],
    label="total",
    linestyle="None",
    marker="x",
)
plt.legend()

# %%

# test computing the average

# Monte-Carlo

n = 1024 * 512
x, v, mu = SAMPLER.sample(n)
avg = (V_MAX - V_MIN) * space_f.evaluate(x, v, mu).w.mean().item()
error = abs(avg - F_AVERAGE) / F_AVERAGE
print(f"MC, n={n:.2e}, avg={avg:.3f}, error={error:.3e}")

# rectangle

nx = 1024
nv = 512
x = torch.linspace(X_MIN, X_MAX, nx + 1)[:-1]
v = torch.linspace(V_MIN, V_MAX, nv + 1)[:-1]
x, v = torch.meshgrid(x, v, indexing="ij")
x = LabelTensor(x.reshape(-1, 1))
v = LabelTensor(v.reshape(-1, 1))
mu = LabelTensor(torch.zeros((x.shape[0], 0)))
avg = (V_MAX - V_MIN) * space_f.evaluate(x, v, mu).w.mean().item()
error = abs(avg - F_AVERAGE) / F_AVERAGE
print(f"rectangle, n={nx * nv:.2e}, avg={avg:.3f}, error={error:.3e}")

# %%

if __name__ == "__main__":
    # plots

    space = space_f

    for bounds in [  # plots different zooms
        ((0, 10 * np.pi), (-9, 9)),
        ((0, 5), (2, 5)),
        ((25, 10 * np.pi), (2, 4)),
        ((15, 20), (0, 2.5)),
        ((20, 28), (1, 4)),
    ]:
        # Create meshgrid over the domain
        nx, nv = 384, 384  # resolution of the grid
        x_lin = torch.linspace(bounds[0][0], bounds[0][1], nx)
        v_lin = torch.linspace(bounds[1][0], bounds[1][1], nv)
        X, V = torch.meshgrid(x_lin, v_lin, indexing="ij")

        # Flatten grid for evaluation
        x_flat = X.reshape(-1, 1)
        v_flat = V.reshape(-1, 1)
        mu = torch.full((x_flat.shape[0], 0), fill_value=0)
        x_flat = LabelTensor(x_flat)
        v_flat = LabelTensor(v_flat)
        mu = LabelTensor(mu)

        # Evaluate model and exact solution
        sol_exact = final_condition(x_flat, v_flat, mu).reshape(nx, nv)
        res = space.evaluate(x_flat, v_flat, mu).w.reshape(nx, nv)
        error = torch.abs(sol_exact - res)
        L2_error = torch.sqrt(torch.mean(error**2) / torch.mean(sol_exact**2)).item()

        # Convert tensors to CPU numpy arrays for plotting
        X = X.cpu().numpy()
        V = V.cpu().numpy()
        sol_exact = sol_exact.detach().cpu().numpy()
        res = res.detach().cpu().numpy()
        error = error.detach().cpu().numpy()

        # Plot with contourf and contour
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        n_contour = 200
        n_drawn_contours = n_contour // 10

        # import matplotlib.cm as cm
        # import matplotlib.colors as mcolors
        # vmin, vmax = np.min(sol_exact), np.max(sol_exact)
        # norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        # mappable = cm.ScalarMappable(norm=norm, cmap="turbo")
        # fig.colorbar(mappable, ax=axes[0])

        cf0 = axes[0].contourf(X, V, res, levels=200, cmap="turbo")
        fig.colorbar(cf0, ax=axes[0])
        axes[0].set_title("Approximation")
        axes[0].contour(
            cf0,
            levels=cf0.levels[::n_drawn_contours],
            colors="w",
            alpha=0.5,
            linewidths=0.8,
        )

        cf1 = axes[1].contourf(X, V, sol_exact, levels=200, cmap="turbo")
        fig.colorbar(cf1, ax=axes[1])
        axes[1].set_title("Exact Solution")
        axes[1].contour(
            cf1,
            levels=cf1.levels[::n_drawn_contours],
            colors="w",
            alpha=0.5,
            linewidths=0.8,
        )

        cf2 = axes[2].contourf(X, V, error, levels=200, cmap="jet")
        fig.colorbar(cf2, ax=axes[2])
        axes[2].set_title(f"Error (relative L2: {L2_error:.2e})")
        axes[2].contour(
            cf2,
            levels=cf2.levels[::n_drawn_contours],
            colors="w",
            alpha=0.5,
            linewidths=0.8,
        )

        plt.tight_layout()
        b_x = (int(bounds[0][0]), int(bounds[0][1]))
        b_v = (int(bounds[1][0]), int(bounds[1][1]))
        plt.savefig(f"data/error_[{b_x}]_[{b_v}]_resnet.png")
        plt.show()
        plt.close()


# %%


def force_aspect(ax, ratio=1):
    xleft, xright = ax.get_xlim()
    ybottom, ytop = ax.get_ylim()
    ax.set_aspect(abs((xright - xleft) / (ybottom - ytop)) * ratio)


def plot_2d_contourf(
    fig,
    ax,
    x1,
    x2,
    w,
    w_exact=None,
    n_visu=768,
    n_contour=250,
    colormap=None,
    draw_contours=True,
    draw_exact_contours=True,
    n_drawn_contours=10,
    error=False,
    respect_aspect_ratio=False,
    levels=None,
):
    import numpy as np

    if error:
        draw_exact_contours = False
    if draw_exact_contours and w_exact is None:
        raise ValueError("w_exact must be provided if draw_exact_contours is True")

    if colormap is None:
        colormap = "jet" if error else "turbo"

    im = ax.contourf(
        x1,
        x2,
        w,
        n_contour,
        cmap="turbo" if colormap is None else colormap,
        zorder=-9,
    )
    if draw_contours:
        ax.contour(
            x1,
            x2,
            w,
            levels=(
                im.levels[:: n_contour // n_drawn_contours]
                if levels is None
                else levels
            ),
            zorder=-9,
            colors="white",
            alpha=0.5,
            linewidths=0.8,
        )
    if draw_exact_contours:
        ax.contour(
            x1,
            x2,
            w_exact,
            levels=n_drawn_contours if levels is None else levels,
            zorder=-9,
            colors="black",
            alpha=0.5,
            linewidths=1.2,
        )

    if respect_aspect_ratio:
        ax.set_aspect("equal")
    else:
        force_aspect(ax, 1)

    ticks = np.linspace(w.min(), w.max(), 8)

    if error:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=ticks)
        cbar.ax.yaxis.get_major_formatter().set_powerlimits((0, 0))
        cbar.ax.yaxis.get_major_formatter().useMathText = True
    else:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=ticks)


def save_to_file(space_f, T, n_visu=768, init=False):
    T = float(T)
    sol_path = Path.cwd() / Path("sol")
    sol_path.mkdir(parents=True, exist_ok=True)
    save_path = f"2D_BOT_{T}"

    # Create meshgrid over the domain
    nx, nv = n_visu, n_visu  # resolution of the grid
    x_lin = torch.linspace(0, 10 * np.pi, nx)
    v_lin = torch.linspace(-9, 9, nv)
    X, V = torch.meshgrid(x_lin, v_lin, indexing="ij")

    # Flatten grid for evaluation
    x_flat = X.reshape(-1, 1)
    v_flat = V.reshape(-1, 1)
    mu = torch.full((x_flat.shape[0], 0), fill_value=0)
    x_flat = LabelTensor(x_flat)
    v_flat = LabelTensor(v_flat)
    mu = LabelTensor(mu)

    # Evaluate model and exact solution
    sol_exact = final_condition(x_flat, v_flat, mu).reshape(nx, nv)
    res = space_f.evaluate(x_flat, v_flat, mu).w.reshape(nx, nv)
    error = torch.abs(sol_exact - res)

    # Convert tensors to CPU numpy arrays for plotting
    X = X.cpu().numpy()
    V = V.cpu().numpy()
    sol_exact = sol_exact.detach().cpu().numpy()
    res = res.detach().cpu().numpy()
    error = error.detach().cpu().numpy()

    # plot solution and error

    fig_s, ax_s = plt.subplots(1, 1, figsize=(5, 5), tight_layout=True)
    plot_2d_contourf(
        fig_s,
        ax_s,
        X,
        V,
        res,
        sol_exact,
        draw_exact_contours=False,
        n_visu=n_visu,
        levels=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35],
    )
    plt.gca().set_rasterization_zorder(-1)
    fig_s.savefig(sol_path / (save_path + "_prediction.pdf"), format="pdf")
    print(f"saved to {sol_path / (save_path + '_prediction.pdf')}")
    plt.show()
    plt.close(fig_s)

    fig_s, ax_s = plt.subplots(1, 1, figsize=(5, 5), tight_layout=True)
    plot_2d_contourf(fig_s, ax_s, X, V, error, n_visu=n_visu, error=True)
    plt.gca().set_rasterization_zorder(-1)
    fig_s.savefig(sol_path / (save_path + "_error.pdf"), format="pdf")
    print(f"saved to {sol_path / (save_path + '_error.pdf')}")
    plt.show()
    plt.close(fig_s)

    # display relative errors

    rel_L2 = np.sqrt(np.mean(error**2) / np.mean(sol_exact**2))
    rel_Linf = np.max(error) / np.max(sol_exact)
    return rel_L2, rel_Linf


errors = []
# all_i = [24, 52, 76, 100, 124, 152, 176, 200]
# all_i = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
all_i = [0]
for i in all_i:
    f_final_spline = RegularGridInterpolator(
        (x_grid, v_grid),
        fdistribu[i // 4],
        method="cubic",
        bounds_error=False,
        fill_value=None,
    )

    space_f, pinn = plot_from_neural_sl(
        n_collocation_Φ_v=256 - 1,
        net_f=PeriodicResNet,
        layer_sizes_f=[30] * 3,
        layer_structure_f=[30, 9, [1, 3], [4, 6], [7, 9]],
        net_Φ=GenericResNet,
        layer_sizes_Φ=[30] * 3,
        layer_structure_Φ=[20, 6, [1, 3], [4, 6]],
        iter=i,
    )

    errors.append(save_to_file(space_f, 40 * (i / 200)))

for i_err, error in enumerate(errors):
    L2, Linf = error
    print(
        f"Time {40 * (all_i[i_err] / 200)}: Relative L2 error: {L2:.2e}, Relative Linf error: {Linf:.2e}"
    )


# %%


class NonUniformSampler(TensorizedSampler):
    """
    Non-uniform sampler: samples points mostly around the zeroes of a given function f.
    In practice, this function is the gradient of the distribution function.
    """

    def __init__(self, f, list_sampler, **kwargs):
        super().__init__(list_sampler, **kwargs)
        self.uniform_sampler = super().sample
        self.f = f

    def sample_around_zeroes(self, n, sigma=0.05, keep=0.75) -> tuple[torch.Tensor]:
        x, v, mu = self.uniform_sampler(2 * n)
        f_values = self.f(x, v, mu).w[:, 0]
        weights = torch.exp(-(f_values**2) / (2 * sigma**2))
        return x[weights > keep], v[weights > keep], mu[weights > keep]

    def sample(self, n: int) -> LabelTensor:
        """
        Samples `n` points.
        Note: four parameters are available in the sampler:
            - the three sigmas which control how much the points are concentrated around the zeroes
            - the proportion of uniform points in the sample (unif_proportion)

        Args:
            n (int): Number of points to sample.

        Returns:
            LabelTensor: A tensor of sampled points with their subdomain labels.
        """
        unif_proportion = 0.2
        n_non_unif = int((1 - unif_proportion) * n)

        x_a, v_a, mu_a = self.sample_around_zeroes(n, sigma=100)

        if x_a.shape[0] >= n_non_unif:
            x_a, v_a, mu_a = x_a[:n_non_unif], v_a[:n_non_unif], mu_a[:n_non_unif]

        remaining = n - x_a.shape[0]
        print(n, remaining)
        x_unif, v_unif, mu_unif = self.uniform_sampler(remaining)

        x = x_a.concatenate(x_unif, dim=0)
        v = v_a.concatenate(v_unif, dim=0)
        mu = mu_a.concatenate(mu_unif, dim=0)

        return x, v, mu


def create_non_uniform_sampler(space):
    # the sampler samples around the zeroes of the gradient of the distribution function

    # the function below computes this gradient
    def grad_for_sample(x, v, mu):
        x.x.requires_grad_()
        v.x.requires_grad_()

        w = space.evaluate(x, v, mu).w  # compute the distribution function

        dw_x = space.grad(w, x)  # compute the gradient with respect to x
        dw_v = space.grad(w, v)  # compute the gradient with respect to v

        dw = torch.cat([dw_x, dw_v], dim=1)
        grad_w2 = (dw**2).sum(dim=1, keepdim=True)
        res = 1 / (1e-2 + grad_w2)

        return MultiLabelTensor(res)

    return NonUniformSampler(grad_for_sample, [X_SAMPLER, V_SAMPLER, MU_SAMPLER])


if __name__ == "__main__":
    import time

    adaptive_sampler = create_non_uniform_sampler(space_f)

    start = time.perf_counter()
    x, v, mu = adaptive_sampler.sample(112**2)
    print(f"adaptive sampling took {time.perf_counter() - start:.2f} seconds")

    start = time.perf_counter()
    f = space_f.evaluate(x, v, mu).w
    print(f"evaluation took {time.perf_counter() - start:.2f} seconds")

    with torch.no_grad():
        plt.scatter(x.x, v.x, c=f, cmap="turbo", s=0.1)
        plt.colorbar()

# %%
