# %%


import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.fft import fft, fftfreq, ifft
from scipy.interpolate import RegularGridInterpolator

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxvSpace
from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.mesh_based_quadrature import RectangleMethod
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
from scimba_torch.numerical_solvers.temporal_pde.neural_semilagrangian import (
    Characteristic,
    NeuralSemiLagrangian,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian1DDirichletStrongForm,
)
from scimba_torch.physical_models.kinetic_pde.vlasov import Vlasov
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

file_name = "data/BOT_1_eps0.03_t20.0_ntime2001_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_Nx512_Nv256.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_Nx1024_Nv512.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime2001_Nx1024_Nv512.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime5001_Nx2048_Nv1024.h5"  # about 100 minutes
# file_name = "data/BOT_1_eps0.03_t40.0_ntime1001_Nx512_Nv256.h5"
# file_name = "data/BOT_epss0.03_t30.0_Nx1024_Nv512.h5"
# file_name = "data/BOT_eps0.03_t40.0_Nx1024_Nv512.h5"

data = h5py.File(f"../classical_sl/{file_name}", "r")

fdistribu = data["fdistribu_period"][()]
efield = data["efield_period"][()]
timegrid = data["timegrid"][()]

x_grid = data["xgrid_period"][()]
v_grid = data["vgrid_period"][()]

x_grid_tensor = torch.tensor(x_grid, dtype=torch.float64)
v_grid_tensor = torch.tensor(v_grid, dtype=torch.float64)

f_init = fdistribu[+0]
f_final = fdistribu[-1]

T = timegrid[-1]
dt = timegrid[1] - timegrid[0]

# create a spline interpolator for the distribution function
f_init_spline = RegularGridInterpolator(
    (x_grid, v_grid), f_init, method="cubic", bounds_error=False, fill_value=None
)

f_final_spline = RegularGridInterpolator(
    (x_grid, v_grid), f_final, method="cubic", bounds_error=False, fill_value=None
)

# create a spline interpolator for the distribution function
efield_spline = []
for e in efield:
    efield_spline.append(
        RegularGridInterpolator(
            (x_grid,),
            e,
            method="cubic",
            bounds_error=False,
            fill_value=None,
        )
    )

fdistribu_spline = []
for f in fdistribu:
    fdistribu_spline.append(
        RegularGridInterpolator(
            (x_grid, v_grid),
            f,
            method="cubic",
            bounds_error=False,
            fill_value=None,
        )
    )

# %%


def compute_initial_condition(X, V, use_torch=True):
    cos = torch.cos if use_torch else np.cos
    exp = torch.exp if use_torch else np.exp
    pi = torch.pi if use_torch else np.pi

    SHIFT = 0
    EPS_BOT = 0.1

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


def f_of_nt(x, v, mu, iter):
    # evaluate the spline interpolator at the input collocation points (x, v, mu)
    x_ = x.get_components().squeeze().detach().cpu().numpy()
    v_ = v.get_components().squeeze().detach().cpu().numpy()
    pts = np.stack((x_, v_), axis=1)
    interp = SHIFT + fdistribu_spline[iter](pts)
    return torch.tensor(interp).unsqueeze(1)


def compute_density(f_space, x_grid, v_grid):
    nx, nv = len(x_grid) - 1, len(v_grid) - 1

    x_, v_ = torch.meshgrid(x_grid[:-1], v_grid[:-1], indexing="ij")

    x_ = x_.flatten().unsqueeze(1)
    v_ = v_.flatten().unsqueeze(1)

    mu_ = torch.ones((x_.shape[0], 0))

    x_, v_, mu_ = LabelTensor(x_), LabelTensor(v_), LabelTensor(mu_)

    f = f_space.evaluate(x_, v_, mu_).w

    return torch.sum(f.reshape((nx, nv, 1)), dim=1) * (V_MAX - V_MIN) / nv


def compute_E_with_fourier(f_space):  # noqa: N802
    # Modes for Poisson equation
    nx = len(x_grid) - 1
    xmin = DOMAIN_X.bounds[0][0].item()
    xmax = DOMAIN_X.bounds[0][1].item()
    modes = np.zeros(nx)
    k = 2 * np.pi / (xmax - xmin)
    modes = k * nx * fftfreq(nx)
    modes += modes == 0  # avoid division by zero
    # Fourier transform of the density
    rho = compute_density(f_space, x_grid_tensor, v_grid_tensor)
    rho = rho.squeeze().detach().cpu().numpy()
    rhok = fft(rho) / modes
    # compute electric field
    e = np.real(ifft(-1j * rhok))
    # add periodic point
    e = np.concatenate((e, [e[0]]))
    # compute spline
    return RegularGridInterpolator(
        (x_grid,), e, method="cubic", bounds_error=False, fill_value=None
    )


def simpson(f, x, dim: int):
    """
    Composite Simpson's rule along one dimension.

    Args:
        f   (Tensor): input tensor of shape (..., N, ...)
        x   (Tensor): 1D tensor of length N, uniformly spaced
        dim (int)   : which dim of `f` corresponds to x

    Returns:
        Tensor with dim `dim` integrated out.
    """
    n = x.numel()
    if n % 2 == 0:
        raise ValueError(f"Simpson's rule requires an odd number of points, got n={n}")
    # uniform spacing
    h = (x[-1] - x[0]) / (n - 1)

    # build weights: [1, 4, 2, 4, 2, …, 4, 1]
    w = torch.ones(n, device=x.device, dtype=x.dtype)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0

    # reshape weights to broadcast over f
    shape = [1] * f.dim()
    shape[dim] = n
    w = w.view(shape)

    return (h / 3) * torch.sum(f * w, dim=dim)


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
        self.f_average = kwargs.get("f_average", None)

    def rhs(self, w, x, mu, use_sum=True):
        r"""
        Compute the right-hand side (RHS) of the PDE.
        """

        nx, nv = x.shape[0], self.n_collocation_v

        if not use_sum:
            v = torch.linspace(V_MIN, V_MAX, nv)
        else:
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
        # f_average = (V_MAX - V_MIN) * f.mean().item()

        if use_sum:
            rho = torch.sum(f.reshape((nx, nv, 1)), dim=1) * (V_MAX - V_MIN) / nv
        else:
            rho = simpson(f.reshape((nx, nv, 1)), v, dim=1)

        # return rho - F_AVERAGE
        return rho - self.f_average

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
        x, v, mu = self.uniform_sampler(10 * n)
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


# %%


def plot(evaluate, sampler, T, iter, file_name_ending, n_samples=100_000):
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
    sol_exact = f_of_nt(x_flat, v_flat, mu, iter).reshape(nx, nv)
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

    plt.suptitle(f"Solution and Error at T={T:.2f}, Iteration {iter:03d}")

    plt.tight_layout()
    plt.savefig(f"{file_name[:-3]}_sol_and_error_{iter:03d}_{file_name_ending}.png")
    plt.show()
    plt.close()


def plot_Φ(Φ, timegrid, T, file_name_ending, Fourier=False):  # noqa: N802
    n_visu = 16 * 2048
    is_time_close_to_ex = np.isclose(timegrid, T)

    if is_time_close_to_ex.any():
        x_, v_, mu_ = SAMPLER.sample(n_visu)
        x__ = x_.get_components().squeeze().detach().cpu()

        if Fourier:
            E_approx = Φ(x_)
        else:
            phi = Φ.space.evaluate(x_, mu_)
            E = Φ.space.grad(phi, x_)
            E_approx = E.squeeze().detach().cpu().numpy()

        i_ex = np.argmax(is_time_close_to_ex)
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        E_ref = efield_spline[i_ex](x__)
        ax[0].scatter(x__, E_approx, s=1)
        ax[0].scatter(x__, E_ref, s=1, label="exact")
        ax[0].legend()
        ax[1].scatter(x__, E_approx - E_ref, s=1)
        plt.savefig(
            f"{file_name[:-3]}_Electric_field_{i_ex:03d}_{file_name_ending}.png"
        )
        plt.show()
        plt.close()


# %%


def solve_with_neural_sl(
    T: float,
    dt: float,
    sub_steps: int = 1,
    n_RK_sub_steps: int = 1,
    n_collocation_f: int = 96**2,
    n_collocation_Φ_x: int = 256,
    n_collocation_Φ_v: int = 128,
    layer_sizes_f: list = [30, 30, 30],
    layer_sizes_Φ: list = [30, 30],
    net_f=GenericMLP,
    net_Φ=FourierMLP,
    layer_structure_f: list = [30, 3],
    layer_structure_Φ: list = [30, 2],
    recompute_initial_condition: bool = True,
    use_PINN_for_Poisson: bool = True,
    use_adaptive_sampling: bool = False,
    use_rectangle_method_for_Φ: bool = True,
    file_name_ending: str = "",
):
    """
    Solves the Vlasov-Poisson equation with a neural semi-Lagrangian scheme.
    """

    dt = dt / sub_steps  # adjust the time step for the sub-steps

    string = f"SOLVING VLASOV-POISSON UNTIL {T:.2f} WITH {int(T / dt)} STEPS"
    print(f"{'#' * len(string)} \n{string} \n{'#' * len(string)}")

    torch.random.manual_seed(0)

    # create the approximation spaces, based on the chosen MLP
    space_f_n = NNxvSpace(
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

    space_f_ӿ = NNxvSpace(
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

    if use_adaptive_sampling:
        # remplace the default uniform sampler with the non-uniform one
        sampler_f_n = create_non_uniform_sampler(space_f_n)
        space_f_n.integrator = sampler_f_n
        sampler_f_ӿ = create_non_uniform_sampler(space_f_ӿ)
        space_f_ӿ.integrator = sampler_f_ӿ
    else:
        # use the default uniform sampler
        sampler_f_n = SAMPLER
        sampler_f_ӿ = SAMPLER

    # define the mesh to compute the average of f at each iteration

    x_avg = torch.linspace(X_MIN, X_MAX, n_collocation_Φ_x + 1)[:-1]
    v_avg = torch.linspace(V_MIN, V_MAX, n_collocation_Φ_v + 1)[:-1]
    x_avg, v_avg = torch.meshgrid(x_avg, v_avg, indexing="ij")
    x_avg = LabelTensor(x_avg.reshape(-1, 1))
    v_avg = LabelTensor(v_avg.reshape(-1, 1))
    mu_avg = LabelTensor(torch.zeros((x_avg.shape[0], 0)))
    mesh_avg = (x_avg, v_avg, mu_avg)

    # create the spaces for the potential

    if use_rectangle_method_for_Φ:
        domain_x_Φ = Cuboid([(X_MIN, X_MAX)], is_main_domain=True)
        x_sampler_Φ = RectangleMethod(domain_x_Φ)
    else:
        domain_x_Φ = DOMAIN_X
        x_sampler_Φ = X_SAMPLER

    def post_processing(inputs, x, mu):
        x1 = x.get_components()
        phi = 4 * (X_MAX - x1) * (x1 - X_MIN) / (X_MAX - X_MIN) ** 2
        return inputs * phi

    def functional_post_processing(func, x, mu, theta):
        phi = 4 * (X_MAX - x[0]) * (x[0] - X_MIN) / (X_MAX - X_MIN) ** 2
        return func(x, mu, theta) * phi

    sampler_Φ = TensorizedSampler([x_sampler_Φ, MU_SAMPLER])

    space_Φ_n = NNxSpace(
        1,
        0,
        net_Φ,
        domain_x_Φ,
        sampler_Φ,
        layer_sizes=layer_sizes_Φ,
        layer_structure=layer_structure_Φ,
        activation_type="sine",
        post_processing=post_processing,
        nb_features=15,
        mean=0,
        std=1 / 2.5,
    )
    pde_Φ_n = LaplacianFromDistributionFunction(
        space_Φ_n, space_f_n, n_collocation_v=n_collocation_Φ_v, f_average=None
    )
    pinn_Φ_n = NaturalGradientPinnsElliptic(
        pde_Φ_n,
        bc_type="strong",
        functional_post_processing=functional_post_processing,
    )

    space_Φ_ӿ = NNxSpace(
        1,
        0,
        net_Φ,
        domain_x_Φ,
        sampler_Φ,
        layer_sizes=layer_sizes_Φ,
        layer_structure=layer_structure_Φ,
        activation_type="sine",
        post_processing=post_processing,
        nb_features=15,
        mean=0,
        std=1 / 2.5,
    )
    pde_Φ_ӿ = LaplacianFromDistributionFunction(
        space_Φ_ӿ, space_f_ӿ, n_collocation_v=n_collocation_Φ_v, f_average=None
    )
    pinn_Φ_ӿ = NaturalGradientPinnsElliptic(
        pde_Φ_ӿ,
        bc_type="strong",
        functional_post_processing=functional_post_processing,
    )

    # define the function computing the electric field

    def E_n(t, x, mu):  # noqa: N802
        """Computes the electric field at time t and position x using a piece-wise constant approximation in time"""
        Φ_n = pinn_Φ_n.pde.space.evaluate(x, mu).w
        return pinn_Φ_n.pde.space.grad(Φ_n, x)

    def E_nph(t, x, mu):  # noqa: N802
        """Computes the electric field at time t and position x using a piece-wise constant approximation in time"""
        Φ_n = pinn_Φ_n.pde.space.evaluate(x, mu).w
        E_n = pinn_Φ_n.pde.space.grad(Φ_n, x)
        Φ_ӿ = pinn_Φ_ӿ.pde.space.evaluate(x, mu).w
        E_ӿ = pinn_Φ_ӿ.pde.space.grad(Φ_ӿ, x)
        return (E_n + E_ӿ) / 2

    def E_n_spline(t, x, mu):  # noqa: N802
        """Computes the electric field at time t and position x using a piece-wise constant approximation in time"""
        x_ = x.get_components().squeeze().detach().cpu()
        interp = e_Fourier_n(x_)
        return torch.tensor(interp).unsqueeze(1)

    def E_nph_spline(t, x, mu):  # noqa: N802
        """Computes the electric field at time t and position x using a piece-wise constant approximation in time"""
        x_ = x.get_components().squeeze().detach().cpu()
        interp = torch.tensor(e_Fourier_n(x_)).unsqueeze(1)
        interp_ӿ = torch.tensor(e_Fourier_ӿ(x_)).unsqueeze(1)
        return (interp + interp_ӿ) / 2

    # create the Vlasov-Poisson PDE

    electric_field_n = E_n if use_PINN_for_Poisson else E_n_spline
    electric_field_nph = E_nph if use_PINN_for_Poisson else E_nph_spline

    pde_f_n = Vlasov(
        space_f_n,
        initial_condition=initial_condition,
        electric_field=electric_field_nph,
    )

    pde_f_ӿ = Vlasov(
        space_f_ӿ,
        initial_condition=initial_condition,
        electric_field=electric_field_n,
    )

    # create the characteristic curve solvers
    characteristic_n = Characteristic(pde_f_n, periodic=True)
    characteristic_ӿ = Characteristic(pde_f_ӿ, periodic=True)

    # create the projector onto the approximation space
    # when the projection is applied, rhs will be projected onto the approximation space
    # rhs will be modified through the iterations of the neural SL method
    projector_n = NaturalGradientProjector(space_f_n, rhs=initial_condition)
    projector_ӿ = NaturalGradientProjector(space_f_ӿ, rhs=initial_condition)

    # create the neural semi-Lagrangian scheme
    scheme_n = NeuralSemiLagrangian(characteristic_n, projector_n)
    scheme_ӿ = NeuralSemiLagrangian(characteristic_ӿ, projector_ӿ)

    if recompute_initial_condition:
        # initialize the SL scheme
        scheme_n.initialization(epochs=500, n_collocation=n_collocation_f, verbose=True)
        # save the initial projector to a file
        scheme_n.projector.save(f"data/BOT_initial_{file_name_ending}")

    # load the initial projector with the best weights
    scheme_n.projector.load(f"data/BOT_initial_{file_name_ending}")
    scheme_ӿ.projector.load(f"data/BOT_initial_{file_name_ending}")

    def update_E_n(T, max_epochs, loss_target, plot=False):  # noqa: N802
        integral = scheme_n.pde.space.evaluate(*mesh_avg).w.mean().item()
        pinn_Φ_n.pde.f_average = (V_MAX - V_MIN) * integral

        pinn_Φ_n.solve(
            max_epochs=max_epochs,
            n_collocation=n_collocation_Φ_x,
            loss_target=loss_target,
            verbose=True,
        )

        pinn_Φ_n.save(f"data/BOT_efield_{i}_{file_name_ending}")

        if plot:
            plot_Φ(pinn_Φ_n, timegrid, T, file_name_ending, Fourier=False)

    def update_E_n_Fourier(T, plot=False):  # noqa: N802
        e_Fourier = compute_E_with_fourier(space_f_n)

        if plot:
            plot_Φ(e_Fourier, timegrid, T, file_name_ending, Fourier=True)

        return e_Fourier

    def update_E_ӿ(T, max_epochs, loss_target, plot=False):  # noqa: N802
        integral = scheme_ӿ.pde.space.evaluate(*mesh_avg).w.mean().item()
        pinn_Φ_ӿ.pde.f_average = (V_MAX - V_MIN) * integral

        pinn_Φ_ӿ.solve(
            max_epochs=max_epochs,
            n_collocation=n_collocation_Φ_x,
            loss_target=loss_target,
            verbose=True,
        )

        pinn_Φ_ӿ.save(f"data/BOT_efield_{i}_{file_name_ending}")

        if plot:
            plot_Φ(pinn_Φ_ӿ, timegrid, T, file_name_ending, Fourier=False)

    def update_E_ӿ_fourier(T, plot=False):  # noqa: N802
        e_Fourier = compute_E_with_fourier(space_f_ӿ)

        if plot:
            plot_Φ(e_Fourier, timegrid, T, file_name_ending, Fourier=True)

        return e_Fourier

    i = 0
    T_ = 0

    while T_ < T:
        print(f"## STARTING  ITERATION {i} ##")

        max_epochs_f = 100
        max_epochs_Φ = 50 if i > 0 else 350

        loss_target_f = 5e-12
        loss_target_Φ = 1e-12 if i > 0 else 1e-13

        print("## 1. SOLVING POISSON")

        if use_PINN_for_Poisson:
            update_E_n(T_, max_epochs_Φ, loss_target_Φ)
        else:
            e_Fourier_n = update_E_n_Fourier(T_)

        scheme_n.initial_time = T_
        scheme_ӿ.initial_time = T_
        T_ = scheme_n.initial_time + dt
        if scheme_n.initial_time + dt >= T:
            T_ = T

        print(f"## 2. SOLVING VLASOV from {scheme_ӿ.initial_time:.3e} to {T_:.3e}")

        scheme_ӿ.solve(
            dt=dt,
            final_time=T_,
            max_epochs=max_epochs_f,
            loss_target=loss_target_f,
            n_collocation=n_collocation_f,
            n_sub_steps=n_RK_sub_steps,
            verbose=True,
        )

        print("## 3. SOLVING POISSON")

        if use_PINN_for_Poisson:
            update_E_ӿ(T_, max_epochs_Φ, loss_target_Φ, plot=False)
        else:
            e_Fourier_ӿ = update_E_ӿ_fourier(T_, plot=False)

        print(f"## 4. SOLVING VLASOV from {scheme_n.initial_time:.3e} to {T_:.3e}")

        scheme_n.solve(
            dt=dt,
            final_time=T_,
            max_epochs=max_epochs_f,
            loss_target=loss_target_f,
            n_collocation=n_collocation_f,
            n_sub_steps=n_RK_sub_steps,
            verbose=True,
        )

        print(f"##  END OF   ITERATION {i} ##")

        i += 1

        is_time_close_to_ex = np.isclose(timegrid, T_)

        if is_time_close_to_ex.any():
            i_plot = np.argmax(is_time_close_to_ex)
            plot(space_f_n.evaluate, SAMPLER, T_, i_plot, file_name_ending)

        scheme_n.projector.save(f"data/BOT_{i}_{file_name_ending}")
        scheme_ӿ.projector.load(f"data/BOT_{i}_{file_name_ending}")

    # save the final projectors to a file
    pinn_Φ_n.save(f"data/BOT_efield_final_{file_name_ending}")
    scheme_n.projector.save(f"data/BOT_final_{file_name_ending}")

    return scheme_n, pinn_Φ_n


# %%

if __name__ == "__main__":
    scheme, pinn = solve_with_neural_sl(
        T=T,
        dt=dt,
        sub_steps=4,  # number of sub-steps per dt (i.e., number of Vlasov-Poisson steps per dt)
        n_RK_sub_steps=1,  # in one Vlasov step, number of sub-steps per RK step in the characteristic solver
        n_collocation_f=112**2,
        n_collocation_Φ_x=768 - 1,
        n_collocation_Φ_v=196 - 1,
        # net_f=FourierMLP,
        # net_f=GenericResNet,
        net_f=PeriodicResNet,
        layer_sizes_f=[30] * 3,
        layer_structure_f=[30, 9, [1, 3], [4, 6], [7, 9]],
        # net_Φ=FourierMLP,
        # net_Φ=PeriodicMLP,
        net_Φ=GenericResNet,
        # net_Φ=PeriodicResNet,
        layer_sizes_Φ=[30] * 3,
        layer_structure_Φ=[20, 6, [1, 3], [4, 6]],
        recompute_initial_condition=True,
        use_PINN_for_Poisson=True,
        use_adaptive_sampling=True,
        file_name_ending="resnet_adap_order2_nt_200_T_40",
    )

# %%

if __name__ == "__main__" and False:
    # plots

    space = scheme.pde.space
    sampler = space.integrator
    n_samples = 100_000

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
        # sol_exact = f_of_nt(x_flat, v_flat, mu, -1).reshape(nx, nv)
        sol_exact = f_of_nt(x_flat, v_flat, mu, 49).reshape(nx, nv)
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
        plt.savefig(f"data/error_[{b_x}]_[{b_v}].png")
        plt.show()
        plt.close()


# %%
