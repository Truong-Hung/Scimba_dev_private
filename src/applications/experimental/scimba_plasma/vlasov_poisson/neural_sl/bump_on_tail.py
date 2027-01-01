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

# file_name = "data/BOT_eps0.03_t20.0_Nx128_Nv64.h5"
# file_name = "data/BOT_eps0.03_t20.0_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_Nx256_Nv128.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_Nx512_Nv256.h5"
file_name = "data/BOT_1_eps0.03_t20.0_Nx1024_Nv512.h5"
# file_name = "data/BOT_1_eps0.03_t20.0_ntime5001_Nx2048_Nv1024.h5"  # about 100 minutes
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
        unif_proportion = 0.1
        n_non_unif = int((1 - unif_proportion) / 3 * n)

        x_1, v_1, mu_1 = self.sample_around_zeroes(n, sigma=1)

        if x_1.shape[0] >= n_non_unif:
            x_1, v_1, mu_1 = x_1[:n_non_unif], v_1[:n_non_unif], mu_1[:n_non_unif]

        x_2, v_2, mu_2 = self.sample_around_zeroes(n, sigma=100)
        x_2 = x_1.concatenate(x_2, dim=0)
        v_2 = v_1.concatenate(v_2, dim=0)
        mu_2 = mu_1.concatenate(mu_2, dim=0)

        if x_2.shape[0] >= 2 * n_non_unif:
            x_2, v_2, mu_2 = (
                x_2[: 2 * n_non_unif],
                v_2[: 2 * n_non_unif],
                mu_2[: 2 * n_non_unif],
            )

        x_3, v_3, mu_3 = self.sample_around_zeroes(n, sigma=1000)
        x_3 = x_2.concatenate(x_3, dim=0)
        v_3 = v_2.concatenate(v_3, dim=0)
        mu_3 = mu_2.concatenate(mu_3, dim=0)

        if x_3.shape[0] >= 3 * n_non_unif:
            x_3, v_3, mu_3 = (
                x_3[: 3 * n_non_unif],
                v_3[: 3 * n_non_unif],
                mu_3[: 3 * n_non_unif],
            )

        remaining = n - x_3.shape[0]
        x_unif, v_unif, mu_unif = self.uniform_sampler(remaining)

        x = x_3.concatenate(x_unif, dim=0)
        v = v_3.concatenate(v_unif, dim=0)
        mu = mu_3.concatenate(mu_unif, dim=0)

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


def plot(evaluate, sampler, T, iter, n_samples=100_000):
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
    plt.savefig(
        f"{file_name[:-3]}_sol_and_error_{iter:03d}_periodic_f_resnet_E_resnet_lower_dt_lower_colloc.png"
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
):
    """
    Solves the Vlasov-Poisson equation with a neural semi-Lagrangian scheme .
    """

    dt = dt / sub_steps  # adjust the time step for the sub-steps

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

    if use_adaptive_sampling:
        # remplace the default uniform sampler with the non-uniform one
        sampler_f = create_non_uniform_sampler(space_f)
        space_f.integrator = sampler_f
    else:
        # use the default uniform sampler
        sampler_f = SAMPLER

    # define the mesh to compute the average of f at each iteration

    x_avg = torch.linspace(X_MIN, X_MAX, n_collocation_Φ_x + 1)[:-1]
    v_avg = torch.linspace(V_MIN, V_MAX, n_collocation_Φ_v + 1)[:-1]
    x_avg, v_avg = torch.meshgrid(x_avg, v_avg, indexing="ij")
    x_avg = LabelTensor(x_avg.reshape(-1, 1))
    v_avg = LabelTensor(v_avg.reshape(-1, 1))
    mu_avg = LabelTensor(torch.zeros((x_avg.shape[0], 0)))
    mesh_avg = (x_avg, v_avg, mu_avg)

    # create the space for the potential

    if use_rectangle_method_for_Φ:
        domain_x_Φ = Cuboid([(X_MIN, X_MAX)], is_main_domain=True)
        x_sampler_Φ = RectangleMethod(domain_x_Φ)
    else:
        domain_x_Φ = DOMAIN_X
        x_sampler_Φ = X_SAMPLER

    sampler_Φ = TensorizedSampler([x_sampler_Φ, MU_SAMPLER])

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
    pde_Φ = LaplacianFromDistributionFunction(
        space_Φ, space_f, n_collocation_v=n_collocation_Φ_v, f_average=None
    )
    pinn_Φ = NaturalGradientPinnsElliptic(
        pde_Φ,
        bc_type="strong",
        functional_post_processing=functional_post_processing,
    )

    # define the function computing the electric field

    def electric_field(t, x, mu):
        """Computes the electric field at time t and position x using a piece-wise constant approximation in time"""
        Φ = pinn_Φ.pde.space.evaluate(x, mu).w
        return pinn_Φ.pde.space.grad(Φ, x)

    def electric_field_spline(t, x, mu):
        """Computes the electric field at time t and position x using a piece-wise constant approximation in time"""
        x_ = x.get_components().squeeze().detach().cpu()
        interp = e_Fourier(x_)
        return torch.tensor(interp).unsqueeze(1)

    # create the Vlasov-Poisson PDE

    if use_PINN_for_Poisson:
        pde_f = Vlasov(
            space_f,
            initial_condition=initial_condition,
            electric_field=electric_field,
        )

    else:
        pde_f = Vlasov(
            space_f,
            initial_condition=initial_condition,
            electric_field=electric_field_spline,
        )

    # create the characteristic curve solver
    characteristic = Characteristic(pde_f, periodic=True)

    # create the projector onto the approximation space
    # when the projection is applied, rhs will be projected onto the approximation space
    # rhs will be modified through the iterations of the neural SL method
    projector = NaturalGradientProjector(space_f, rhs=initial_condition)

    # create the neural semi-Lagrangian scheme
    scheme = NeuralSemiLagrangian(characteristic, projector)

    if recompute_initial_condition:
        # initialize the SL scheme
        scheme.initialization(epochs=500, n_collocation=n_collocation_f, verbose=True)
        # save the initial projector to a file
        scheme.projector.save(
            "data/bump_on_tail_initial_periodic_f_resnet_E_resnet_lower_dt_lower_colloc"
        )

    # load the initial projector with the best weights
    scheme.projector.load(
        "data/bump_on_tail_initial_periodic_f_resnet_E_resnet_lower_dt_lower_colloc"
    )

    def update_electric_field(scheme, T, n_collocation, max_epochs, loss_target):
        f_average = (V_MAX - V_MIN) * space_f.evaluate(*mesh_avg).w.mean().item()
        pinn_Φ.pde.f_average = f_average

        pinn_Φ.solve(
            max_epochs=max_epochs,
            n_collocation=n_collocation,
            loss_target=loss_target,
            verbose=True,
        )

        pinn_Φ.save(
            f"data/bump_on_tail_efield_{i}_periodic_f_resnet_E_resnet_lower_dt_lower_colloc"
        )

        is_time_close_to_ex = np.isclose(timegrid, T)

        if is_time_close_to_ex.any():
            x_, v_, mu_ = SAMPLER.sample(16 * 2048)
            x__ = x_.get_components().squeeze().detach().cpu()

            phi = pinn_Φ.space.evaluate(x_, mu_)
            E = pinn_Φ.space.grad(phi, x_)

            i_ex = np.argmax(is_time_close_to_ex)
            fig, ax = plt.subplots(1, 2, figsize=(10, 5))
            E_approx = E.squeeze().detach().cpu().numpy()
            E_ref = efield_spline[i_ex](x__)
            ax[0].scatter(x__, E_approx, s=1)
            ax[0].scatter(x__, E_ref, s=1, label="exact")
            ax[0].legend()
            ax[1].scatter(x__, E_approx - E_ref, s=1)
            plt.savefig(
                f"{file_name[:-3]}_Electric_field_{i_ex:03d}_periodic_f_resnet_E_resnet_lower_dt_lower_colloc.png"
            )
            plt.show()
            plt.close()

        return pinn_Φ

    def update_electric_field_fourier(space_f, T):
        e_Fourier = compute_E_with_fourier(space_f)

        is_time_close_to_ex = np.isclose(timegrid, T)

        if is_time_close_to_ex.any():
            x, _, _ = SAMPLER.sample(2048)
            x_ = x.get_components().squeeze().detach().cpu()

            i_ex = np.argmax(is_time_close_to_ex)
            fig, ax = plt.subplots(1, 2, figsize=(10, 5))
            E_approx = e_Fourier(x_)
            E_ref = efield_spline[i_ex](x_)
            ax[0].scatter(x_, E_approx, s=1)
            ax[0].scatter(x_, E_ref, s=1, label="exact")
            ax[0].legend()
            ax[1].scatter(x_, E_approx - E_ref, s=1)
            plt.savefig(
                f"{file_name[:-3]}_Electric_field_{i_ex:03d}_periodic_f_resnet_E_resnet_lower_dt_lower_colloc.png"
            )
            plt.show()
            plt.close()

        return e_Fourier

    i = 0
    T_ = 0

    # lower dt if the loss goes above this threshold (in log10 scale)
    log_loss_refine_dt = -1

    while T_ < T:
        print(f"## STARTING  ITERATION {i} ##")

        max_epochs_f = 100
        max_epochs_Φ = 50 if i > 0 else 350

        loss_target_f = 5e-12  # if i < 200 else 2e-9
        loss_target_Φ = 1e-12 if i > 0 else 1e-13

        print("## SOLVING POISSON")

        if use_PINN_for_Poisson:
            pinn_Φ = update_electric_field(
                scheme, T_, n_collocation_Φ_x, max_epochs_Φ, loss_target_Φ
            )

        else:
            e_Fourier = update_electric_field_fourier(space_f, T_)

        scheme.initial_time = T_
        T_ = scheme.initial_time + dt
        if scheme.initial_time + dt >= T:
            T_ = T

        print(f"## SOLVING VLASOV from {scheme.initial_time:.3e} to {T_:.3e}")

        scheme.solve(
            dt=dt,
            final_time=T_,
            max_epochs=max_epochs_f,
            loss_target=loss_target_f,
            n_collocation=n_collocation_f,
            n_sub_steps=n_RK_sub_steps,
            verbose=True,
        )

        latest_loss = scheme.projector.best_loss
        log_loss = torch.log10(torch.tensor([latest_loss])).item()
        if log_loss > log_loss_refine_dt:
            print(f"## LOSS {latest_loss:.2e} is too high! ##")
            print(f"above loss threshold of 10^{log_loss_refine_dt}")
            print(f"refining dt from {dt:.3e} to {dt / 2:.3e}##")
            dt = dt / 2
            print(f"setting new loss threshold to 10^{log_loss_refine_dt}")
            log_loss_refine_dt += 1

        print(f"##  END OF   ITERATION {i} ##")

        i += 1

        is_time_close_to_ex = np.isclose(timegrid, T_)

        if is_time_close_to_ex.any():
            i_plot = np.argmax(is_time_close_to_ex)
            plot(space_f.evaluate, sampler_f, T_, i_plot)

        scheme.projector.save(
            f"data/bump_on_tail_{i}_periodic_f_resnet_E_resnet_lower_dt_lower_colloc"
        )

    # save the final projectors to a file
    pinn_Φ.save(
        "data/bump_on_tail_efield_final_periodic_f_resnet_E_resnet_lower_dt_lower_colloc"
    )
    scheme.projector.save(
        "data/bump_on_tail_final_periodic_f_resnet_E_resnet_lower_dt_lower_colloc"
    )

    return scheme, pinn_Φ


# %%

if __name__ == "__main__":
    scheme, pinn = solve_with_neural_sl(
        T=T,
        dt=dt,
        sub_steps=20,  # number of sub-steps per dt (i.e., number of Vlasov-Poisson steps per dt)
        n_RK_sub_steps=1,  # in one Vlasov step, number of sub-steps per RK step in the characteristic solver
        n_collocation_f=96**2,
        n_collocation_Φ_x=512 - 1,
        n_collocation_Φ_v=128 - 1,
        # net_f=FourierMLP,
        # net_f=GenericResNet,
        net_f=PeriodicResNet,
        layer_sizes_f=[30] * 3,
        layer_structure_f=[30, 6, [1, 3], [4, 6]],
        # net_Φ=FourierMLP,
        # net_Φ=PeriodicMLP,
        net_Φ=GenericResNet,
        # net_Φ=PeriodicResNet,
        layer_sizes_Φ=[30] * 3,
        layer_structure_Φ=[20, 6, [1, 3], [4, 6]],
        recompute_initial_condition=True,
        use_PINN_for_Poisson=True,
        use_adaptive_sampling=False,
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
        plt.savefig(
            f"data/error_[{b_x}]_[{b_v}]_periodic_f_resnet_E_resnet_lower_dt_lower_colloc.png"
        )
        plt.show()
        plt.close()


# %%
