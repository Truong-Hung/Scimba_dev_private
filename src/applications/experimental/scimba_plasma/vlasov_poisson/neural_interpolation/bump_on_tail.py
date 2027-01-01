# %%

import h5py
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

from scimba_torch import PI
from scimba_torch.approximation_space.collocation_projector import (
    NaturalGradientProjector,
)
from scimba_torch.approximation_space.nn_space import NNxvSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.features import FourierMLP
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.temporal_pde.neural_semilagrangian import (
    Characteristic,
    NeuralSemiLagrangian,
)
from scimba_torch.physical_models.kinetic_pde.vlasov import Vlasov
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor

torch.set_default_dtype(torch.float64)

SQRT_2_PI = (2 * PI) ** 0.5

DOMAIN_X = Segment1D((0, 10 * PI), is_main_domain=True)
X_SAMPLER = DomainSampler(DOMAIN_X)

DOMAIN_V = Segment1D((-9, 9), is_main_domain=True)
V_SAMPLER = DomainSampler(DOMAIN_V)

DOMAIN_MU = []
MU_SAMPLER = UniformParametricSampler(DOMAIN_MU)

SAMPLER = TensorizedSampler([X_SAMPLER, V_SAMPLER, MU_SAMPLER])

# file_name = "data/BOT_eps0.03_t20.0_Nx512_Nv256.h5"
# file_name = "data/BOT_eps0.03_t30.0_Nx1024_Nv512.h5"
file_name = "data/BOT_eps0.03_t40.0_Nx1024_Nv512.h5"

data = h5py.File(f"../classical_sl/{file_name}", "r")

if file_name == "data/BOT_eps0.03_t40.0_Nx1024_Nv512.h5":
    f_final = data["fdistribu_period"][()]
else:
    f_final = data["fdistribu_period"][()][-1]

x_final = data["xgrid_period"][()]
v_final = data["vgrid_period"][()]

# create a spline interpolator for the distribution function
f_spline = RegularGridInterpolator(
    (x_final, v_final), f_final, method="cubic", bounds_error=False, fill_value=None
)


def initial_condition(x, v, mu):
    # evaluate the spline interpolator at the input collocation points (x, v, mu)
    x_ = x.get_components().squeeze().detach().cpu().numpy()
    v_ = v.get_components().squeeze().detach().cpu().numpy()
    pts = np.stack((x_, v_), axis=1)
    interp = f_spline(pts)
    return torch.tensor(interp).unsqueeze(1)


def electric_field(t, x, mu):
    x_ = x.get_components()
    return torch.sin(x_)


# %%


class NonUniformSampler(TensorizedSampler):
    """Non-uniform sampler: samples points mostly around the zeroes of a given function f.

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
        """Samples `n` points.

        Note: four parameters are available in the sampler:
            - the three sigmas which control how much the points are concentrated around the zeroes
            - the proportion of uniform points in the sample (unif_proportion).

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


# %%


def solve_with_neural_sl(
    T: float,
    dt: float,
    N_c: int = 10_000,
    layer_sizes: list = [30, 30, 30],
    use_Fourier: bool = False,
):
    """Solves the Vlasov-Poisson equation with a neural semi-Lagrangian scheme."""
    torch.random.manual_seed(0)

    mlp = FourierMLP if use_Fourier else GenericMLP

    # create the approximation space, based on the chosen MLP
    space = NNxvSpace(
        1,
        0,
        mlp,
        DOMAIN_X,
        DOMAIN_V,
        SAMPLER,
        layer_sizes=layer_sizes,
        activation_type="sine",
        nb_features=15,
        mean=0,
        std=5,
    )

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

    # remplace the default uniform sampler with the non-uniform one
    sampler = NonUniformSampler(grad_for_sample, [X_SAMPLER, V_SAMPLER, MU_SAMPLER])
    space.integrator = sampler

    # create the Vlasov-Poisson PDE
    pde = Vlasov(
        space,
        initial_condition=initial_condition,
        electric_field=electric_field,
    )

    # create the characteristic curve solver
    characteristic = Characteristic(pde, periodic=True)

    # create the projector onto the approximation space
    # when the projection is applied, rhs will be projected onto the approximation space
    # rhs will be modified through the iterations of the neural SL method
    projector = NaturalGradientProjector(space, rhs=initial_condition)

    # create the neural semi-Lagrangian scheme
    scheme = NeuralSemiLagrangian(characteristic, projector)

    # initialize the SL scheme
    scheme.initialization(epochs=250, n_collocation=N_c, verbose=True)
    # save the initial projector to a file
    scheme.projector.save("data/ini")

    # load the initial projector with the best weights
    scheme.projector.load("data/ini")
    # solve the PDE with the neural SL scheme
    scheme.solve(dt=dt, final_time=T, epochs=100, n_collocation=N_c, verbose=True)

    return scheme


# %%

if __name__ == "__main__":
    scheme = solve_with_neural_sl(
        T=0.0,  # solve until final time 0, just to test the initialization
        dt=0.0,
        N_c=128**2,
        layer_sizes=[30] * 3,
    )

# %%

if __name__ == "__main__":
    # plots
    import matplotlib.pyplot as plt

    space = scheme.pde.space
    sampler = space.integrator
    n_samples = 100_000

    for bounds in [  # plots different zooms
        ((0, 10 * PI), (-9, 9)),
        ((0, 5), (2, 5)),
        ((25, 10 * PI), (2, 4)),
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
        sol_exact = initial_condition(x_flat, v_flat, mu).reshape(nx, nv)
        res = space.evaluate(x_flat, v_flat, mu).w.reshape(nx, nv)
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

        vmin, vmax = np.min(sol_exact), np.max(sol_exact)

        cf0 = axes[0].contourf(
            X, V, res, levels=200, cmap="turbo", vmin=vmin, vmax=vmax
        )
        fig.colorbar(cf0, ax=axes[0])
        axes[0].set_title("Approximation")
        axes[0].contour(
            cf0,
            levels=cf0.levels[::n_drawn_contours],
            colors="w",
            alpha=0.5,
            linewidths=0.8,
        )

        cf1 = axes[1].contourf(
            X, V, sol_exact, levels=200, cmap="turbo", vmin=vmin, vmax=vmax
        )
        fig.colorbar(cf1, ax=axes[1])
        axes[1].set_title("Exact Solution")
        axes[1].contour(
            cf1,
            levels=cf1.levels[::n_drawn_contours],
            colors="w",
            alpha=0.5,
            linewidths=0.8,
        )

        cf2 = axes[2].contourf(
            X, V, error, levels=200, cmap="turbo", vmin=vmin, vmax=vmax
        )
        fig.colorbar(cf2, ax=axes[2])
        axes[2].set_title(f"Error (L2: {L2_error:.2e})")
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


# %%
