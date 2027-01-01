r"""Linear elasticity, learned bases: 100 functions trained through the solve.

.. math::

    -\operatorname{div} \sigma(u) = 0 \text{ in } (0, L) \times (-D/2, D/2),
    \qquad \sigma(u) = 2 \mu \varepsilon(u) + \lambda \operatorname{tr}
    \varepsilon(u) I,

the Timoshenko-Goodier cantilever of ``linear_elasticity_cantilever_kernel.py``
(clamped west end, parabolic shear on the east end, free long faces, plane
stress), with four bases of only 100 functions each whose parameters are
learned:

- Gaussian kernels: centres and width;
- global random features ``tanh(w . (x - x_j) / s + b)``: ``w``, ``b``,
  centres;
- random features with a partition of unity: ``w``, ``b``. Two patches
  (``x = 0`` and ``x = L``) of 50 features: at 100 functions, 3 patches of 33
  or 5 of 20 are too poor locally, the fixed basis gives 1.0 (4e-2 with 2);
- ``DeepBasis``: one MLP with 100 outputs.

Two levels. Inside, for given basis parameters ``theta``, the coefficients
come from the linear collocation solve (``EllipticCollocationScheme``, one
point set per side, ``LinearLeastSquares``) on fixed points. Outside, a
``Projector`` minimises the PINN loss of the same strong form
(``LinearElasticityND`` with ``model_type="x_dofsl"``) on points drawn anew
at every epoch; the gradient in ``theta`` goes through the solve by its
implicit adjoint (``CollocationEllipticApproximationSpace``). The error of
each basis before training (``theta`` as drawn) is printed beside the error
after.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.basis.random_network_basis import (
    DeepBasis,
    RandomFeaturePOUBasis,
    RandomFeaturesBasis,
)
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    LinearLeastSquares,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.collocation_approximation_spaces import (  # noqa: E501
    CollocationEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    lame_parameters,
)
from scimba_jax.physical_models.elliptic_pde.linear_elasticity import (
    LinearElasticityND,
)

xp = scimba.xp
DIM = 2
LENGTH, DEPTH = 8.0, 1.0
YOUNG, POISSON = 1.0e3, 0.3
LOAD = 1.0  # resultant of the end shear, upwards
INERTIA = DEPTH**3 / 12.0
MU, LAM = lame_parameters(YOUNG, POISSON, plane_stress=True)
N_BASIS = 100
N_INTERIOR = 400  # inner solve, fixed points
N_SIDES = {"west": 20, "east": 20, "north": 80, "south": 80}
N_EPOCHS = 100


# %% The exact solution and its stress (by autodiff), as in the FEM example.
def u_exact(x):
    """Timoshenko-Goodier cantilever, plane stress, end shear ``P`` upwards."""
    X, Y = x[0], x[1]
    scale = LOAD / (6.0 * YOUNG * INERTIA)
    u_x = (
        -scale
        * Y
        * ((6.0 * LENGTH - 3.0 * X) * X + (2.0 + POISSON) * (Y * Y - DEPTH**2 / 4.0))
    )
    u_y = scale * (
        3.0 * POISSON * Y * Y * (LENGTH - X)
        + (4.0 + 5.0 * POISSON) * DEPTH**2 * X / 4.0
        + (3.0 * LENGTH - X) * X * X
    )
    return xp.array([u_x, u_y])


def sigma_exact(x):
    jac = scimba.jacfwd(u_exact)(x)
    eps = 0.5 * (jac + jac.T)
    return 2.0 * MU * eps + LAM * xp.trace(eps) * xp.eye(DIM)


# %% Domain with named sides, model, points.
beam = Square2D([(0.0, LENGTH), (-DEPTH / 2, DEPTH / 2)], is_main_domain=True)
beam.set_boundaries_dict({side: [side] for side in N_SIDES})


def elasticity(model_type):
    """The cantilever model; ``"x_dofsl"`` for the outer PINN loss."""
    return LinearElasticityND(
        beam,
        dim=DIM,
        mu=MU,
        lam=LAM,
        displacement={"west": lambda x, n, *mu: u_exact(x)},
        traction={
            "east": lambda x, n, *mu: sigma_exact(x) @ n,
            "north": None,
            "south": None,
        },
        model_type=model_type,
    )


# Every block is a displacement: equation and tractions divided by mu.
inverse_mu2 = [1.0 / MU**2] * DIM
WEIGHTS = {
    "interior": inverse_mu2,
    "west": [1.0] * DIM,
    **{side: inverse_mu2 for side in ("east", "north", "south")},
}

sampler = TensorizedSampler([DomainSampler(beam)], bc=True)
key, samples = sampler.sample(scimba.random.key(0), N_INTERIOR, N_SIDES)
interior = samples["interior"][0]
sides = {side: samples[side][0] for side in N_SIDES}
normals = {side: samples[side][1] for side in N_SIDES}


# %% The four learnable bases, 100 functions each.
N_PATCHES = 2  # on x = 0 and x = L, covering the beam (see the POU example)
step = LENGTH / (N_PATCHES - 1)
bases = {
    "Gaussian kernels": KernelBasis(
        dim=DIM,
        output_dim=DIM,
        kernel_function=GaussianKernel(sigma=0.8, learnable_sigma=True),
        centers=interior[:N_BASIS],
        learnable_center_bool=True,
        learnable_kernel_bool=True,
        basis_type="field",
    ),
    "random features": RandomFeaturesBasis(
        dim=DIM,
        output_dim=DIM,
        centers=interior[:N_BASIS],
        scale=2.0,
        learnable_center_bool=True,
        learnable_features_bool=True,
        basis_type="field",
    ),
    "random features, POU": RandomFeaturePOUBasis(
        dim=DIM,
        output_dim=DIM,
        centers=xp.asarray(
            np.stack([step * np.arange(N_PATCHES), np.zeros(N_PATCHES)], -1)
        ),
        radii=xp.asarray([step / 2, DEPTH / 2 / 0.75]),
        n_features_per_patch=N_BASIS // N_PATCHES,
        learnable_features_bool=True,
        basis_type="field",
    ),
    "DeepBasis": DeepBasis(
        dim=DIM, output_dim=DIM, n_basis=N_BASIS, hidden_sizes=[32], basis_type="field"
    ),
}


# %% Inner solve, outer PINN loss, error before and after.
gx, gy = np.meshgrid(
    np.linspace(0.0, LENGTH, 161), np.linspace(-DEPTH / 2, DEPTH / 2, 21)
)
grid = xp.asarray(np.stack([gx.ravel(), gy.ravel()], -1))
u_ref = np.asarray(scimba.vmap(u_exact)(grid))


def displacement(scheme):
    """The collocated displacement on the plotting grid."""
    solved = EllipticCollocationScheme.solve(scheme, solver=LinearLeastSquares())
    u_h = scimba.vmap(solved.variables.evaluate)(grid)
    return np.asarray(u_h).reshape(-1, DIM)


def relative_error(u_h):
    return np.linalg.norm(u_h - u_ref) / np.linalg.norm(u_ref)


outer = elasticity("x_dofsl")
results = {}
for name, basis in bases.items():
    scheme = EllipticCollocationScheme(
        pde=elasticity("x"),
        variables=CollocationVariables(basis=basis, nb_variables=DIM),
        collocation_points=interior,
        bc_collocation_points=sides,
        bc_normals=normals,
        weights=WEIGHTS,
    )
    error_0 = relative_error(displacement(scheme))
    space = CollocationEllipticApproximationSpace(
        dims={"x": DIM, "dofsl": 1},
        list_assemblers=[scheme],
        newton_kwargs={"solver": LinearLeastSquares()},
    )
    pinn = Projector(outer, space, sampler, weights=WEIGHTS)
    start = time.perf_counter()
    key, pinn = pinn.project(key, space, N_EPOCHS, N_INTERIOR, N_SIDES)
    seconds = time.perf_counter() - start
    u_h = displacement(pinn.space.assemblers[0])
    results[name] = (
        u_h,
        np.asarray(pinn.losses.losses_history["total"]).reshape(-1),
    )
    print(
        f"{name:22s} error {error_0:.2e} -> {relative_error(u_h):.2e} "
        f"({N_EPOCHS} epochs, {seconds:.0f} s)"
    )


# %% Error maps after training, loss histories.
fig, axes = plt.subplot_mosaic(
    [["a", "b"], ["c", "d"], ["loss", "loss"]],
    figsize=(12, 8),
    constrained_layout=True,
)
for ax, (name, (u_h, _)) in zip("abcd", results.items()):
    c = axes[ax].tricontourf(
        gx.ravel(), gy.ravel(), np.linalg.norm(u_h - u_ref, axis=1), levels=30
    )
    fig.colorbar(c, ax=axes[ax])
    axes[ax].set_aspect("equal")
    axes[ax].set_title(f"{name}: |u_h - u| (relative {relative_error(u_h):.1e})")
for name, (_, loss) in results.items():
    axes["loss"].semilogy(loss, label=name)
axes["loss"].set_xlabel("epoch")
axes["loss"].set_ylabel("PINN loss")
axes["loss"].legend()
plt.show()
