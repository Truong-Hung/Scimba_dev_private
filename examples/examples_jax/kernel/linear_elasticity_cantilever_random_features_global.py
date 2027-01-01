r"""Linear elasticity by random features: the Timoshenko-Goodier cantilever.

.. math::

    -\operatorname{div} \sigma(u) = 0 \text{ in } (0, L) \times (-D/2, D/2),
    \qquad \sigma(u) = 2 \mu \varepsilon(u) + \lambda \operatorname{tr}
    \varepsilon(u) I,

the case of the FEM example ``fem/solve/classical_approach/elasticity/
solve_2d_linear_elasticity_cantilever.py``: a beam clamped on its west end
(the exact displacement), loaded on its east end by the exact parabolic shear
of resultant ``P``, free on its long faces, in plane stress. The solution is
known in closed form (cubic in ``x`` and ``y``).

The displacement is expanded on global random features (extreme learning
machine): ``phi_j(x) = tanh(w_j . (x - x_j) / s + b_j)``, ``w_j``, ``b_j``
drawn once from a standard normal and frozen, centred on the first ``J``
interior collocation points (one ``"field"`` basis, two components). There
are no patches and no partition of unity, so nothing to lay out on the
geometry: the centres are points of the domain, whatever its shape. The
collocation is that of the kernel example
(``linear_elasticity_cantilever_kernel.py``): the strong form
(``LinearElasticityND``) inside, the displacement on the west side, the
traction ``sigma(u) n`` on the three others, each side its own set of points,
solved at once by ``LinearLeastSquares`` (SVD).

The bandwidth ``s`` sets how steep a feature is: ``1000`` features give
1.3e-7 at ``s = 0.5``, 7.5e-9 at 1, 2.5e-10 at 2, 8.8e-10 at 4. The solution
being smooth (a cubic), gentle features suit it (scan with evenly spread
centres; the first 1000 sampled points used here give 5e-10).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.random_network_basis import (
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
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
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
N_INTERIOR = 1600
N_SIDES = {"west": 40, "east": 40, "north": 320, "south": 320}
N_FEATURES, BANDWIDTH = 1000, 2.0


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
model = LinearElasticityND(
    beam,
    dim=DIM,
    mu=MU,
    lam=LAM,
    displacement={"west": lambda x, n, mu: u_exact(x)},
    traction={
        "east": lambda x, n, mu: sigma_exact(x) @ n,
        "north": None,
        "south": None,
    },
)

sampler = TensorizedSampler([DomainSampler(beam)], bc=True)
key, samples = sampler.sample(scimba.random.key(0), N_INTERIOR, N_SIDES)
interior = samples["interior"][0]
sides = {side: samples[side][0] for side in N_SIDES}
normals = {side: samples[side][1] for side in N_SIDES}

# %% Global random-feature basis, scheme, least-squares solve.
basis = RandomFeaturesBasis(
    dim=DIM,
    output_dim=DIM,
    centers=interior[:N_FEATURES],  # the sampler's points are in random order
    scale=BANDWIDTH,
    basis_type="field",
)
inverse_mu2 = [1.0 / MU**2] * DIM
scheme = EllipticCollocationScheme(
    pde=model,
    variables=CollocationVariables(basis=basis, nb_variables=DIM),
    collocation_points=interior,
    bc_collocation_points=sides,
    bc_normals=normals,
    weights={
        "interior": inverse_mu2,
        "west": [1.0] * DIM,
        **{side: inverse_mu2 for side in ("east", "north", "south")},
    },
)
scheme = EllipticCollocationScheme.solve(scheme, solver=LinearLeastSquares())

# %% Error against the exact solution, picture.
gx, gy = np.meshgrid(
    np.linspace(0.0, LENGTH, 161), np.linspace(-DEPTH / 2, DEPTH / 2, 21)
)
grid = xp.asarray(np.stack([gx.ravel(), gy.ravel()], -1))
u_h = np.asarray(scimba.vmap(scheme.variables.evaluate)(grid)).reshape(-1, DIM)
u_ref = np.asarray(scimba.vmap(u_exact)(grid))
error = np.linalg.norm(u_h - u_ref) / np.linalg.norm(u_ref)
tip = float(scheme.variables.evaluate(xp.array([LENGTH, 0.0])).reshape(-1)[1])
print(
    f"{basis.nb_centers} random features, "
    f"relative L2 error on a grid {error:.2e}; tip deflection {tip:.4f} "
    f"(exact {float(u_exact(xp.array([LENGTH, 0.0]))[1]):.4f})"
)

fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
scale = 0.5 / np.abs(u_ref).max()  # deformation drawn at a visible scale
moved = np.asarray(grid) + scale * u_h
c = axes[0].tricontourf(
    moved[:, 0], moved[:, 1], np.linalg.norm(u_h, axis=1), levels=30
)
fig.colorbar(c, ax=axes[0], label="|u_h|")
axes[0].set_aspect("equal")
axes[0].set_title(f"global random features, deformed beam (x{scale:.2f})")
c = axes[1].tricontourf(
    gx.ravel(), gy.ravel(), np.linalg.norm(u_h - u_ref, axis=1), levels=30
)
fig.colorbar(c, ax=axes[1], label="|u_h - u|")
axes[1].set_aspect("equal")
axes[1].set_title(f"error (relative L2 {error:.1e})")
plt.show()
