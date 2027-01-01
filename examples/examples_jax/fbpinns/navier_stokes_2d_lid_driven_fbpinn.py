r"""Lid-driven cavity (stationary Navier-Stokes): PINN and FBPINN in ENG, against FEM.

The problem of ``pinns/stationary_pdes/elliptic_systems/navier_stokes_2d_lid_driven.py``
on the unit square, at Re = 400 (``nu = 0.0025``; that example has 0.0005,
Re = 2000, which the FEM reference below does not reach),

.. math::

    (u \cdot \nabla)u - \nu \Delta u + \nabla p &= 0 \\
    \nabla \cdot u &= 0

with the regularised lid ``u = (sin^2(pi x), 0)`` at ``y = 1`` and no slip on
the three other walls, imposed exactly by post-processing in the networks
(``u = u_net phi + sin^2(pi x) y``, ``v = v_net phi``,
``phi = x (1 - x) y (1 - y)``); no boundary residual.

The reference: Taylor-Hood Q2/Q1 on 32 x 32 cells, Newton-Krylov with a
multigrid / LSC block preconditioner and a continuation Re = 100 -> 400, the
solver of ``fem/.../navier_stokes/solve_lid_driven_cavity_navier_stokes_2d.py``
(validated there against Ghia et al. with the lid u = 1), with this lid.

The trainings, same points (7 000), 300 epochs each:

* a PINN: one MLP ``[34, 34, 34]`` with output ``(u, v, p)`` (2 587
  parameters, about as many as the nine FBPINN networks together; the PINN
  example has ``[16, 16, 16, 16]``), energy natural gradient (ENG, the Gram
  solved directly);
* an FBPINN: 3 x 3 overlapping subdomains (cosine windows, overlap 1.5), one
  MLP ``[10, 10, 10]`` per subdomain (283 parameters each, 2 547 in all), ENG
  with the whole 2 547 x 2 547 Gram solved directly;
* (commented out for now) the same FBPINN with matrix-free ENG: the natural
  direction by conjugate gradient, preconditioned by the inverses of the
  Gram's diagonal blocks, one per subdomain, only these blocks assembled.

Measured per epoch, compilation apart (CPU, at Re = 2000): PINN 0.68 s,
FBPINN ENG 0.8 s, FBPINN matrix-free 4.1 s (about 58 conjugate-gradient
iterations at a relative tolerance of 1e-6, each a pass over every point and
every subdomain network; 8 s and 110 iterations at MFENG's default 1e-10).
At equal parameter counts the FBPINN's own overhead is small (its nine
networks evaluated everywhere, and the windows): the dense Gram ``A^T A``
(``n P^2``) makes most of an ENG epoch in both. Without the block
preconditioner the conjugate gradient does not converge in its 1 000
iterations. At this size the direct solve wins; the matrix-free one is for
Grams too large to assemble.

One network per subdomain with the three outputs (``"vec"``), not a velocity
network and a pressure network: the block preconditioner cuts the parameters
into ``n_subdomains`` contiguous blocks, which are the subdomains only if each
subdomain owns one contiguous set of parameters.

Printed: the FEM's Newton counts, each method's relative L2 velocity error
against it, the time of each phase. Plots: one row per method (streamlines,
vorticity, pressure on the FEM's colour scales, velocity error against the
FEM), the centrelines ``u(0.5, y)`` and ``v(x, 0.5)``, the windows, the losses.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonKrylov, natural_continuation
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    ChebyshevInverse,
    LSCInverse,
    MultigridInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (
    FiniteBasisApproximationSpace,
    make_cartesian_window_function,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
    PressureConvectionDiffusionWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary import (
    NavierStokesND,
    _extract_u_p,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.plots.plots_galerkin import flow_fields

# ── values of the PINN example ───────────────────────────────────────────────
N_COLLOC = 6000
N_EPOCHS = 300  # the PINN example has 500
CG_RTOL = 2e-6  # conjugate gradient: ||G x - g|| <= CG_RTOL ||g|| (MFENG: 1e-10)
NU = 0.0025  # Re = 400, which the FEM reference reaches (the PINN example: 0.0005)
N_CELLS_FEM = 32  # FEM reference mesh
FEM_CONTINUATION = (100.0, 400.0)  # Reynolds numbers, the last is 1 / NU
WEIGHTS = {"interior": [1.0, 1.0, 2.0]}  # [NS_x, NS_y, div]

# ── networks ─────────────────────────────────────────────────────────────────
N_SUBDOMAINS_PER_AXIS = 3
OVERLAP = 1.5
HIDDEN_FBPINN = [10, 10, 10]  # 283 parameters per subdomain, 2 547 in all
HIDDEN_PINN = [34, 34, 34]  # 2 587 parameters: the nine small networks together

TIMINGS = {}  # phase -> seconds, printed as they end and summed at the end


def timed(label, start):
    """Record and print the time since ``start``."""
    TIMINGS[label] = time.perf_counter() - start
    print(f"  [{TIMINGS[label]:6.1f} s] {label}", flush=True)
    return time.perf_counter()


T_START = time.perf_counter()


def post_processing_vec(output, x):
    """No slip on three walls and the regularised lid, exactly."""
    x_, y_ = x[0], x[1]
    phi = x_ * (1 - x_) * y_ * (1 - y_)
    u_lift = scimba.xp.sin(scimba.xp.pi * x_) ** 2 * y_
    return scimba.xp.array([output[0] * phi + u_lift, output[1] * phi, output[2]])


box = [(0.0, 1.0), (0.0, 1.0)]
dx = Square2D(box, is_main_domain=True)
model = NavierStokesND(dx, dim=2, nu=NU, mode="vec", bc_residuals={})
sampler = TensorizedSampler([DomainSampler(dx)], bc=False)


def train(space, label, **projector_kwargs):
    """Train ``space`` for ``N_EPOCHS`` and report the time and the loss."""
    print(label, flush=True)
    t0 = time.perf_counter()
    projector = Projector(model, space, sampler, weights=WEIGHTS, **projector_kwargs)
    key = scimba.random.key(0)
    key, projector = projector.project(key, space, N_EPOCHS, N_COLLOC, 0)
    timed(f"{label}: {N_EPOCHS} epochs (compilation included)", t0)
    print(f"           best loss {float(projector.best_loss['total']):.3e}", flush=True)
    return projector


# %% A PINN, ENG (the reference)
key = scimba.random.key(0)
network = MLP(in_size=2, out_size=3, hidden_sizes=HIDDEN_PINN, key=key)
pinn_space = ApproximationSpace(
    {"x": 2}, [(network, "vec", 3)], model_type="x", post_processing=post_processing_vec
)
print(f"PINN: {pinn_space.compute_ndof()} parameters", flush=True)
pinn = train(pinn_space, "PINN")

# %% An FBPINN, trained with ENG (direct), then with matrix-free ENG
window_function, n_subdomains = make_cartesian_window_function(
    box, N_SUBDOMAINS_PER_AXIS, OVERLAP
)
networks = [
    MLP(
        in_size=2,
        out_size=3,
        hidden_sizes=HIDDEN_FBPINN,
        key=scimba.random.fold_in(key, i),
    )
    for i in range(n_subdomains)
]
fbpinn_space = FiniteBasisApproximationSpace(
    {"x": 2},
    [(networks, "vec", 3)],
    window_function=window_function,
    model_type="x",
    post_processing=post_processing_vec,
)
print(
    f"FBPINN: {n_subdomains} subdomains x {networks[0].ndof()} = "
    f"{fbpinn_space.compute_ndof()} parameters",
    flush=True,
)
fbpinn_eng = train(fbpinn_space, "FBPINN ENG")
# Matrix-free ENG, switched off for now (about 20 min, see the docstring).
# fbpinn_mf = train(
#     fbpinn_space,
#     "FBPINN MF-ENG",
#     optimizer="MFENG",
#     block_diagonal_preconditioning=True,
#     n_subdomains=n_subdomains,
#     rtol=CG_RTOL,
# )
# print(
#     f"           conjugate-gradient iterations: "
#     f"{int(fbpinn_mf.optimizer.total_cg_exit)} in all",
#     flush=True,
# )

# %% The FEM reference: Taylor-Hood Q2/Q1, Newton-Krylov, continuation in Re
# The solver of fem/.../navier_stokes/solve_lid_driven_cavity_navier_stokes_2d.py
# (validated there against Ghia et al. at Re = 100 and 400), with this lid.
print("FEM reference", flush=True)
t0 = time.perf_counter()


def fem_mesh(n_cells):
    return Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def fem_space(mesh, order, out_dim, basis_type):
    return lagrange_space(
        mesh, order, out_dim, basis_type, by_logical=False, dof_map=LagrangeDofMap
    )


def fem_lid(x):
    """``(sin^2(pi x), 0)`` on the lid, zero on the other walls."""
    on_lid = x[1] > 1.0 - 1e-12
    return scimba.xp.array(
        [scimba.xp.where(on_lid, scimba.xp.sin(scimba.xp.pi * x[0]) ** 2, 0.0), 0.0]
    )


fem_velocity = fem_space(fem_mesh(N_CELLS_FEM), 2, 2, "field")
fem_pressure = fem_space(fem_velocity.mesh, 1, 1, "scalar")


def velocity_scheme(n_cells):
    """The velocity space alone: the multigrid's structure (operator read off J)."""
    pde = AbstractPhysicalWeakModel.from_weak_form(
        VectorLaplacianWeakForm(dim=2), dirichlet=lambda x: scimba.xp.zeros(2)
    )
    return EllipticFEscheme(pde, fem_space(fem_mesh(n_cells[0]), 2, 2, "field"))


def pressure_laplacian(n_cells):
    """The pressure Laplacian, pure Neumann, shifted by a tiny mass."""
    form = PressureConvectionDiffusionWeakForm(
        fem_velocity, None, viscosity=1.0, delta=1e-6
    )
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form),
        fem_space(fem_mesh(n_cells[0]), 1, 1, "scalar"),
    )


n_levels = int(np.log2(N_CELLS_FEM // 4)) + 1
mg_velocity = MG(
    build_hierarchy_structured(velocity_scheme, (N_CELLS_FEM,) * 2, n_levels),
    Schwarz(),
)
mg_pressure = MG(
    build_hierarchy_structured(pressure_laplacian, (N_CELLS_FEM,) * 2, n_levels),
    DampedJacobiSmoother(omega=2.0 / 3.0),
)
mass_u = EllipticFEscheme(
    AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)), fem_velocity
)
mass_diagonal = (
    1.0 / ChebyshevInverse(mass_u, degree=1, bounds=(1.0, 2.0)).inverse_diagonal
)
schur = BlockSchurPreconditioner(
    sweep=[1, 0],  # pressure, then velocity
    inverses={
        0: MultigridInverse(mg_velocity, component=0),
        1: LSCInverse(
            mass_diagonal,
            laplace_inverse=MultigridInverse(mg_pressure, constant=True),
            rtol=1e-4,
            max_iter=500,
            project_mean=True,
        ),
    },
)
fem_schemes = {}


def fem_solve_at(reynolds, fem_dofs):
    """One Newton-Krylov solve; from rest it does not converge past Re = 100."""
    pde = AbstractPhysicalWeakModel(dim=2)
    pde.add_weak_form("main", NavierStokesWeakForm(dim=2, viscosity=1.0 / reynolds))
    pde.add_boundary_condition("0/boundary", Dirichlet(fem_lid))
    fem_scheme = EllipticSaddleScheme(pde, [fem_velocity, fem_pressure])
    solver = NewtonKrylov(
        max_iter=25,
        tol=1e-8,
        cg_solver="fgmres:60",
        preconditioner=schur,
        max_iter_linear=600,
        rebuild_preconditioner=True,
        forcing="none",  # LSC needs the linear steps solved
    )
    fem_dofs, report = EllipticSaddleScheme.solve_pure(
        fem_scheme, dofsl_init=fem_dofs, solver=solver
    )
    print(
        f"           Re {reynolds:g}: Newton {int(report.n_iter)}, FGMRES "
        f"{int(report.n_linear)}, ||F|| {float(report.residual):.1e}",
        flush=True,
    )
    fem_schemes[reynolds] = fem_scheme
    return fem_dofs, report


fem_path = natural_continuation(
    fem_solve_at,
    FEM_CONTINUATION[0],
    FEM_CONTINUATION[-1],
    step=max(np.diff(FEM_CONTINUATION), default=1.0),
    stops=FEM_CONTINUATION[1:-1],
)
assert fem_path.stopped == "end", f"FEM continuation stopped at Re {fem_path.mu[-1]}"
fem_scheme = fem_schemes[fem_path.mu[-1]]
fem_velocity.dofsl, fem_pressure.dofsl = fem_scheme._split_dofs(fem_path.dofsl[-1])
t0 = timed(f"FEM Q2/Q1 {N_CELLS_FEM}x{N_CELLS_FEM}, Re {FEM_CONTINUATION}", t0)

# %% Fields on a grid (strictly inside: the corners of the lid)
N_GRID = 100
x_lin = np.linspace(1e-6, 1.0 - 1e-6, N_GRID)
X, Y = np.meshgrid(x_lin, x_lin)
points = scimba.xp.asarray(np.stack([X.ravel(), Y.ravel()], axis=1))
shape = (N_GRID, N_GRID)


def fields(projector):
    """``u``, ``v``, ``p`` (zero mean) and the vorticity of a PINN on the grid."""
    variables = projector.space.create_variables()
    together = ParamVecFunction.cat(variables)
    u_field, _ = _extract_u_p(variables, "vec", 2)
    values = np.array(together.vmap_on_physical_variables()(projector.space, points))
    omega = np.asarray(
        u_field.curl("x").vmap_on_physical_variables()(projector.space, points)
    )
    values[:, 2] -= values[:, 2].mean()  # the pressure is defined up to a constant
    return [values[:, k].reshape(shape) for k in range(3)] + [omega.reshape(shape)]


u_fem, omega_fem, p_fem = (
    np.asarray(a) for a in flow_fields(fem_velocity, fem_pressure, points)
)
results = {
    f"FEM Q2/Q1 {N_CELLS_FEM}x{N_CELLS_FEM}": [
        u_fem[:, 0].reshape(shape),
        u_fem[:, 1].reshape(shape),
        (p_fem - p_fem.mean()).reshape(shape),
        omega_fem.reshape(shape),
    ]
}
RUNS = {
    "PINN (ENG)": pinn,
    "FBPINN (ENG, direct)": fbpinn_eng,
    # "FBPINN (MF-ENG + blocks)": fbpinn_mf,
}
results.update({label: fields(projector) for label, projector in RUNS.items()})
reference = results[next(iter(results))]
speed_fem = np.sqrt(reference[0] ** 2 + reference[1] ** 2)
for label in RUNS:
    U, V, _, _ = results[label]
    gap = np.sqrt((U - reference[0]) ** 2 + (V - reference[1]) ** 2)
    error = np.sqrt(np.mean(gap**2) / np.mean(speed_fem**2))
    print(f"  {label}: relative L2 velocity error vs FEM {error:.2e}", flush=True)
t0 = timed("fields on the grid", t0)

# %% Figures: one row per method, the FEM's colour scales on every row
print("figures", flush=True)
re_number = int(round(1.0 / NU))
omega_bound = np.percentile(np.abs(reference[3]), 99)
omega_levels = np.linspace(-omega_bound, omega_bound, 40)
p_low, p_high = np.percentile(reference[2], [1, 99])
p_levels = np.linspace(p_low, p_high, 40)
speed_bound = speed_fem.max()
fig, axes = plt.subplots(len(results), 4, figsize=(21, 5 * len(results)))
fig.suptitle(f"Lid-driven cavity, Re = {re_number}", fontsize=13)
for row, (label, (U, V, P, omega)) in zip(axes, results.items()):
    speed = np.sqrt(U**2 + V**2)
    stream = row[0].streamplot(
        X, Y, U, V, color=speed, cmap="RdBu_r", density=2, linewidth=0.8,
        norm=plt.Normalize(0.0, speed_bound),
    )  # fmt: skip
    fig.colorbar(stream.lines, ax=row[0], label="|u|")
    row[0].set_title(f"{label}: streamlines")
    image = row[1].contourf(
        X, Y, omega, levels=omega_levels, cmap="RdBu_r", extend="both"
    )
    row[1].contour(X, Y, omega, levels=omega_levels[::4], colors="k", linewidths=0.4)
    fig.colorbar(image, ax=row[1], label="omega")
    row[1].set_title(f"{label}: vorticity")
    image = row[2].contourf(X, Y, P, levels=p_levels, cmap="RdBu_r", extend="both")
    row[2].contour(X, Y, P, levels=p_levels[::2], colors="k", linewidths=0.4)
    fig.colorbar(image, ax=row[2], label="p")
    row[2].set_title(f"{label}: pressure")
    if label in RUNS:
        gap = np.sqrt((U - reference[0]) ** 2 + (V - reference[1]) ** 2)
        image = row[3].pcolormesh(X, Y, gap, cmap="magma", shading="auto")
        fig.colorbar(image, ax=row[3], label="|u - u_FEM|")
        row[3].set_title(f"{label}: velocity error vs FEM")
    else:
        image = row[3].pcolormesh(X, Y, speed, cmap="viridis", shading="auto")
        fig.colorbar(image, ax=row[3], label="|u|")
        row[3].set_title(f"{label}: speed")
    for ax in row:
        ax.set_aspect("equal")
fig.tight_layout()

fig, axes = plt.subplots(1, 4, figsize=(21, 4.5))
s_line = scimba.xp.asarray(x_lin)
half = 0.5 * scimba.xp.ones_like(s_line)
vertical = scimba.xp.stack([half, s_line], axis=-1)
horizontal = scimba.xp.stack([s_line, half], axis=-1)
u_v = np.asarray(fem_velocity.evaluate(vertical))[:, 0]
v_h = np.asarray(fem_velocity.evaluate(horizontal))[:, 1]
axes[0].plot(x_lin, u_v, "k", lw=2, label="FEM")
axes[1].plot(x_lin, v_h, "k", lw=2, label="FEM")
for label, projector in RUNS.items():
    together = ParamVecFunction.cat(projector.space.create_variables())
    evaluate = together.vmap_on_physical_variables()
    axes[0].plot(
        x_lin, np.asarray(evaluate(projector.space, vertical))[:, 0], label=label
    )
    axes[1].plot(
        x_lin, np.asarray(evaluate(projector.space, horizontal))[:, 1], label=label
    )
axes[0].set_title("u(0.5, y)")
axes[0].set_xlabel("y")
axes[1].set_title("v(x, 0.5)")
axes[1].set_xlabel("x")
for ax in axes[:2]:
    ax.grid(alpha=0.3)
    ax.legend()
windows = scimba.vmap(lambda xy: window_function.all(xy))(points)  # (n, N)
centre = n_subdomains // 2  # the windows sum to 1: the central one is drawn
image = axes[2].contourf(X, Y, np.asarray(windows[:, centre]).reshape(shape), 20)
fig.colorbar(image, ax=axes[2])
axes[2].set_title(f"window of the central subdomain (of {n_subdomains})")
axes[2].set_aspect("equal")
for label, projector in RUNS.items():
    axes[3].semilogy(np.asarray(projector.losses.losses_history["total"]), label=label)
axes[3].set_xlabel("epoch")
axes[3].set_title("loss")
axes[3].legend()
fig.tight_layout()

timed("figures", t0)
print(f"total {time.perf_counter() - T_START:.1f} s, of which:")
for phase, seconds in TIMINGS.items():
    print(f"  {seconds:6.1f} s  {phase}")
plt.show()
