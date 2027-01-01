r"""A global closure of a nonlinear FE solve: ``u = u_h + g``, ``g`` read from every DOF.

    -Delta u + 3 u^3 = 10   on (0, 1)^2,     u = 0 on the boundary.

``u_h = sum_j alpha_j phi_j`` is the Q1 solution on 32 x 32 cells. The
closure ``g = sum_k gamma_k psi_k`` lives on Q2 over the same mesh
(``ClosureOp(W)`` on the space), with ``gamma = mask * G(alpha)``: ``G`` is a
network reading all the DOFs, the mask zeroes the Q2 DOFs at the Q1 nodes
(hierarchical surplus: ``g`` holds what Q1 cannot) and on the boundary
(``u_h + g`` keeps the Dirichlet datum). The residual is the scheme's at
``u_h + g``, tested on Q1. On a nonlinear problem ``g`` feeds back into the
resolved part, so ``u_h`` differs from the plain FE solution.

``G`` is an untrained MLP whose output layer (weights and bias) is scaled by
0.01, a start close to the plain scheme. The closed problem is solved by the
fixed point
(``gamma_k = G(alpha_k)`` frozen, one Newton step of the FE scheme with CG
and the multigrid of the plain scheme per iteration), then by the composite
Newton-BiCGSTAB from there, which converges at once and carries the implicit
differentiation: ``scimba.grad`` of a functional of the solution with
respect to the network's weights is what a training loop would use.

Measured (CPU, 32 x 32): 5 fixed-point iterations, then no composite step;
``|u_h - u_FE| = 3.7e-3`` at the nodes; about 21 ms warm against 5 ms for
the plain Newton-CG + multigrid (the closed residual reads Q2 in every cell,
``galerkin/fem/notes/global_closure.md``). Checked in
``tests/test_jax/linear_approximation/test_closed_scheme.py``.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.closed_scheme import ClosedScheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_postprocessing_op import ClosureOp
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)

xp = scimba.xp
N = 32
TOL = 1e-10


def model():
    """``-Delta u + 3 u^3 = 10``, ``u = 0`` on the boundary."""
    form = NLEllipticWeakForm(
        dim=2,
        A=lambda x, u: xp.eye(2),
        c=lambda x, u: 3.0 * u[0] ** 2,
        f=lambda x: 10.0 * xp.ones(()),
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: xp.zeros(1)
    )


def plain_scheme(n_cells):
    """The FE scheme without closure, on ``n_cells`` (the multigrid's levels)."""
    mesh = cartesian_mesh(list(n_cells), quad_order=6)
    return EllipticFEscheme(
        model(), VariablesFE(basis=lagrange_basis(mesh, 1), nb_variables=1)
    )


# %% the plain FE solve, Newton-CG with a V-cycle
hierarchy = build_hierarchy_structured(plain_scheme, (N, N), 3)
plain = hierarchy.finest.scheme
fe_solver = NewtonKrylov(tol=TOL, cg_solver="lax", preconditioner=MG(hierarchy))
u_fe, _ = EllipticFEscheme.solve_pure(plain, solver=fe_solver)

# %% the closed scheme: Q1 space carrying g on Q2, G a network on every DOF
mesh = plain.variables.mesh
closure_space = VariablesFE(basis=lagrange_basis(mesh, 2), nb_variables=1)
space = VariablesFE(
    basis=lagrange_basis(mesh, 1),
    nb_variables=1,
    post_processing=ClosureOp(closure_space),
)
network = MLP(
    int(space.dofsl.shape[0]), int(closure_space.dofsl.shape[0]), hidden_sizes=[16]
)
output = network.layers[-1]
output.weight, output.bias = 0.01 * output.weight, 0.01 * output.bias
closed = ClosedScheme(EllipticFEscheme(model(), space), network)

options = dict(
    solver=NewtonKrylov(
        tol=TOL,
        cg_solver="bicgstab",
        preconditioner=MG(hierarchy, own_operator=True),
    ),
    closure_iteration="fixed_point",
    inner_solver=NewtonKrylov(
        tol=TOL, max_iter=1, cg_solver="lax", preconditioner=MG(hierarchy)
    ),
)
closed, report = ClosedScheme.solve(closed, return_report=True, **options)
alpha = closed.variables.dofsl
print(
    f"closed solve: {int(report.n_outer)} fixed-point iterations "
    f"(contraction {float(report.contraction):.2f}), "
    f"{int(report.n_iter)} composite Newton steps, residual "
    f"{float(report.residual):.1e}"
)
print(f"|u_h - u_FE| at the nodes: {float(xp.max(xp.abs(alpha - u_fe))):.2e}")

start = time.perf_counter()
scimba.block_until_ready(ClosedScheme.solve_pure(closed, **options))
closed_ms = (time.perf_counter() - start) * 1e3
start = time.perf_counter()
scimba.block_until_ready(EllipticFEscheme.solve_pure(plain, solver=fe_solver))
plain_ms = (time.perf_counter() - start) * 1e3
print(f"warm: closed {closed_ms:.1f} ms, plain FE {plain_ms:.1f} ms")


# %% the gradient with respect to the network, through the solve
def functional(net):
    """``0.5 |alpha|^2`` of the closed solution: a stand-in for a training loss."""
    dofs, _ = ClosedScheme.solve_pure(closed.with_closure(net), **options)
    return 0.5 * xp.sum(dofs**2)


gradient = scimba.jit(scimba.grad(functional))(network)
norm = np.sqrt(sum(float(xp.sum(g**2)) for g in scimba.tree_util.tree_leaves(gradient)))
print(f"|d functional / d weights| = {norm:.3e}")

# %% u_h + g and g on a grid
side = np.linspace(0.0, 1.0, 65)
grid = np.stack(np.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2)
u = np.asarray(closed.variables.evaluate(xp.asarray(grid))).reshape(65, 65)
g_values = VariablesFE(basis=lagrange_basis(mesh, 2), nb_variables=1)
g_values.dofsl = ClosedScheme.closure_dofs(closed, alpha)
g = np.asarray(g_values.evaluate(xp.asarray(grid))).reshape(65, 65)

figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, values, title in zip(axes, (u, g), ("u_h + g", "g (Q2 surplus)")):
    drawing = ax.contourf(side, side, values.T, levels=48, cmap="turbo")
    figure.colorbar(drawing, ax=ax, fraction=0.046)
    ax.set_title(title)
    ax.set_aspect("equal")
figure.tight_layout()
plt.show()
