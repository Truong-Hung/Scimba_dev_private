r"""A learned SUPG coefficient: fitted offline, then fine-tuned through the FEM solve.

    -eps Delta u + b . grad u = 1   on (0, 1)^2,   u = 0 on the boundary,
    b = (cos theta, sin theta),     mu = (theta, eps),

a family of convection-dominated problems (outflow layers of width
``eps / b_i`` at ``x = 1`` and ``y = 1``), solved on a coarse Q1 mesh of
16 x 16 cells stabilised by SUPG (``SUPGEllipticWeakForm``)::

    a(u, v) + sum_K int_K tau_K (b . grad u - f) (b . grad v) = (f, v),
    tau_K = h / (2 |b|) xi,   Pe = |b| h / (2 eps).

The classical choice is ``xi = coth Pe - 1 / Pe``, the value that makes the
P1 solution nodally exact in 1D. In 2D it is no longer optimal: the length a
streamline travels through a square cell depends on the angle of ``b`` with
the mesh. Here ``xi_theta = softplus(N_theta(log Pe, sorted |b_i| / |b|))``
(``LearnedSUPGTau``), an MLP of the local Peclet number and the flow
direction, in two stages, then a version that also reads the solution.

Stage 1, alone (``Projector``). ``xi_theta`` is fitted to the classical
formula on samples of the feature space. This is the sensible offline target:
it costs no solve, it is the theory of the 1D element, and it starts stage 2
from the classical scheme. Values of ``tau`` fitted cell by cell to fine
solutions would be the other choice; they are not identifiable (many fields
``tau_K`` give the same coarse solution, and finding one is already a
solve-constrained inverse problem, which is stage 2).

Stage 2, end to end (``ContinuousBatchedProjector``). The coarse scheme
closed by ``tau_theta`` is a neural operator (``FEMClosureOperator``: encoder
= the PDE closed by the current ``tau``, propagator = the FEM solve,
decoder = the Q1 expansion) inside a ``PhysicNOApproximationSpace``. The loss
is the squared error at the coarse nodes against reference solutions (Q2 on
128 x 128 cells, plain Galerkin, multigrid-preconditioned GMRES), over a
batch of training problems; its gradient goes through the solve by implicit
differentiation. The target is the nodal interpolant of the reference, the
best a Q1 solution can be.

Stage 2 bis, ``--tau nonlinear``: ``tau`` also reads the discrete solution
(``NonlinearSUPGTau``), ``xi = softplus(N_theta(f) + 2 tanh(N_phi(f, s(u)) / 2))``
with the solution features ``s(u) = (|grad u| h / U, cos(grad u, b),
h |b . grad u - f| / (|b| U))``, ``U = 1``, written as ``ParamFunction``
expressions of the trial expansion and evaluated by the assembly at its
quadrature points. ``N_phi`` (MLP [16, 16]) starts with a zero output layer,
so the scheme starts exactly at stage 1; the solve is then a Newton started
from the classical-SUPG solution (``warm_start``), differentiated by the
implicit function theorem as before. The direction enters sorted
(``supg_features_square_cells``): a flow and its mirror across the diagonal
have the same ``tau`` on square cells.

``--oracle``: on 4 held-out problems (2 along an axis, 2 near the diagonal),
``tau`` fitted freely to that problem's reference through the solve, by the
same projector (``FreeSUPGTau``): one ``xi`` for the mesh, then one per cell.
This is the best a closure that sets ``tau`` per cell can do on this mesh.

Measured (CPU, 2026-11-29), relative l2 error at the 17 x 17 coarse nodes,
mean over the problems (24 training, 16 held out):

========================================================  ==========  ==========
tau                                                         train       held out
========================================================  ==========  ==========
classical, coth Pe - 1 / Pe                                 1.99e-02    1.57e-02
learned tau(Pe, b), stage 1 (offline)                       1.99e-02    1.57e-02
learned tau(Pe, b), stage 2 (50 ENG epochs, 19 s)           1.35e-02    1.06e-02
learned tau(Pe, b, u, grad u) (100 epochs of 12, 96 s)      2.64e-03    2.85e-03
========================================================  ==========  ==========

Held out, by direction: on the 5 flows within pi/8 of an axis 4.4e-03
(classical) -> 3.8e-03 (tau(Pe, b)) -> 1.9e-03 (tau(u)); on the 11 oblique
ones 2.1e-02 -> 1.4e-02 -> 3.3e-03. Every held-out problem is better than
classical with tau(u). Newton: 2 to 5 iterations per problem. The fine-tuned
linear ``xi`` stays on ``coth Pe - 1 / Pe`` for a flow along an axis and grows
by a factor close to ``sqrt 2`` at high Pe for a diagonal flow (the length of
a streamline across a square cell).

The oracle (30 ENG epochs per fit, 26 s for the 8 fits):

==================  ==========  ===========  ========  ========  ============
theta, eps           classical   tau(Pe, b)   tau(u)    one xi    xi per cell
==================  ==========  ===========  ========  ========  ============
1.57, 0.0063         6.2e-03     6.0e-03      1.5e-03   6.0e-03   4.6e-04
1.54, 0.0350         2.0e-03     1.4e-03      1.3e-03   1.4e-03   3.2e-04
0.76, 0.0167         1.4e-02     1.0e-02      4.2e-03   1.0e-02   9.2e-05
0.83, 0.0126         2.2e-02     1.3e-02      5.0e-03   1.3e-02   5.7e-05
==================  ==========  ===========  ========  ========  ============

One ``xi`` per problem is exactly what the learned ``tau(Pe, b)`` reaches (its
features are constant over a problem): the linear closure is at its bound.
One ``xi`` per cell goes 10 to 200 times below classical, and 3 to 90 times
below ``tau(u)``: on this mesh a ``tau`` field can still do much better, so
the limit is not the SUPG form itself (no crosswind term needed yet), it is
how well a local closure predicts the optimal field from local features.

Run times: reference 42 s (40 solves in one batch), stage 1 2 s, stage 2
19 s, nonlinear stage 96 s, oracle 26 s, the whole ``--tau nonlinear
--oracle`` run 202 s at 4.3 GB peak. The nonlinear stage uses 12 of the 24
problems per ENG step: with all 24 the reverse Jacobian of the rows through
the solve held 7.4 GB (held out 2.6e-03 after 50 epochs, 102 s). The default
run (linear only) takes 75 s; ``--quick`` (Q2 on 64 x 64, 16 + 8 problems,
15 epochs; 30 of 8 problems for tau(u)) runs in about 45 s: held out
1.88e-02 (classical) -> 1.18e-02 -> 6.4e-03.
"""

# %%
import argparse
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.neural_operator.physic_no.solver_based import (
    FEMClosureOperator,
    FEMSolverOperator,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (  # noqa: E501
    ContinuousBatchedProjector,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.supg_weak_form import (
    ClassicalSUPGTau,
    FreeSUPGTau,
    LearnedSUPGTau,
    NonlinearSUPGTau,
    SUPGEllipticWeakForm,
    optimal_xi,
    supg_features_square_cells,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)
xp = scimba.xp

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--quick", action="store_true", help="a smaller, faster run")
parser.add_argument("--figure", default="", help="save the figure to this file")
parser.add_argument(
    "--tau",
    choices=("linear", "nonlinear"),
    default="linear",
    help="nonlinear: also train tau(u, grad u) end to end (NonlinearSUPGTau)",
)
parser.add_argument(
    "--oracle",
    action="store_true",
    help="fit a free tau (one xi, then one per cell) to 4 held-out problems",
)
ARGS = parser.parse_args()
QUICK, FIGURE, NONLINEAR, ORACLE = (
    ARGS.quick,
    ARGS.figure,
    ARGS.tau == "nonlinear",
    ARGS.oracle,
)

N_COARSE = 16  # Q1 cells per direction
N_FINE, P_FINE, MG_LEVELS = (64, 2, 4) if QUICK else (128, 2, 5)  # the reference
THETA_RANGE = (0.0, 0.5 * np.pi)  # flow direction, from aligned to diagonal
EPS_RANGE = (4e-3, 4e-2)  # log-uniform: cell Peclet numbers 0.8 to 7.8
N_TRAIN, N_TEST = (16, 8) if QUICK else (24, 16)
N_FEATURES = 3  # log Pe, |b_1| / |b|, |b_2| / |b|
EPOCHS_OFFLINE = 400
EPOCHS_THROUGH_SOLVE = 15 if QUICK else 50
EPOCHS_ORACLE = 10 if QUICK else 30
# nonlinear tau: half the problems per ENG step (the rows' reverse Jacobian
# through the solve holds the network's backward at every quadrature point:
# 7.4 GB with 24 problems, 4.0 GB with 12), twice the steps
MODELS_PER_STEP_NL = N_TRAIN // 2
EPOCHS_NONLINEAR = 30 if QUICK else 100
U_SCALE = 1.0  # solution scale of the family: |f| L / |b| = 1
SEED = 0


# %% the family of PDEs: mu = (theta, eps) as leaves (a batch stacks them)
class Diffusion(ScimbaPytree):
    """``A = eps I``, ``eps`` a leaf."""

    def __init__(self, eps):
        self.eps = xp.asarray(eps, dtype=float)

    def __call__(self, x):
        """``(2, 2)``."""
        return self.eps * xp.eye(2)


class Velocity(ScimbaPytree):
    """``b = (cos theta, sin theta)``, ``theta`` a leaf."""

    def __init__(self, theta):
        self.theta = xp.asarray(theta, dtype=float)

    def __call__(self, x):
        """``(2,)``."""
        return xp.stack([xp.cos(self.theta), xp.sin(self.theta)])


def source(x):
    """``f = 1``."""
    return xp.ones(())


def zero(x):
    """The Dirichlet datum."""
    return xp.zeros(1)


class AdvectionDiffusion(AbstractPhysicalModel):
    """One problem of the family: its ``mu`` and its reference values.

    No physical residual: the loss is the data residual alone. The points are
    shared by the family (``batchable_args=False``: not copied per model).
    """

    def __init__(self, domain, mu, data):
        super().__init__(main_domain=domain)
        self.mu = xp.asarray(mu, dtype=float)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x", data=data, batchable_args=False
        )


def reference_model(pde):
    """The plain Galerkin form, for the fine reference."""
    form = EllipticWeakForm(
        dim=2, A=Diffusion(pde.mu[1]), b=Velocity(pde.mu[0]), f=source
    )
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero)


def stabilised_model(pde, tau):
    """The SUPG form closed by ``tau`` (classical or learned)."""
    form = SUPGEllipticWeakForm(
        dim=2, A=Diffusion(pde.mu[1]), b=Velocity(pde.mu[0]), f=source, tau=tau
    )
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero)


def q1_space(n):
    """Q1 on ``n x n`` cells."""
    return VariablesFE(
        basis=lagrange_basis(cartesian_mesh([n, n], quad_order=3), 1), nb_variables=1
    )


rng = np.random.default_rng(SEED)
n_pdes = N_TRAIN + N_TEST
mus = np.stack(
    [
        rng.uniform(*THETA_RANGE, n_pdes),
        np.exp(rng.uniform(*np.log(EPS_RANGE), n_pdes)),
    ],
    axis=1,
)
domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
side = np.linspace(0.0, 1.0, N_COARSE + 1)
nodes = xp.asarray(np.stack(np.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2))


def batch_of(mu_values, values=None):
    """The models of ``mu_values`` stacked (``values``: their data at the nodes)."""
    if values is None:
        values = xp.zeros((len(mu_values), nodes.shape[0], 1))
    pdes = [
        AdvectionDiffusion(domain, m, (nodes, v)) for m, v in zip(mu_values, values)
    ]
    return pdes, type(pdes[0]).create_batch(pdes)


# %% the reference: Q2 Galerkin on the fine mesh, one batched solve
def fine_scheme(n_cells):
    """A level of the reference multigrid (its structure; values per member)."""
    pde = AdvectionDiffusion(domain, mus[0], (nodes, xp.zeros((nodes.shape[0], 1))))
    mesh = cartesian_mesh(list(n_cells), quad_order=P_FINE + 2)
    space = VariablesFE(basis=lagrange_basis(mesh, P_FINE), nb_variables=1)
    return EllipticFEscheme(reference_model(pde), space)


hierarchy = build_hierarchy_structured(
    fine_scheme, (N_FINE, N_FINE), MG_LEVELS, coarse_blocks="galerkin"
)
reference = FEMSolverOperator(
    hierarchy.levels[-1].scheme.variables,
    solver=LinearKrylov(
        tol=1e-10,
        cg_solver="gmres:50",
        preconditioner=per_solve(MG(hierarchy, setup=False)),
        max_iter_linear=400,
    ),
    weak_model_fn=reference_model,
)
start = time.perf_counter()
_, all_pdes = batch_of(mus)
u_ref = scimba.block_until_ready(reference.evaluate_batch(all_pdes, nodes))
print(
    f"reference: {n_pdes} solves Q2 {N_FINE}^2 in {time.perf_counter() - start:.1f} s"
)
train_pdes, train_batch = batch_of(mus[:N_TRAIN], u_ref[:N_TRAIN])
_, test_batch = batch_of(mus[N_TRAIN:], u_ref[N_TRAIN:])


def nodal_error(operator, batch, values):
    """Relative l2 error at the coarse nodes, mean over the batch."""
    u = operator.evaluate_batch(batch, nodes)
    num = xp.linalg.norm((u - values)[..., 0], axis=1)
    return float(xp.mean(num / xp.linalg.norm(values[..., 0], axis=1)))


def errors(operator):
    """``(train, held-out)`` nodal errors."""
    return (
        nodal_error(operator, train_batch, u_ref[:N_TRAIN]),
        nodal_error(operator, test_batch, u_ref[N_TRAIN:]),
    )


classical = FEMClosureOperator(q1_space(N_COARSE), ClassicalSUPGTau(), stabilised_model)
error_classical = errors(classical)
print(
    f"classical tau:            train {error_classical[0]:.3e}  "
    f"held-out {error_classical[1]:.3e}"
)


# %% stage 1: xi_theta fitted alone to coth Pe - 1 / Pe (Projector, no solve)
key = scimba.random.key(SEED)
# square cells: a flow and its mirror across the diagonal have the same tau,
# so the direction enters sorted (no sample of both is needed)
tau = LearnedSUPGTau(
    MLP(N_FEATURES, 1, hidden_sizes=[16, 16], key=key),
    features=supg_features_square_cells,
)
log_pe = rng.uniform(np.log(0.3), np.log(30.0), 2000)
angle = rng.uniform(0.0, 0.5 * np.pi, 2000)
direction = np.sort(np.stack([np.cos(angle), np.sin(angle)], 1), axis=1)
features = xp.asarray(np.concatenate([log_pe[:, None], direction], 1))
targets = optimal_xi(xp.exp(features[:, 0]))[:, None]


class FeatureFit(AbstractPhysicalModel):
    """No PDE residual: ``xi_theta`` fitted to target values on the features."""

    def __init__(self, domain, data):
        super().__init__(main_domain=domain)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x", data=data
        )


feature_box = HypercubeND(
    [(np.log(0.3), np.log(30.0)), (0.0, 1.0), (0.0, 1.0)], is_main_domain=True
)
fit_model = FeatureFit(feature_box, data=(features, targets))
fit_sampler = TensorizedSampler(
    [DomainSampler(feature_box)],  # a domain is required by TensorizedSampler
    bc=False,
    model_type="x",
    data_samplers=fit_model.data_residuals,
)
feature_space = tau.feature_space(N_FEATURES)
start = time.perf_counter()
fit = Projector(fit_model, feature_space, fit_sampler, optimizer="ENG")
key, fit = fit.project(
    key, feature_space, EPOCHS_OFFLINE, n_dl_colloc=int(features.shape[0])
)
tau_offline = tau.with_network(fit.space.models[0])
time_offline = time.perf_counter() - start
operator = FEMClosureOperator(q1_space(N_COARSE), tau_offline, stabilised_model)
fit_gap = float(xp.max(xp.abs(scimba.vmap(tau_offline.xi)(features) - targets[:, 0])))
error_offline = errors(operator)
print(
    f"stage 1, offline ({time_offline:.1f} s, max |xi - xi*| = {fit_gap:.1e}): "
    f"train {error_offline[0]:.3e}  held-out {error_offline[1]:.3e}"
)


# %% stage 2: fine-tuned through the solve (ContinuousBatchedProjector)
space = PhysicNOApproximationSpace(
    dims={"x": 2}, list_models=[operator], model_type="x"
)
sampler = TensorizedSampler([DomainSampler(domain)], bc=False, model_type="x")
projector = ContinuousBatchedProjector(
    train_pdes, space, sampler, optimizer="ENG", only_data=True
)
start = time.perf_counter()
key, projector = projector.project(
    key,
    space,
    EPOCHS_THROUGH_SOLVE,
    n_models=N_TRAIN,
    n_colloc=1,
    n_dl_colloc=int(nodes.shape[0]),
)
time_online = time.perf_counter() - start
tuned = projector.space.models[0]
error_tuned = errors(tuned)
print(
    f"stage 2, through the solve ({space.compute_ndof()} parameters, "
    f"{EPOCHS_THROUGH_SOLVE} epochs, {time_online:.1f} s): "
    f"train {error_tuned[0]:.3e}  held-out {error_tuned[1]:.3e}"
)


# %% held-out errors by flow direction: where the 1D formula is not optimal
def per_problem(op):
    """Relative nodal error of each held-out problem."""
    u = op.evaluate_batch(test_batch, nodes)[..., 0]
    gap = xp.linalg.norm(u - u_ref[N_TRAIN:, :, 0], axis=1)
    return np.asarray(gap / xp.linalg.norm(u_ref[N_TRAIN:, :, 0], axis=1))


held_out = mus[N_TRAIN:]
oblique = np.minimum(held_out[:, 0], 0.5 * np.pi - held_out[:, 0]) > np.pi / 8
for name, mask in (("near-aligned", ~oblique), ("oblique", oblique)):
    if mask.any():
        print(
            f"held-out, {name:12s} ({mask.sum():2d} problems): classical "
            f"{per_problem(classical)[mask].mean():.3e}, learned "
            f"{per_problem(tuned)[mask].mean():.3e}"
        )


# %% nonlinear SUPG: tau(u, grad u), trained end to end from the classical scheme
def newton_iterations(op, batch):
    """Newton iterations of each member's solve (warm start excluded)."""
    return np.asarray(
        scimba.vmap(lambda pde: op.propagator_with_report(op.encoder(pde))[1].n_iter)(
            batch
        )
    )


tuned_nonlinear = None
if NONLINEAR:
    # correction with a zero output layer: starts exactly at the stage-1 tau
    tau_nl = NonlinearSUPGTau.from_linear(
        tau_offline, N_FEATURES, (16, 16), key=scimba.random.key(SEED + 1),
        u_scale=U_SCALE,
    )  # fmt: skip
    operator_nl = FEMClosureOperator(
        q1_space(N_COARSE), tau_nl, stabilised_model, warm_start=ClassicalSUPGTau()
    )
    # evaluated once concretely first: the FEM assembly verifies its fast plan
    # (a scheme first met under trace takes the general path)
    error_nl_start = errors(operator_nl)
    print(
        f"nonlinear tau, start (= stage 1): train {error_nl_start[0]:.3e}  "
        f"held-out {error_nl_start[1]:.3e}"
    )
    space_nl = PhysicNOApproximationSpace(
        dims={"x": 2}, list_models=[operator_nl], model_type="x"
    )
    projector_nl = ContinuousBatchedProjector(
        train_pdes, space_nl, sampler, optimizer="ENG", only_data=True
    )
    start = time.perf_counter()
    key, projector_nl = projector_nl.project(
        key,
        space_nl,
        EPOCHS_NONLINEAR,
        n_models=MODELS_PER_STEP_NL,
        n_colloc=1,
        n_dl_colloc=int(nodes.shape[0]),
    )
    time_nonlinear = time.perf_counter() - start
    tuned_nonlinear = projector_nl.space.models[0]
    error_nonlinear = errors(tuned_nonlinear)
    iterations = newton_iterations(tuned_nonlinear, test_batch)
    print(
        f"nonlinear tau(u, grad u) ({space_nl.compute_ndof()} parameters, "
        f"{EPOCHS_NONLINEAR} epochs of {MODELS_PER_STEP_NL} problems, "
        f"{time_nonlinear:.1f} s): "
        f"train {error_nonlinear[0]:.3e}  held-out {error_nonlinear[1]:.3e}; "
        f"Newton iterations {iterations.min()}-{iterations.max()}"
    )
    for name, mask in (("near-aligned", ~oblique), ("oblique", oblique)):
        if mask.any():
            print(
                f"held-out, {name:12s}: nonlinear "
                f"{per_problem(tuned_nonlinear)[mask].mean():.3e}"
            )


# %% the oracle: a free tau fitted to ONE held-out problem through the solve
def fit_free_tau(index, per_cell):
    """Held-out problem ``index`` closed by a free tau fitted to its reference."""
    theta, eps = held_out[index]
    peclet = 1.0 / (2.0 * N_COARSE * eps)
    xi = optimal_xi(xp.asarray(peclet))
    free = FreeSUPGTau.from_xi(xi, N_COARSE**2 if per_cell else None)
    op = FEMClosureOperator(q1_space(N_COARSE), free, stabilised_model)
    pdes, one_batch = batch_of(
        held_out[index : index + 1], u_ref[N_TRAIN + index : N_TRAIN + index + 1]
    )
    oracle_space = PhysicNOApproximationSpace(
        dims={"x": 2}, list_models=[op], model_type="x"
    )
    oracle_projector = ContinuousBatchedProjector(
        pdes, oracle_space, sampler, optimizer="ENG", only_data=True
    )
    _, oracle_projector = oracle_projector.project(
        scimba.random.key(SEED),
        oracle_space,
        EPOCHS_ORACLE,
        n_models=1,
        n_colloc=1,
        n_dl_colloc=int(nodes.shape[0]),
    )
    fitted_op = oracle_projector.space.models[0]
    return nodal_error(
        fitted_op, one_batch, u_ref[N_TRAIN + index : N_TRAIN + index + 1]
    )


if ORACLE:
    distance_to_axis = np.minimum(held_out[:, 0], 0.5 * np.pi - held_out[:, 0])
    picked = [*np.argsort(distance_to_axis)[:2], *np.argsort(-distance_to_axis)[:2]]
    errors_classical = per_problem(classical)
    errors_tuned = per_problem(tuned)
    errors_nl = per_problem(tuned_nonlinear) if NONLINEAR else None
    start = time.perf_counter()
    for index in picked:
        constant, per_cell = fit_free_tau(index, False), fit_free_tau(index, True)
        line = (
            f"oracle, theta = {held_out[index, 0]:.2f}, eps = {held_out[index, 1]:.4f}: "
            f"classical {errors_classical[index]:.3e}, learned {errors_tuned[index]:.3e}"
        )
        if errors_nl is not None:
            line += f", nonlinear {errors_nl[index]:.3e}"
        print(f"{line}, one xi {constant:.3e}, xi per cell {per_cell:.3e}")
    print(f"oracle fits ({2 * len(picked)}): {time.perf_counter() - start:.1f} s")


# %% figure: an outflow-layer profile on a held-out problem, xi before / after
worst = int(np.argmax(per_problem(classical)))
theta, eps = held_out[worst]
_, one = batch_of(held_out[worst : worst + 1])
row = 1.0 - 3.0 / N_COARSE  # a row of coarse nodes, near the outflow
x_line = np.linspace(0.5, 1.0, 401)
line = xp.asarray(np.stack([x_line, np.full_like(x_line, row)], 1))
n_panels = 3 if NONLINEAR else 2
figure, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.4))
for op, label, style in (
    (reference, f"reference (Q2, {N_FINE}$^2$)", "k-"),
    (classical, "classical tau", "C0--"),
    (tuned, "learned, fine-tuned", "C3-"),
    *(() if tuned_nonlinear is None else ((tuned_nonlinear, "tau(u, grad u)", "C2-"),)),
):
    axes[0].plot(
        x_line, np.asarray(op.evaluate_batch(one, line))[0, :, 0], style, label=label
    )
axes[0].set_title(f"u(x, {row:.3f}), held out: theta = {theta:.2f}, eps = {eps:.4f}")
axes[0].set_xlabel("x")
axes[0].legend()
pe = np.geomspace(0.3, 30.0, 200)
axes[1].axvspan(
    1.0 / (2 * N_COARSE * EPS_RANGE[1]),
    1.0 / (2 * N_COARSE * EPS_RANGE[0]),
    color="0.92",
    label="Pe of the family",
)
axes[1].semilogx(
    pe,
    np.asarray(optimal_xi(xp.asarray(pe))),
    "k-",
    lw=3,
    alpha=0.3,
    label="coth Pe - 1/Pe",
)
for direction, color in ((0.0, "C0"), (0.25 * np.pi, "C3")):
    grid = xp.asarray(
        np.stack(
            [
                np.log(pe),
                np.full_like(pe, min(np.cos(direction), np.sin(direction))),
                np.full_like(pe, max(np.cos(direction), np.sin(direction))),
            ],
            1,
        )
    )
    for model, style, name in (
        (tau_offline, ":", "stage 1"),
        (tuned.closure, "-", "stage 2"),
    ):
        axes[1].semilogx(
            pe,
            np.asarray(scimba.vmap(model.xi)(grid)),
            style,
            color=color,
            label=f"{name}, flow angle {direction:.2f}",
        )
axes[1].set_xlabel("cell Peclet number")
axes[1].set_title("xi = 2 |b| tau / h")
axes[1].legend(fontsize=8)
if NONLINEAR:
    angle_to_axis = np.minimum(held_out[:, 0], 0.5 * np.pi - held_out[:, 0])
    for op, label, marker in (
        (classical, "classical", "o"),
        (tuned, "learned tau(Pe, b)", "s"),
        (tuned_nonlinear, "learned tau(Pe, b, u, grad u)", "^"),
    ):
        axes[2].semilogy(angle_to_axis, per_problem(op), marker, label=label)
    axes[2].set_xlabel("angle of the flow to the nearest mesh axis")
    axes[2].set_title("held-out nodal error, per problem")
    axes[2].legend(fontsize=8)
figure.tight_layout()
if FIGURE:
    figure.savefig(FIGURE, dpi=100)
plt.show()
