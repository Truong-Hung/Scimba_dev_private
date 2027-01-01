# Learned SUPG coefficient (examples/examples_jax/fem/learnable_approach/
# supg_learned_tau_closure.py without its imports, printing and figure):
# -eps Delta u + b.grad u = 1 on the unit square, a family over theta and eps,
# Q1 on 16x16 cells stabilised by SUPG with tau = h / (2|b|) xi_theta(log Pe, b/|b|),
# then xi also a function of u and grad u (nonlinear SUPG, run with --tau nonlinear)
N_COARSE = 16  # Q1 cells per direction
N_FINE, P_FINE, MG_LEVELS = 128, 2, 5  # the reference
THETA_RANGE = (0.0, 0.5 * np.pi)  # flow direction, from aligned to diagonal
EPS_RANGE = (4e-3, 4e-2)  # log-uniform: cell Peclet numbers 0.8 to 7.8
N_TRAIN, N_TEST = 24, 16
N_FEATURES = 3  # log Pe, |b_1| / |b|, |b_2| / |b|
EPOCHS_OFFLINE = 400
EPOCHS_THROUGH_SOLVE = 50
MODELS_PER_STEP_NL = N_TRAIN // 2
EPOCHS_NONLINEAR = 100
U_SCALE = 1.0  # solution scale of the family: |f| L / |b| = 1
SEED = 0


# the family of PDEs: mu = (theta, eps) as leaves (a batch stacks them)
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


# the reference: Q2 Galerkin on the fine mesh, one batched solve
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
_, all_pdes = batch_of(mus)
u_ref = scimba.block_until_ready(reference.evaluate_batch(all_pdes, nodes))
train_pdes, train_batch = batch_of(mus[:N_TRAIN], u_ref[:N_TRAIN])
_, test_batch = batch_of(mus[N_TRAIN:], u_ref[N_TRAIN:])
classical = FEMClosureOperator(q1_space(N_COARSE), ClassicalSUPGTau(), stabilised_model)


# stage 1: xi_theta fitted alone to coth Pe - 1 / Pe (Projector, no solve)
key = scimba.random.key(SEED)
# square cells: a flow and its mirror across the diagonal have the same tau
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
fit = Projector(fit_model, feature_space, fit_sampler, optimizer="ENG")
key, fit = fit.project(
    key, feature_space, EPOCHS_OFFLINE, n_dl_colloc=int(features.shape[0])
)
tau_offline = tau.with_network(fit.space.models[0])
operator = FEMClosureOperator(q1_space(N_COARSE), tau_offline, stabilised_model)


# stage 2: fine-tuned through the solve (ContinuousBatchedProjector)
space = PhysicNOApproximationSpace(
    dims={"x": 2}, list_models=[operator], model_type="x"
)
sampler = TensorizedSampler([DomainSampler(domain)], bc=False, model_type="x")
projector = ContinuousBatchedProjector(
    train_pdes, space, sampler, optimizer="ENG", only_data=True
)
key, projector = projector.project(
    key,
    space,
    EPOCHS_THROUGH_SOLVE,
    n_models=N_TRAIN,
    n_colloc=1,
    n_dl_colloc=int(nodes.shape[0]),
)
tuned = projector.space.models[0]


# nonlinear SUPG: tau(u, grad u), trained end to end from the classical scheme
# (correction with a zero output layer: starts exactly at the stage-1 tau)
tau_nl = NonlinearSUPGTau.from_linear(
    tau_offline, N_FEATURES, (16, 16), key=scimba.random.key(SEED + 1),
    u_scale=U_SCALE,
)  # fmt: skip
operator_nl = FEMClosureOperator(
    q1_space(N_COARSE), tau_nl, stabilised_model, warm_start=ClassicalSUPGTau()
)
space_nl = PhysicNOApproximationSpace(
    dims={"x": 2}, list_models=[operator_nl], model_type="x"
)
projector_nl = ContinuousBatchedProjector(
    train_pdes, space_nl, sampler, optimizer="ENG", only_data=True
)
key, projector_nl = projector_nl.project(
    key,
    space_nl,
    EPOCHS_NONLINEAR,
    n_models=MODELS_PER_STEP_NL,
    n_colloc=1,
    n_dl_colloc=int(nodes.shape[0]),
)
tuned_nonlinear = projector_nl.space.models[0]
