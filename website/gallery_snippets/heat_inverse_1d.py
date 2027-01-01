# du/dt - (k(x) u_x)_x = 0 on [0, 1], u = 0 on the boundary: recover k(x) from noisy
# readings of u at ten times. The data come from a FINE FEM solve at the true k.
ORDER = 2
N_CELLS, NT = 20, 100  # the inversion
N_CELLS_REF, NT_REF = 80, 400  # the data
T_FINAL = 0.1
N_OBS_TIMES = 10  # t = 0.01, 0.02, ..., 0.1
X_OBS = np.linspace(0.025, 0.975, 39)[:, None]
NOISE = 1e-3
N_EPOCHS = 400


def u0(x):
    pi = scimba.xp.pi
    return (
        scimba.xp.sin(pi * x)
        + 0.5 * scimba.xp.sin(3 * pi * x)
        + 0.25 * scimba.xp.sin(5 * pi * x)
    )


def k_true(x):
    return 1.0 + 0.8 * scimba.xp.exp(-((x - 0.6) ** 2) / (2 * 0.1**2))


def positive(*args):
    """softplus: the diffusivity stays positive whatever the weights."""
    return scimba.nn.softplus(args[0])


class VariableDiffusionWeakForm(AbstractWeakForm):
    """du/dt - (k u_x)_x = 0, k an approximation space (learned)."""

    def __init__(self, dim: int, k: ApproximationSpace):
        super().__init__(dim=dim)
        self.k = k

    def bilinear_form(self, u, v):
        k = self.get_fields()["k"]
        return k * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v * 0.0


def make_variables(n_cells: int) -> VariablesFE:
    mesh = cartesian_mesh(n_cells=[n_cells], quad_order=ORDER + 2)
    return lagrange_space(mesh, ORDER, by_logical=False)


def make_scheme(weak_form, variables, nt) -> TimeDiscreteFEscheme:
    return TimeDiscreteFEscheme(
        spatial_weak_form_factory=weak_form,
        variables=variables,
        butcher_tableau=build_implicit_euler_tableau(),
        dt=T_FINAL / nt,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )


def observe(scheme, nt, dofsl_init):
    """(N_OBS_TIMES, n_obs): the solution at X_OBS at the observation times."""
    _, history = scheme.solve(dofsl_init, t0=0.0, nt=nt, no_tqdm=True)
    every = nt // N_OBS_TIMES
    readings = []
    for step in range(every, nt + 1, every):
        reader = copy.copy(scheme.variables)
        reader.dofsl = history[step]
        readings.append(reader.evaluate(scimba.xp.asarray(X_OBS))[:, 0])
    return scimba.xp.stack(readings)


# The data: a fine solve at the true k, plus noise.
reference = make_scheme(
    EllipticWeakForm(dim=1, A=lambda x: k_true(x) * scimba.xp.eye(1)),
    make_variables(N_CELLS_REF),
    NT_REF,
)
clean = np.asarray(observe(reference, NT_REF, reference.initialize(u0)))
rng = np.random.default_rng(0)
data = scimba.xp.asarray(clean + NOISE * rng.standard_normal(clean.shape))
data_norm = float(np.mean(clean**2))

# The inversion: k_theta = softplus(MLP(x)) on the coarse scheme.
network = MLP(in_size=1, out_size=1, hidden_sizes=[16, 16], key=scimba.random.key(0))
k_space = ApproximationSpace(
    {"x": 1}, [(network, "scalar", None)], post_processing=positive
)
variables = make_variables(N_CELLS)
dofsl_init = make_scheme(
    VariableDiffusionWeakForm(dim=1, k=k_space), variables, NT
).initialize(u0)


def misfit(scheme: TimeDiscreteFEscheme):
    """Relative mean-square misfit over every observation time and point."""
    return scimba.xp.mean((observe(scheme, NT, dofsl_init) - data) ** 2) / data_norm


# L-BFGS on the scheme itself: the network weights are the only active parameters,
# and scimba.grad goes through the 100 implicit steps (one adjoint solve per step).
scheme = make_scheme(VariableDiffusionWeakForm(dim=1, k=k_space), variables, NT)
optimizer = optimize_pytree(
    ScimbaLBfgs,
    scheme,
    misfit,
    partition=auto_partition,
    combine=auto_combine,
    learning_rate=1.0,
)


@scimba.jit
def step(scheme, optimizer):
    losses, scheme, optimizer = optimizer.update(scheme, {})
    return losses["total"], scheme, optimizer


for epoch in range(N_EPOCHS):
    loss, scheme, optimizer = step(scheme, optimizer)
