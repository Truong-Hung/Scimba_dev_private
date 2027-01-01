# Gradient-flow ROM of Allen-Cahn, u_t = eps^2 laplace u - (u^3 - u): the reduced model
# carries a reduced energy E_r (ECSW potential) and the reduced field is -grad E_r.
# 1. The PDE: the diffusion eps^2 I and the reaction (u^2 - 1) u of the weak form.
class EpsSquared(ScimbaPytree):
    """``eps^2 I`` (``eps = mu[0]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return self.mu[0] ** 2 * scimba.xp.eye(2)


def double_well(x, u):
    """``u^2 - 1``: with the term ``c u v``, the reaction ``(u^3 - u) v``."""
    return u[0] * u[0] - 1.0


def zero(x):
    return scimba.xp.zeros(1)


def build(space, mu, t):
    form = NLEllipticWeakForm(dim=2, A=EpsSquared(mu), c=double_well)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )


def initial_state(space, mu):
    """``a sin(pi x) sin(pi y)`` at the DOFs."""
    x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))
    return mu[1] * scimba.xp.asarray(np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]))


# 2. The space (Q1 on 8x8 cells), the FOM trajectories (RK4, 60 steps of 0.005)
# of 6 training and 3 unseen parameters.
mesh = cartesian_mesh(n_cells=(8, 8), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = TimeProblem(build, initial_state, space)

DT, STEPS = 0.005, 60
low, high = [0.1, 0.6], [0.3, 1.2]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (6, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (3, 2)))
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT, STEPS, flow=Rk4Flow)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS, flow=Rk4Flow)


# 3. The gradient-flow ROM: a time POD of r modes and the ECSW of the residual
# (the only hyper-reduction that keeps a potential).
def build_rom(r):
    basis = TimePOD(r=r, space=space).build(train)
    return ReducedModel.build(
        problem,
        basis,
        train,
        structure="gradient_flow",
        time_stride=2,
        return_report=True,
    )


def relative_error(rom, z):
    u = np.asarray(rom.decode_states(z, test_mus))
    ref = np.asarray(test.full())
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


RS = (2, 4, 6)
errors, entities = [], []
for r in RS:
    rom, report = build_rom(r)
    flow = rom.flow(Rk4Flow, DT, structured=True)
    z = rom.trajectories(flow, test_mus, 0.0, DT, STEPS)
    errors.append(relative_error(rom, z))
    entities.append(report["entity_programs"])

# 4. The reduced energy along the trajectories of the r = 6 model: it decreases
# at every step, for two flows.
rom, _ = build_rom(6)
times = DT * np.arange(STEPS + 1)


@jax.jit
def energies(model, z, mus, times):
    def one(traj, mu):
        return jax.vmap(lambda t, s: model.energy(t[None], s, mu)[0])(times, traj)

    return jax.vmap(one)(z, mus)


curves = {}
for flow_cls in (ExplicitEulerFlow, Rk4Flow):
    flow = rom.flow(flow_cls, DT, structured=True)
    z = rom.trajectories(flow, test_mus, 0.0, DT, STEPS)
    energy = np.asarray(energies(rom, z, test_mus, scimba.xp.asarray(times)))
    curves[flow_cls.__name__] = energy

# 5. The field of the energy is the Galerkin field.
vf_space = rom.vector_field_space()
field = vf_space.create_variables()[0]
z0 = scimba.xp.asarray(0.5 * np.random.default_rng(0).standard_normal(rom.n_reduced))
t = scimba.xp.asarray([0.02])
mu = test_mus[0]
structured = np.asarray(field(vf_space, t, z0, mu))
galerkin = np.asarray(rom.field(t, z0, mu))
