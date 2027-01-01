# Viscous Burgers u_t + u u_x - nu u_xx = 0, u(0) = a sin(pi x), mu = (a, nu):
# POD-Galerkin ROM (r = 4) with a learned closure dz/dt = F_r(z, mu) + c(z, mu)
def build(space, mu, t):
    form = NLEllipticWeakForm(dim=1, A=Viscosity(mu), b=velocity)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )

N_CELLS, DT_FOM, STRIDE, R = 128, 0.005, 4, 4
DT, STEPS = STRIDE * DT_FOM, 160 // STRIDE
mesh = cartesian_mesh(n_cells=(N_CELLS,), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = TimeProblem(build, initial_state, space)
train = TimeSnapshots.compute(
    problem, train_mus, 0.0, DT_FOM, 160, keep=STRIDE, store_rhs=True
)

# POD-Galerkin ROM (ECSW), and the same model as a neural operator
basis = TimePOD(r=R, space=space).build(train)
rom = ReducedModel.build(problem, basis, train, time_stride=2)
flow_options = {"newton_iter": 3}
galerkin = ReducedPhysicNO(
    rom, ImplicitEulerFlow, DT, STEPS, mu_of, flow_options=flow_options
)

# Stage 1, offline: the closure fitted on the projected missing term E(F(u)) - F_r(E(u))
closure = LearnedReducedField(
    MLP(R + 2, R, [32], activation="tanh", key=scimba.random.key(0)), R, 2
)
offline = rom.learned(
    LearnedClosure(rom.field, closure), DT, ImplicitEulerFlow, **flow_options
)
data = learned_rom_data(offline, train, losses=("derivative",))
offline, projector = project_learned(learned_rom_projector(offline, data), EPOCHS_1)

# Stage 2, end to end: the closed ROM as a neural operator, propagator open,
# loss = decoded ROM trajectory against the FOM trajectory, over all simulations
no = ReducedPhysicNO(offline, None, DT, STEPS, mu_of, trainable={"propagator": True})
operator = no.discrete_operator(keep="all")
u0 = train.full()[:, 0]
targets = train.full()[:, 1:]
projector = DiscreteBatchedProjector(operator, (u0, train_mus, targets), "ENG")
_, projector = projector.project(scimba.random.key(0), operator, EPOCHS_2)
fine_tuned = projector.operator.no.rom
