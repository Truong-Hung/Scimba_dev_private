# Viscous Burgers (as the closure card), latent dimension 3:
# u = D(z), z = E(u) a convolutional autoencoder, dz/dt = F(z, mu) an MLP field (RK4)
N_CELLS, DT_FOM, STRIDE, R = 128, 0.005, 4, 3
DT, STEPS = STRIDE * DT_FOM, 160 // STRIDE
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT_FOM, 160, keep=STRIDE)

manifold = conv_autoencoder(
    space,
    R,
    scimba.random.key(0),
    levels=3,
    base_channels=4,
    free=problem.free(train_mus[0]),
)
field = LearnedReducedField(
    MLP(R + 2, R, [32, 32], activation="tanh", key=scimba.random.key(1)), R, 2
)
model = LearnedReducedModel(ManifoldCoders(problem, manifold, 2), field, DT, Rk4Flow)

# Stage 1: the autoencoder inside the neural operator, identity propagator
autoencoder = ReducedPhysicNO(
    model,
    None,
    DT,
    STEPS,
    mu_of,
    use_propagator=False,
    trainable={"encoder": True, "decoder": True},
)
operator = autoencoder.discrete_operator()
states = train.full().reshape(-1, train.full().shape[-1])
state_mus = scimba.xp.repeat(train_mus, train.full().shape[1], axis=0)
projector = DiscreteBatchedProjector(
    operator,
    (states, state_mus, states),
    "Adam",
    learning_rate=2e-3,
    schedule=CosineDecay(EPOCHS_1, 0.05),
)
_, projector = projector.project(scimba.random.key(0), operator, EPOCHS_1)
trained = projector.operator.no.rom.coders.manifold
coders = ManifoldCoders(problem, trained, 2)

# Stage 2: the latent field outside the neural operator, coders frozen,
# k-step latent rollouts of the encoded trajectories, k growing
latent = LearnedReducedModel(coders, field, DT, Rk4Flow).gated(propagator=True)
for rollout in ROLLOUTS:
    data = learned_rom_data(latent, train, rollout=rollout, losses=("latent",))
    projector = learned_rom_projector(latent, data, rollout=rollout)
    latent, projector = project_learned(projector, EPOCHS_2)

# Stage 3: end to end, the stage-2 field plugged into the neural operator,
# every slot open, loss = decoded trajectories against the FOM trajectories
stage3 = ReducedPhysicNO(
    LearnedReducedModel(coders, latent.propagator, DT, Rk4Flow),
    None,
    DT,
    STEPS,
    mu_of,
    trainable={"encoder": True, "propagator": True, "decoder": True},
)
operator = stage3.discrete_operator(keep="all")
u0, targets = train.full()[:, 0], train.full()[:, 1:]
projector = DiscreteBatchedProjector(
    operator,
    (u0, train_mus, targets),
    "Adam",
    learning_rate=1e-4,
    schedule=CosineDecay(EPOCHS_3, 0.1),
)
_, projector = projector.project(scimba.random.key(0), operator, EPOCHS_3)
final = projector.operator.no.rom
