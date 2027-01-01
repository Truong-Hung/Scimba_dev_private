# Physics fine-tuning of a pre-trained FNO on ONE new input, with adapters.
# 1) pre-train on 128 (source, solution) pairs of -Delta u = f (supervised data loss);
# 2) fine-tune on a new, out-of-distribution source with the PHYSICS loss only (strong
#    residual -Delta u = f at collocation points, no solution given): only the spectral
#    Tucker adapters are trained.
N_GRID, N_MODES_FNO, CHANNELS, N_LAYERS = 32, 8, 8, 4
IN_MODES, OOD_MODES = (1, 2, 3), (3, 4, 5)
N_TRAIN, N_EPOCHS_PRE = 128, 600
N_COLLOC, N_EPOCHS = 200, 30

domain = HypercubeND([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
grid_data = GridData(2, HypercubeND([(0.0, 1.0), (0.0, 1.0)]), (N_GRID, N_GRID))
sensors = grid_data.grid.reshape(-1, 2)
side = scimba.xp.linspace(0.0, 1.0, 41)
EVAL = scimba.xp.stack(scimba.xp.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2)




class StrongLaplacianResidual(InteriorResidual):
    """``-Delta u = f`` pointwise (the sine series is smooth: autodiff to order 2)."""

    def __init__(self, domain, f_rhs=None, model_type="x"):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *variables):
        return -variables[0].laplacian("x")


class LaplacianStrong(AbstractPhysicalModel):
    """Strong residual, plus an optional data loss (pre-training only).

    No boundary residual: the sine basis makes the expansion vanish on it.
    """

    def __init__(self, main_domain, f_rhs=None, data=None, model_type="x"):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            main_domain.get_label(): StrongLaplacianResidual(
                main_domain, f_rhs, model_type
            )
        }
        if data is not None:
            self.add_data_residual(
                "data",
                CollocDataResidual(
                    size=1, model_type=model_type, data=data, batchable_args=False
                ),
            )


class UnbiasedProjection(ScimbaPytree):
    """``Q`` without bias, so that ``Q(0) = 0`` and ``u = 0`` on the boundary."""

    weight = trainable(True)

    def __init__(self, in_channels, out_channels, key):
        self.weight = scimba.random.normal(
            key, (in_channels, out_channels)
        ) / scimba.xp.sqrt(in_channels)

    def __call__(self, value):
        return value @ self.weight


def family(modes):
    """``(solution, source)`` of ``sum c_kl sin(k pi x) sin(l pi y)``, c as data."""
    mj = scimba.xp.asarray(np.asarray(modes))
    eig = scimba.xp.pi**2 * (mj[:, None] ** 2 + mj[None, :] ** 2)

    def basis(x):
        return (
            scimba.xp.sin(scimba.xp.pi * mj * x[0])[:, None]
            * scimba.xp.sin(scimba.xp.pi * mj * x[1])[None, :]
        )

    def solution(c, x):
        return scimba.xp.sum(c * basis(x))[None]

    def source(c, x):
        return scimba.xp.sum(c * eig * basis(x))[None]

    return solution, source


def draw(key, n, modes):
    """Series coefficients, decaying as ``1 / (k l)``."""
    mj = scimba.xp.asarray(np.asarray(modes))
    c = scimba.random.normal(key, (n, len(modes), len(modes)))
    return c / (mj[None, :, None] * mj[None, None, :])


def new_fno(key, scale):
    """A fresh ``PhysicInformedFNO`` in its approximation space."""
    key_net, key_projection = scimba.random.split(key)
    operator = PhysicInformedFNO(
        grid_data,
        1,
        1,
        key_net,
        channels=CHANNELS,
        n_modes=N_MODES_FNO,
        n_layers=N_LAYERS,
        basis="sine",
        input_scale=scale,
        projection=UnbiasedProjection(CHANNELS, 1, key_projection),
        final_channel_mlp=False,
        final_activation=False,
    )
    return PhysicNOApproximationSpace(
        dims={"x": 2}, list_models=[operator], model_type="x"
    )




def pretrain():
    """Returns ``(space, sampler, input_scale)``."""
    solution, source = family(IN_MODES)
    coeffs = draw(scimba.random.key(1), N_TRAIN, IN_MODES)
    models = [
        LaplacianStrong(
            domain,
            ParametricField(source, coeffs[i]),
            data=(
                sensors,
                scimba.vmap(functools.partial(solution, coeffs[i]))(sensors),
            ),
        )
        for i in range(N_TRAIN)
    ]
    scale = float(
        scimba.xp.std(
            scimba.xp.stack(
                [
                    scimba.vmap(f)(sensors)
                    for model in models
                    for f in interior_rhs_callables(model)
                ]
            )
        )
    )
    space = new_fno(scimba.random.key(0), scale)
    sampler = TensorizedSampler([DomainSampler(domain)], model_type="x", bc=False)
    projector = PhysicNOProjector(
        models,
        space,
        sampler,
        optimizer="Adam",
        learning_rate=3.0e-3,
        only_data=True,
        weights={"data": [1.0]},
    )
    _, projector = projector.project(
        scimba.random.key(2), space, N_EPOCHS_PRE, 32, n_colloc=0, n_bc_colloc=0,
        n_dl_colloc=sensors.shape[0],
    )  # fmt: skip
    return projector.space, sampler, scale




class NewInput:
    """One source of the family, its exact solution, and the model solving it."""

    def __init__(self, modes, seed=0):
        self.solution, self.source = family(modes)
        self.c = draw(scimba.random.key(1000 + seed), 1, modes)[0]
        self.reference = scimba.vmap(functools.partial(self.solution, self.c))(EVAL)
        self.fno_model = LaplacianStrong(domain, ParametricField(self.source, self.c))

    def fno_error(self, space):
        betas = space.get_intermediate_values(self.fno_model)
        values = Evaluator(self.fno_model, space).evaluate_variables(
            space, EVAL, *betas
        )
        return float(
            jnp.linalg.norm(values - self.reference) / jnp.linalg.norm(self.reference)
        )


def fine_tune_row(space, sampler, new_input, optimizer, **options):
    """Physics fine-tuning of an adapted space on ``new_input``.

    Returns:
        ``(n_theta, compile seconds, epoch seconds, final space)``.
    """
    projector = PhysicNOProjector(
        [new_input.fno_model], space, sampler, optimizer=optimizer, **options
    )
    counts = dict(n_colloc=N_COLLOC, n_bc_colloc=0, n_dl_colloc=0)
    keys = scimba.random.split(scimba.random.key(100), 2)
    start = timeit.default_timer()
    projector.project(keys[0], space, 1, 1, **counts)  # compilation, discarded
    compile_time = timeit.default_timer() - start
    start = timeit.default_timer()
    _, projector = projector.project(keys[1], space, N_EPOCHS, 1, **counts)
    jax.block_until_ready(jax.tree_util.tree_leaves(projector.space))
    run_time = timeit.default_timer() - start
    return projector.optimizer.n_theta, compile_time, run_time, projector.space

pre_space, sampler, scale = pretrain()
adapted = fine_tune(pre_space, None, spectral="spectral_tucker")

# One new input, out of the distribution (higher frequencies, a source ~ 10 times larger)
new_input = NewInput(OOD_MODES)
n_theta, c_time, r_time, final = fine_tune_row(
    adapted, sampler, new_input, "ENG", **second_order_options("ENG")
)
