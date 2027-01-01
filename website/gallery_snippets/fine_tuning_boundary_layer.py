# -eps Delta u + d_x1 u = f on (-1, 1)^2 with a boundary layer at x1 = 1; mu = log10(eps).
# 1) pre-train ONE network (x, mu) -> u on thick layers eps in [0.03, 0.3] (ENG);
# 2) specialise it to the thin layer eps = 0.015, OUTSIDE the range, by training
#    low-rank PiSSA adapters only.
BOX = [(float(np.log10(0.03)), float(np.log10(0.3)))]  # mu = log10(eps)
EPS_STAR = 0.015
MU_STAR = float(np.log10(EPS_STAR))
N_PRETRAIN = 500
N_FINE_TUNE = 100
CHUNK = 20
N_COLLOC = 2000
N_BC_COLLOC = 2000
WEIGHTS = {"interior": [1.0], "boundary": [40.0]}
PI = scimba.xp.pi


def exact_sol(xy, mu):
    x, y = xy[..., 0:1], xy[..., 1:2]
    eps = 10.0 ** mu[0]
    layer = (scimba.xp.exp((x - 1.0) / eps) - scimba.xp.exp(-2.0 / eps)) / (
        1.0 - scimba.xp.exp(-2.0 / eps)
    )
    return scimba.xp.cos(0.5 * PI * y) * (0.5 * (1.0 + x) - layer)


def f_rhs(xy, mu):
    grad = jax.grad(lambda z: exact_sol(z, mu)[0])(xy)
    hess = jax.hessian(lambda z: exact_sol(z, mu)[0])(xy)
    eps = 10.0 ** mu[0]
    return (-eps * (hess[0, 0] + hess[1, 1]) + grad[0])[None]


def diffusion(x, mu):
    return 10.0 ** mu[0] * scimba.xp.eye(2)


def advection(x, mu):
    return scimba.xp.array([1.0, 0.0])


def make_model(dx, mu_fixed=None):
    """Convection-diffusion model, parametric (``x_mu``) or at one fixed mu."""
    if mu_fixed is None:
        return GeneralElliptic(
            dx,
            model_type="x_mu",
            f_rhs=f_rhs,
            bc="weak",
            A=diffusion,
            b=advection,
            alpha=0.0,
            beta=1.0,
        )
    mu_f = scimba.xp.asarray([mu_fixed])
    return GeneralElliptic(
        dx,
        model_type="x",
        f_rhs=lambda xy: f_rhs(xy, mu_f),
        bc="weak",
        A=10.0**mu_fixed * scimba.xp.eye(2),
        b=lambda x: scimba.xp.array([1.0, 0.0]),
        alpha=0.0,
        beta=1.0,
    )


def rel_l2_error(space, mu, n=60):
    t = scimba.xp.linspace(-1.0, 1.0, n)
    xy = scimba.xp.stack(scimba.xp.meshgrid(t, t), -1).reshape(-1, 2)
    if space.dims.get("mu", 0):
        mus = scimba.xp.tile(scimba.xp.asarray([mu])[None, :], (xy.shape[0], 1))
        u = space.evaluate(xy, mus)
    else:
        u = space.evaluate(xy)
    ex = scimba.xp.stack([exact_sol(p, scimba.xp.asarray([mu]))[0] for p in xy])[
        :, None
    ]
    return float(scimba.xp.linalg.norm(u - ex) / scimba.xp.linalg.norm(ex))


def train_by_chunks(projector, key, n_epochs, mu):
    """Runs the projector by chunks; returns the error curve and the timings."""
    times, errors = [], []
    for _ in range(n_epochs // CHUNK):
        start = timeit.default_timer()
        key, projector = projector.project(
            key, projector.space, CHUNK, N_COLLOC, N_BC_COLLOC
        )
        times.append(timeit.default_timer() - start)
        errors.append(rel_l2_error(projector.space, mu))
    compile_time = max(times[0] - float(np.median(times[1:])), 0.0)
    run_time = float(np.sum(times)) - compile_time
    return key, projector, errors, run_time, compile_time

# Pre-training over the range of layer widths
dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
model = make_model(dx)
eng = second_order_options("ENG")

key = scimba.random.key(0)
key, key_net = scimba.random.split(key)
nn = MLP(in_size=3, out_size=1, hidden_sizes=[32, 32, 32], key=key_net)
space = ApproximationSpace({"x": 2, "mu": 1}, [(nn, "scalar", 3)], model_type="x_mu")
sampler = TensorizedSampler([DomainSampler(dx), UniformParametricSampler(BOX)], bc=True)
pre = Projector(model, space, sampler, optimizer="ENG", weights=WEIGHTS, **eng)
for _ in range(N_PRETRAIN // 100):
    key, pre = pre.project(key, pre.space, 100, N_COLLOC, N_BC_COLLOC)
base = pre.space

# Specialisation at the thin layer: a degenerate parameter box (every sampled mu is mu*)
point_sampler = TensorizedSampler(
    [DomainSampler(dx), UniformParametricSampler([(MU_STAR, MU_STAR)])], bc=True
)
adapted = fine_tune(base, "pissa", targets=None, key=key, r=4)
ft = Projector(
    model, adapted, point_sampler, optimizer="ENG", weights=WEIGHTS, **eng
)
key, ft, e, t, c = train_by_chunks(ft, key, N_FINE_TUNE, MU_STAR)
