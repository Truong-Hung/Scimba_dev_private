# Shallow water over an axisymmetric bump Z(x; mu), mu = (alpha, gamma, r0).
# The steady state is a rotating vortex with a closed form; a plain DG basis
# drifts away from it, an enriched basis nearly contains it.

# 1. A PINN prior (h, u)(x; mu) trained on the steady radial momentum balance
domain_x = Square2D([(-3, 3), (-3, 3)], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(domain_x),
                             UniformParametricSampler(domain_mu)], bc=False)
nn = MLP(in_size=5, out_size=2, hidden_sizes=[16] * 3, activation="tanh", key=key)
space = ApproximationSpace({"x": 2, "mu": 3}, [(nn, "vec", 2)], model_type="x_mu",
                           post_processing=post_processing)       # anchors (h, u)
model = SteadyShallowWater2D(domain_x, gravity=g, bathymetry=bathymetry_x_mu,
                             components=swirl_components, model_type="x_mu")
pinn = Projector(model, space, sampler, optimizer="ENG", linesearch="armijo")
key, pinn = pinn.project(key, space, 1000, 4000)      # natural gradient, 1000 epochs

# 2. A DG basis enriched with the prior: multiplicative on h, additive on Q
prior = make_prior_fn(pinn, mu_default, postprocess=swirl_postprocess)
mesh = cartesian_mesh(n_cells=[24, 24], quad_order=4, bounds=((-3, 3), (-3, 3)))
variables = make_variables(mesh, 1, 3, prior, "with_prior_mixed",
                           multiplicative_indices=(0,))

# 3. RK4 with a Rusanov flux, started at the discrete steady state
scheme = TimeDiscreteDGscheme(
    spatial_weak_form_factory=ShallowWater2DWeakForm(dim=2, gravity=g, bathymetry=bathymetry,
                                                     args=tuple(mu_default)),
    variables=variables,
    flux=LocalLaxFriedrichsFlux(*make_shallow_water_flux_fns_2d(g)),
    butcher_tableau=build_rk4_tableau(), dt=dt, dirichlet=steady_state,
    solver=NewtonKrylov(tol=1e-13, max_iter_linear=1),
)
dofs0 = scheme.initialize(steady_state)
dofs, history = scheme.solve(dofs0, t0=0.0, nt=nt)    # stays close to dofs0
