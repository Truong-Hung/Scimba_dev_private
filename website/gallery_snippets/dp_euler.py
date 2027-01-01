# Sod shock tube for the 1D Euler equations, W = (rho, rho u, E), solved in time by a
# discrete PINN: one implicit Euler step = one network trained on the stage residual
#   W + dt d_x F(W) = W^n   (the initial discontinuity is smoothed by a tanh)
def post_processing(approx, x):
    # boundary states imposed strongly: linear interpolation + a correction vanishing at 0 and 1
    phi = x * (1.0 - x)
    rho = (1.0 - x) * RHO_L + x * RHO_R + phi * approx[..., 0:1]
    q = (1.0 - x) * Q_L + x * Q_R + phi * approx[..., 1:2]
    e = (1.0 - x) * E_L + x * E_R + phi * approx[..., 2:3]
    return scimba.xp.concatenate([rho, q, e], axis=-1)

DOM_X = Segment1D((0.0, 1.0), is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")
pde = SteadyEuler(main_domain=DOM_X, time_domain=(0.0, 0.2), gamma=1.4, bc="strong")

nn = MLP(in_size=1, out_size=3, hidden_sizes=[12] * 3, key=key)
space = ApproximationSpace({"x": 1}, [(nn, "vec", 3)], model_type="x",
                           post_processing=post_processing)

discrete_pinn = DiscretePINN(DOM_X, (0.0, 0.2), sampler, 3, 100,   # 100 time steps
                             build_implicit_euler_tableau(), None, pde)
# Fit the initial condition (smoothed Sod), then march: 10 natural-gradient epochs per step
key, discrete_pinn = discrete_pinn.initialize(key, space, f_init, 200, 1200)
key, discrete_pinn = discrete_pinn.solve(key, discrete_pinn.space, 10, 1200)
