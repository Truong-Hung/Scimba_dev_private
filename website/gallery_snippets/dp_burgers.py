# Viscous Burgers equation with a source, solved in time by a discrete PINN:
#   u_t + (u^2 / 2)_x - sigma u_xx = f   on (0, 1) x (0, 1),   sigma = 0.01
# manufactured solution u = sin(2 pi x) exp(-t), u = 0 at x = 0 and x = 1
def post_processing(approx, x):
    return approx * x * (1.0 - x)                  # homogeneous Dirichlet, strongly

DOM_X = Segment1D((0.0, 1.0), is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")

# The same equation with two time schemes: explicit RK4 and implicit DIRK(4,5)
schemes = {
    "rk4": (build_rk4_tableau(), ViscousBurgers(DOM_X, (0, 1), rhs, sigma=0.01), None),
    "dirk_4_5": (build_dirk_4_5_tableau(), None, ViscousBurgers(DOM_X, (0, 1), rhs, sigma=0.01)),
}

nn = MLP(in_size=1, out_size=1, hidden_sizes=[12] * 3, key=key)
space = ApproximationSpace({"x": 1}, [(nn, "scalar", None)], model_type="x",
                           post_processing=post_processing)

for name, (tableau, explicit_pde, implicit_pde) in schemes.items():
    # One network per stage of each of the 10 time steps, 10 epochs each
    discrete_pinn = DiscretePINN(DOM_X, (0, 1), sampler, 1, 10, tableau, explicit_pde, implicit_pde)
    if first:                                        # fit u0 once
        key, discrete_pinn = discrete_pinn.initialize(key, space, f_init, 100, 500)
        space = discrete_pinn.space
    key, discrete_pinn = discrete_pinn.solve(key, space, 10, 500)
