# Low-Mach (M = 0.05) multiscale Euler equations, Gresho vortex (exact steady state),
# solved in time by a discrete PINN: one network per time step, trained on the
# residual of the time-discretised equations
DOM_X = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
DOM_T = (0.0, 0.2)
sampler = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")

# Stiffness is carried by M, which multiplies the pressure gradient (1/M^2 grad p).
# The acoustic part is treated implicitly, the convective part explicitly (IMEX).
pde_full = SteadyEuler(main_domain=DOM_X, time_domain=DOM_T, gamma=1.4, M=0.05, p_background=P0, bc="strong")
pde_exp = SteadyExplicitMultiscaleEuler(main_domain=DOM_X, time_domain=DOM_T, gamma=1.4, M=0.05, p_background=P0, bc="strong")
pde_imp = SteadyImplicitMultiscaleEuler(main_domain=DOM_X, time_domain=DOM_T, gamma=1.4, M=0.05, p_background=P0, bc="strong")
schemes = {
    "implicit Euler": (build_implicit_euler_tableau(), None, pde_full),
    "IMEX Euler": (build_imex_euler_tableau(), pde_exp, pde_imp),
}

# Periodic MLP; the output is the perturbation (rho', u, v, p') of the state
nn = MLP(in_size=2, out_size=4, hidden_sizes=[16] * 3, key=key,
         embedding="periodic", periods=[1.0, 1.0], n_periodic_features=3)
space = ApproximationSpace({"x": 2}, [(nn, "vec", 4)], model_type="x",
                           post_processing=post_processing_w)

for name, (tableau, explicit_pde, implicit_pde) in schemes.items():
    discrete_pinn = DiscretePINN(DOM_X, DOM_T, sampler, 4, 20,   # 20 time steps
                                 tableau, explicit_pde, implicit_pde,
                                 exact_solution=exact_sol)
    if first:   # fit the initial condition once, then reuse the network
        key, discrete_pinn = discrete_pinn.initialize(key, space, f_init, 2000, 2500)
        space = discrete_pinn.space
    key, discrete_pinn = discrete_pinn.solve(key, space, 15, 2500)   # 15 epochs per step
