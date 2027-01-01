# 2D Riemann problem, Lax-Liu configuration 3 (four shocks), t = 0.3
#   W_t + div F(W) = 0  on [0, 1]^2,   W = (rho, rho v, E),   gamma = 1.4
mesh = cartesian_mesh([128, 128], quad_order=3)
basis = AnalyticBasis(nb_basis=4, out_dim=4, mesh=mesh, basis_type="vec",
                      local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=1, out_dim=4))
variables = VariablesDG(basis=basis, nb_variables=4)

scheme = ExplicitTimeDiscreteDGscheme(
    spatial_weak_form_factory=EulerWeakForm(dim=2, gamma=1.4),
    variables=variables,
    flux=HyperbolicFluxDG(EulerHLLCFlux(1.4), EulerPDE(dim=2, gamma=1.4)),
    butcher_tableau=build_ssprk3_tableau(),
    dt=dt,                                             # CFL, Zhang-Shu and viscous bounds
    boundary_conditions={"boundary": Transmissive()},  # ghost state = interior trace
    artificial_viscosity=ArtificialViscosity(          # flagged shock cells only
        wave_speed=euler_wave_speed_bound(1.4), nu0=0.5, kappa=0.5),
    limiter=euler_positivity_limiter(1.4),             # rho, p >= 1e-13 after every stage
)
dofs0 = scheme.initialize(four_quadrants)              # L2 projection, limited at t0
dofs, _ = scheme.solve(dofs0, t0=0.0, nt=nt, keep_history=False)
