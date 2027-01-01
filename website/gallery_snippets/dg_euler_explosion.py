# Cylindrical explosion (Toro, sec. 17.1): Sod's data on a disc of radius 0.4,
#   W_t + div F(W) = 0,   W = (rho, rho v, E),   gamma = 1.4,   t = 0.25
mesh = cartesian_mesh([160, 160], quad_order=3, bounds=[(-1.0, 1.0)] * 2)
basis = AnalyticBasis(nb_basis=4, out_dim=4, mesh=mesh, basis_type="vec",
                      local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=1, out_dim=4))
variables = VariablesDG(basis=basis, nb_variables=4)

scheme = ExplicitTimeDiscreteDGscheme(
    spatial_weak_form_factory=EulerWeakForm(dim=2, gamma=1.4),  # -F(u) : grad v
    variables=variables,
    flux=HyperbolicFluxDG(EulerHLLCFlux(1.4), EulerPDE(dim=2, gamma=1.4)),  # FV HLLC on DG traces
    butcher_tableau=build_ssprk3_tableau(),
    dt=0.25 / 480,
    dirichlet=ambient,                               # the waves never reach the box
    artificial_viscosity=ArtificialViscosity(        # Persson-Peraire shock sensor
        wave_speed=euler_wave_speed_bound(1.4), nu0=0.5),
)
scheme.initialize(disc)
dofs0 = cell_average_initial_state(variables, disc)  # positive start in cut cells
dofs, _ = scheme.solve(dofs0, t0=0.0, nt=480, keep_history=False)
