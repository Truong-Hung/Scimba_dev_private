# Gray-Scott reaction-diffusion on a periodic square, stiff reactions (c = 1000):
#   u_t = eps1 Delta u + b1 (1 - u) - c1 u v^2,   v_t = eps2 Delta v - b2 v + c2 u v^2
mesh = cartesian_mesh(n_cells=(24, 24), quad_order=5, bounds=((-1, 1), (-1, 1)))
basis = AnalyticBasis(nb_basis=9, out_dim=2, mesh=mesh, basis_type="vec",
                      local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=2, out_dim=2))
variables = VariablesDG(basis=basis, nb_variables=2)   # u and v on one DG space

scheme = TimeDiscreteDGscheme(
    spatial_weak_form_factory=GrayScottWeakForm(dim=2, D_u=0.2, D_v=0.1,
                                                b1=40.0, b2=100.0, c1=1000.0, c2=1000.0),
    variables=variables,
    flux=DiagonalSIPGFlux(sigma=12, h=1.0 / 12),     # one diffusivity per component
    butcher_tableau=build_pareschi_russo_tableau(),  # L-stable 2-stage SDIRK
    dt=1e-2,
    scheme_cls=PeriodicEllipticDGscheme,             # glues the square into a torus
    solver=NewtonKrylov(max_iter=30, tol=1e-10, cg_solver="bicgstab",
                        preconditioner=BlockJacobiPreconditioner()),
)
dofs0 = scheme.initialize(u0v0)                      # two Gaussian blobs
dofs, history = scheme.solve(dofs0, t0=0.0, nt=40)
