# Unsteady flow past a cylinder, Schaefer-Turek 2D-2 (Re = 100, vortex shedding):
#   u_t + (u . grad) u - nu Delta u + grad p = 0,  div u = 0
# Channel [0, 2.2] x [0.0, 0.41], cylinder of radius 0.05, parabolic inflow
# Curved Q2 mesh from Gmsh with nested refinements, Taylor-Hood Q2/Q1 spaces
channel = Channel(mesh_size=0.12, levels=3)           # velocity and pressure spaces

class NavierStokesInTime(ScimbaPytree):
    def __call__(self, t):                            # t -> weak form
        return NavierStokesWeakForm(dim=2, viscosity=nu)

class BoundaryData(ScimbaPytree):
    def __call__(self, t):                            # inflow ramped from rest
        u_max = 1.5 * smooth_step(t / ramp)
        return {"0/inlet": Inflow(u_max), "0/walls": zero_velocity, "0/cylinder": zero_velocity}

# One sweep [p, u]: Schur complement (Cahouet-Chabat), then a velocity V-cycle
mg = channel.velocity_multigrid(DampedJacobiSmoother(omega=0.5), coarse="smoother",
                                nu_pre=1, nu_post=1, nu_coarse=2)
preconditioner = BlockSchurPreconditioner(
    sweep=[P, U],
    inverses={U: MultigridInverse(mg, component=U),
              P: channel.schur_inverse("cahouet_chabat", stage_step_and_viscosity)})

solver = NewtonKrylov(max_iter=20, chord_steps=5, rebuild_preconditioner=True,
                      tol=tol, cg_solver="fgmres:20", preconditioner=preconditioner)

# TR-BDF2: stiffly accurate, the pressure is an algebraic component (mass weight 0)
scheme = TimeDiscreteFEschemeMultiSpace(
    NavierStokesInTime(), [channel.velocity, channel.pressure], build_tr_bdf2_tableau(),
    dt=1 / 120, dirichlet_factory=BoundaryData(), mass_weights=(1.0, 1.0, 0.0),
    solver=solver)

# Time loop in compiled chunks of steps; drag and lift from the residual
dofs, out = scheme.solve(dofs, t0, 20, observe=Observer(channel))
