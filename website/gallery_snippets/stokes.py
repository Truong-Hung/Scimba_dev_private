# Stokes: -nu Delta u + grad p = f, div u = 0, u = 0 on the boundary
model = AbstractPhysicalWeakModel(dim=2)
model.add_weak_form("main", StokesWeakForm(dim=2, f=source, viscosity=1.0))
model.add_boundary_condition("0/boundary", Dirichlet(lambda x: xp.zeros(2)))

# Spline Taylor-Hood pair: C^1 cubic velocity, C^1 quadratic pressure
mesh = cartesian_mesh((32, 32), quad_order=5)
velocity = spline_derham_space(mesh, "h1", 3, regularity=1, out_dim=2)
pressure = spline_derham_space(mesh, "h1", 2)
scheme = EllipticSaddleScheme(model, [velocity, pressure])

# Block-triangular preconditioner: one multigrid V-cycle on the velocity block,
# the exact fast diagonalisation of the pressure mass for the Schur complement
hierarchy = build_hierarchy_structured(velocity_scheme, (32, 32), 4, coarse_blocks="galerkin")
mg = MG(hierarchy, ChebyshevSmoother(), nu_pre=2, nu_post=2)
inverses = {
    0: MultigridInverse.frozen_component(mg, scheme, scheme._initial_dofs(), 0),
    1: ScaledInverse(FastDiagonalisationInverse(pressure_mass_scheme), -1.0),
}
solver = LinearKrylov(
    tol=1e-8, cg_solver="fgmres", max_iter_linear=2000,
    preconditioner=BlockSchurPreconditioner(
        sweep=[1, 0], inverses=inverses, mode="gauss_seidel"),
)
dofs, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
