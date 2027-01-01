# Plane linear elasticity on the unit square, parameters mu = (E, nu) in [1, 10] x [0.05, 0.45]
def build(space, mu):                      # the (unsolved) scheme of one parameter
    young, nu = mu[0], mu[1]
    form = LinearElasticityWeakForm(
        dim=2, f=gravity,
        mu=young / (2.0 * (1.0 + nu)),
        lam=young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("interior", form)
    model.add_boundary_condition("west", Dirichlet(zero))        # clamped
    model.add_boundary_condition("east", Neumann(traction))      # loaded
    model.add_boundary_condition("south", Neumann(zero))
    model.add_boundary_condition("north", Neumann(zero))
    return EllipticFEscheme(model, space)

# Q1 vector space on 20x20 cells
space = lagrange_space(cartesian_mesh(n_cells=(20, 20), quad_order=3), 1, 2,
                       basis_type="field", by_logical=False)

# Full-order solves: CG preconditioned by a multigrid rebuilt for each parameter
solver = LinearKrylov(tol=1e-12, preconditioner=per_solve(MG(hierarchy, setup=False)))
problem = ParametricProblem(build, shared=space, solver=solver)

# 20 snapshots, then a basis shared by both components: 4 scalar POD modes
# (8 reduced unknowns), and the Galerkin reduced model
S = problem.snapshots(train_mus)
basis = POD(r=4, space=space).build(S)
rom = LinearROM.build(problem, basis, train_mus)

u_rom = rom.field(rom.solve_batch(test_mus), test_mus).dofs()   # 10 new parameters, one program
u_fom, report = problem.solve_batch(test_mus)
