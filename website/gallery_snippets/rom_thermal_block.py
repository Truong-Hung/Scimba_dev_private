# Thermal block: -div(mu_b grad u) = 0 on the unit square, nine conductivities
# mu_b in [0.1, 10] on a 3x3 grid of blocks; Q2 FEM on 20x20 cells (1681 DOFs)
class BlockConductivity(ScimbaPytree):
    def __init__(self, mu):                  # mu is a leaf: a batch of mu is one program
        self.mu = scimba.xp.asarray(mu)
    def __call__(self, x):
        b = scimba.xp.clip(scimba.xp.floor(3 * x), 0, 2).astype(int)
        return self.mu[b[0] + 3 * b[1]] * scimba.xp.eye(2)

def build(space, mu):                        # the (unsolved) scheme of one parameter
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", EllipticWeakForm(dim=2, A=BlockConductivity(mu), f=no_source))
    model.add_boundary_condition("north", Dirichlet(zero))
    model.add_boundary_condition("south", Neumann(one))
    model.add_boundary_condition("east", Neumann(zero))
    model.add_boundary_condition("west", Neumann(zero))
    return EllipticFEscheme(model, space)

space = lagrange_space(cartesian_mesh(n_cells=(20, 20), quad_order=5), 2, by_logical=False)

# Full-order solver: CG preconditioned by a multigrid rebuilt for each parameter
solver = LinearKrylov(tol=1e-12, preconditioner=per_solve(MG(hierarchy, setup=False)))
problem = ParametricProblem(build, shared=space, solver=solver)

# Snapshots: one batched full-order solve over 60 training parameters
train_mus = scimba.xp.asarray(10.0 ** rng.uniform(-1, 1, (60, 9)))
S = problem.snapshots(train_mus)

# POD basis of 16 modes, Galerkin reduced model, batched reduced solves
basis = POD(r=16, space=space).build(S)
rom = LinearROM.build(problem, basis, train_mus)
u_rom = rom.field(rom.solve_batch(test_mus), test_mus).dofs()
u_fom, report = problem.solve_batch(test_mus)
