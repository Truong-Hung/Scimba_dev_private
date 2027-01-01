# Mesh: curved Q2 quads of a square with a circular hole, refined into nested levels
macro = macro_mesh_from_loops(square_corners, holes=[ExactCircle(2.5, 2.5, 1.8)],
                              order=2, mesh_size=0.6)
coarse = UnstructuredMesh.from_macro_mesh(macro, quad)
coarse.label_boundary("south", lambda x: x[:, 1] < tol)   # clamped
coarse.label_boundary("north", lambda x: x[:, 1] > L - tol)  # loaded
meshes = unstructured_mesh_hierarchy(coarse, 3)

# Total potential Pi(u) = int W(F) - rho_0 J b.u + int_top |cof(F) N| g.u
def bulk_energy(params, x, u, grad):
    F = xp.eye(2) + grad
    return NeoHookean(mu, lam)(F) - rho0 * xp.linalg.det(F) * xp.dot(gravity, u)

def top_energy(params, x, n, u, grad):
    F = xp.eye(2) + grad
    cofactor = xp.linalg.det(F) * xp.linalg.inv(F).T
    return xp.linalg.norm(cofactor @ n) * params["t"] * u[1]

class HyperelasticTunnel(AbstractPhysicalWeakModel):
    def __init__(self, t):
        super().__init__(dim=2)
        self.weak_forms = {"interior": EnergyWeakForm(2, ParametricField(bulk_energy, {}))}
        self.boundary_conditions = {
            "south": Dirichlet(free),
            "north": EnergyBoundaryWeakForm(ParametricField(top_energy, {"t": t})),
            "hole": Neumann(free, dim=2),
        }

# Newton-Krylov preconditioned by a geometric multigrid
newton = NewtonKrylov(
    cg_solver="fgmres:30", max_iter=25,
    preconditioner=per_solve(MG(hierarchy, ChebyshevSmoother(), setup=False)),
    rebuild_preconditioner=True,
)
solve = lambda t, dofs=None: EllipticFEscheme.solve_pure(
    at_load(scheme, HyperelasticTunnel(t)), dofsl_init=dofs, solver=newton)

# Load continuation: the load is raised step by step, each Newton solve
# starting from the previous solution; steps are refused and halved on failure
path = natural_continuation(solve, 0.0, 3.5e5, step=3.5e5 / 99,
                            max_step=3.5e5 / 25, min_step=100.0)
