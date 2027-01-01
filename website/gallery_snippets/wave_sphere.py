# Linearized Euler (wave) equation on the unit sphere:
#   p_t + c^2 div_s u = 0,   u_t + grad_s p = 0,   Gaussian pressure pulse at (1, 0, 0)
class LinearizedEulerSurfaceWeakForm(AbstractWeakForm):
    def __init__(self, dim=3, speed=1.0):
        super().__init__(dim=dim)
        self.speed = float(speed)

    def bilinear_form(self, u, v):
        pressure, *velocity = u.components()
        q, *w = v.components()
        # gradient("x") is the tangential gradient: on a manifold the basis is
        # differentiated through the pseudo-inverse of the cell Jacobian
        pressure_term = -(self.speed**2) * q.gradient("x").dot(ParamVecFunction.cat(velocity))
        velocity_terms = [g * w_i for g, w_i in zip(pressure.gradient("x").components(), w)]
        return ParamVecFunction.cat([pressure_term, *velocity_terms])

    def linear_form(self, v):
        return ParamVecFunction.cat([v_i * 0.0 for v_i in v.components()])

def initial_state(x):
    pressure = xp.exp(-(1.0 - x[0]) / 0.15**2)
    return xp.concatenate([pressure[None], xp.zeros(3)])

# The surface is the mesh: a cubed sphere of curved Q2 cells, 3-D coordinates
mesh = cubed_sphere(n=24, order=2, radius=1.0)
variables = lagrange_space(mesh, 2, 4, basis_type="vec", dof_map=UnstructuredLagrangeDofMap)

scheme = TimeDiscreteFEscheme(
    spatial_weak_form_factory=LinearizedEulerSurfaceWeakForm(3, 1.0),
    variables=variables,
    butcher_tableau=build_crank_nicolson_tableau(),     # keeps the energy
    dt=0.01, dirichlet=None,
    solver=NewtonKrylov(cg_solver="bicgstab", max_iter=10, tol=1e-12),
)
state = scheme.initialize(initial_state)
state, _ = scheme.solve(state, t0=0.0, nt=120)
