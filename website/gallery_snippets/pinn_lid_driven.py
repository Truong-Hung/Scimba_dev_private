# Lid-driven cavity at Re = 2000, stationary Navier-Stokes:
#   (u . grad) u - nu Delta u + grad p = 0,  div u = 0,  nu = 5e-4
# The lid velocity sin^2(pi x) vanishes smoothly at the corners, so all four
# boundary conditions are enforced exactly (hard constraints), with no boundary loss
def post_processing(output, x):
    phi = x[0] * (1 - x[0]) * x[1] * (1 - x[1])         # zero on the four walls
    lift = xp.sin(xp.pi * x[0]) ** 2 * x[1]              # u = sin^2(pi x) at y = 1
    return xp.array([output[0] * phi + lift, output[1] * phi, output[2]])   # (u, v, p)

dx = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
model = NavierStokesND(dx, dim=2, nu=5e-4, mode="vec", bc_residuals={})

nn = MLP(in_size=2, out_size=3, hidden_sizes=[16] * 4, key=key)       # outputs (u, v, p)
space = ApproximationSpace({"x": 2}, [(nn, "vec", 3)], model_type="x",
                           post_processing=post_processing)
sampler = TensorizedSampler([DomainSampler(dx)], bc=False)

# Residuals of the two momentum equations and of the divergence, weighted 1, 1, 2
pinn = Projector(model, space, sampler, weights={"interior": [1.0, 1.0, 2.0]})
key, pinn = pinn.project(key, space, 500, 7000)       # epochs, collocation points

# Vorticity by exact automatic differentiation of the network
omega = u_field.curl("x")
