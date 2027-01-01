# Domain-decomposition PINN (FBPINN): -Delta u = f on the unit disk, u = sin(pi r^2)
# The disk is split into the 5 cells of an O-grid macro mesh (a central square and
# four curved petals); each subdomain has its own small network, and smooth window
# functions built from the macro cells glue the sub-networks together
mesh = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1)
window_function, n_subdomains, _ = make_mesh_window_function(mesh, overlap=1.5)

networks = [MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=key)
            for _ in range(n_subdomains)]
space = FiniteBasisApproximationSpace(
    {"x": 2}, [(networks, "scalar", None)],
    window_function=window_function, model_type="x",
    post_processing=lambda approx, xy: approx * (1.0 - xy[0:1] ** 2 - xy[1:2] ** 2))  # u = 0 on the circle

dx = Disk2D([0.0, 0.0], 1.0, is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], model_type="x", bc=False)
model = LaplacianDirichletND(dx, f_rhs, model_type="x", bc="strong")

# Natural gradient descent on the residual; the same problem is first solved by a
# single network of the same kind, to compare
pinn = Projector(model, space, sampler, linesearch="armijo")
key, pinn = pinn.project(key, space, 300, 1000)        # epochs, collocation points
