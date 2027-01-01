# 3D flow in a fusiform aneurysm (Re 100), stationary Navier-Stokes:
#   (u . grad) u - nu Delta u + grad p = 0,  div u = 0,  nu = 0.02
# Neither the inflow nor the outflow is given: only the no-slip on the wall and
# velocity measurements on 23 slices z = const (as in phase-contrast MRI)
domain = FusiformAneurysm3D()                    # R(z) = 1 + 0.6 exp(-((z - 5) / 1.25)^2)
points, velocities = reference.measurements(fraction=1.0, noise=0.0)

# One small MLP x -> (u, v, w, p), 5 x 16 (1220 parameters), input rescaled from
# the bounding box of the tube
nn = MLP(in_size=3, out_size=4, hidden_sizes=[16] * 5, key=key,
         embedding="box", domain_bounds=domain.bounds)
space = ApproximationSpace({"x": 3}, [(nn, "vec", 4)], model_type="x")

# Momentum and continuity inside, no-slip on the wall, slice data
wall = VelocityDirichletResidual(domain=domain.get_all_boundaries()["wall"], dim=3)
model = NavierStokesND(domain, dim=3, nu=0.02, mode="vec", bc_residuals={"wall": wall})
model.add_data_residual("data", CollocComponentsDataResidual(
    [0, 1, 2], model_type="x", data=(points, velocities)))
sampler = TensorizedSampler([DomainSampler(domain)], bc=True,
                            data_samplers=model.data_residuals)

# Natural gradient (ENG): a data-only warm-up, then data + physics
pinn = Projector(model, space, sampler, optimizer="ENG",
                 weights={domain.get_label(): [1.0] * 4,      # momentum, continuity
                          "wall": [10.0] * 3, "data": [1.0] * 3})
key, pinn = pinn.project(key, space, 1000, 2000, {"wall": 1000}, 0, 2000)
# Velocity error 2.7e-3 against a 3D Taylor-Hood FEM reference (51 764 DOFs),
# pressure 5.3e-3 (up to a constant); 20 % of the slices with 15 % noise: 7e-2
