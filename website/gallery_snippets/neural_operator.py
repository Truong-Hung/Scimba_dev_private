# Operator learning for -Delta u = f_mu on the unit disk, f_mu a moving Gaussian source
# Reference data: finite elements on the disk, 256 + 64 PDEs solved in one batch
mus = MU_LOW + scimba.random.uniform(key, (320, N_MU)) * (MU_HIGH - MU_LOW)
exact = reference_values(mus, sensors)               # (320, n_points, 1) FEM solutions
models = [LaplacianOnDisk(disk, mu, (sensors, exact[i])) for i, mu in enumerate(mus)]

# A disk is not a uniform grid: the elliptical grid map straightens it onto the
# unit square (closed form, smooth, with no singular centre), the spectral layers
# work on the latent square, and the geometry lives in the map
square_to_disk = lambda y: R * xp.stack([u * xp.sqrt(1 - v**2 / 2), v * xp.sqrt(1 - u**2 / 2)], -1)

latent_grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (32, 32))
operator = GeoFNO(
    latent_grid, 1, 1, key,                          # source in, solution out
    deformation=InvertibleFunction(disk_to_square, square_to_disk),
    sample_points=sensors, sample_area=sensor_area,
    channels=8, n_modes=16, n_layers=4, basis="sine",
    projection=UnbiasedProjection(8, 1, key),        # no bias: Q(0) = 0 keeps u = 0 on the circle
)

# Training on the FEM data: Adam, 1200 epochs, batches of 32 PDEs
space = PhysicNOApproximationSpace(dims={"x": 2}, list_models=[operator], model_type="x")
projector = PhysicNOProjector(train_models, space, sampler, optimizer="Adam",
                              learning_rate=3e-3, only_data=True, weights={"data": [1.0]})
_, projector = projector.project(key, space, 1200, 32, n_dl_colloc=n_sensors)
u_pred = projector.evaluate(test_models[0], plot_points)   # compare with the FEM field
