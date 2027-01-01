# Physics-informed FNO for -Delta u = f on the unit square, u = 0 on the boundary,
# f a random sum of sines (256 training and 64 test sources). The loss adds a STRONG
# residual -Delta u = f at random collocation points to data at 200 sensors.
# A spectral series is differentiated to any order by autodiff, so the residual is
# computable, and a sine basis makes u = 0 on the boundary exactly.
class StrongLaplacianResidual(InteriorResidual):
    def construct_residual(self, *variables):
        return -variables[0].laplacian("x")

operator = PhysicInformedFNO(
    grid_data, n_fields, 1, key_net,                 # source encoded on a 32x32 grid
    channels=CHANNELS, n_modes=N_MODES_FNO, n_layers=N_LAYERS, basis="sine",
    input_scale=INPUT_SCALE,
    projection=UnbiasedProjection(CHANNELS, 1, key_projection),   # no bias: Q(0) = 0
    final_channel_mlp=False, final_activation=False)
space = PhysicNOApproximationSpace(dims={"x": 2}, list_models=[operator], model_type="x")

# Stage 1: data only (Adam, 1200 epochs)
data_projector = PhysicNOProjector(train_models, space, sampler, optimizer="Adam",
                                   learning_rate=3e-3, only_data=True, weights={"data": [1.0]})
key, data_projector = data_projector.project(key, space, 1200, 32, n_colloc=0, n_bc_colloc=0,
                                             n_dl_colloc=200)

# Stage 2: data + strong residual at 4000 collocation points (600 epochs)
projector = PhysicNOProjector(train_models, data_projector.space, sampler, optimizer="Adam",
                              learning_rate=3e-3,
                              losses={interior_label: (ScimbaMSE(1e-2),), "data": (ScimbaMSE(1.0),)})
key, projector = projector.project(key, data_projector.space, 600, 32, n_colloc=4000,
                                   n_bc_colloc=0, n_dl_colloc=200)
