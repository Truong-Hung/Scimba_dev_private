# U-Net as a learned time stepper for u_t - div(D grad u) = f on the unit square:
# the network learns one step of an implicit solver, (u^n, f) -> u^{n+1}.
# The training data is solved, not manufactured: Q1 finite elements with an
# L-stable SDIRK2 scheme, f a random mixture of three Gaussians per trajectory
variables = lagrange_space(
    cartesian_mesh(n_cells=(31, 31), quad_order=3, bounds=[(0.0, 1.0)] * 2), 1, by_logical=False)

def make_scheme(source, variables):
    return TimeDiscreteFEscheme(
        spatial_weak_form_factory=EllipticWeakForm(dim=2, A=diffusion, b=no_advection,
                                                   c=no_reaction, f=source),
        variables=variables, butcher_tableau=build_pareschi_russo_tableau(),
        dt=0.02, dirichlet=zero_dirichlet, solver=NewtonKrylov(tol=1e-10, max_iter=400))


history = solve_trajectories(variables, centers, amplitudes, sigmas)

# Training pairs: input [u^n, f], target the scaled increment u^{n+1} - u^n
grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (32, 32))
unet = UNet(grid, 2, 1, key, levels=3, base_channels=16, use_coordinates=True)
projector = DiscreteBatchedProjector(unet, (inputs_train, targets_train), learning_rate=2e-3)
_, projector = projector.project(key, unet, 400, batch_size=32)

# Rollout: the network is applied to its own output, 16 steps from u^0 = 0
u = u0
for _ in range(16):
    u = u + scale_du * projector.evaluate(stack(u, f))
