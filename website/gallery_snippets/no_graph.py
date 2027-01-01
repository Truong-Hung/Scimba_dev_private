# Graph neural operator on a lopsided, non-convex domain (a notch in the wall):
# learn u_0 -> u(T) for a Gaussian that is advected and diffused. The truth is exact,
# u(T) is again a Gaussian, so only the architecture can be blamed.
# Training on the coarse level of a nested hierarchy of quadrilateral meshes (level 0),
# test on the four times finer level 1, never seen
hierarchy = lopsided_hierarchy(n_levels=2, mesh_size=0.13, ball_radii=(0.13, 0.2))
coarse, fine = hierarchy.levels

# 128 training samples: random Gaussian centre, width and amplitude
u0_train, uT_train, _ = make_dataset(key, 128, coarse, wall_tree)

# "gno" mode: each layer integrates a learned kernel over the ball B(x_i, r) of a
# PHYSICAL radius, with the mesh's own quadrature weights (an operator, not a mesh-bound
# network). The "gnn" mode uses the mesh edges as neighbourhood instead.
network = GraphNetwork(2, 1, 1, 16, 4, "gno", 0.2, "kernel", "mlp",
                       message_kwargs={"hidden_sizes": [32]}, key=key)
operator = GraphOperator(network, coarse)

projector = NOProjector(operator, (u0_train, uT_train), learning_rate=3e-3)
_, projector = projector.project(key, operator, 2000, batch_size=16)

# Same weights on the finer mesh: the ball keeps its radius and uses the finer weights
on_fine = GraphOperator(projector.operator.network, fine)
prediction = predict(on_fine, u0_fine)
