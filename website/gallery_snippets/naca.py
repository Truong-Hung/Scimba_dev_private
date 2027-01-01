# Steady transonic Euler flow around a NACA0012 airfoil (M = 0.8, alpha = 1.25 deg)
# Gmsh mesh with a hole bounded by two splines (upper and lower surface),
# cells graded from 0.003 at the wall to 1.5 at the far-field circle
macro = macro_mesh_from_loops(
    ExactCircle(0.5, 0.0, 15.0), holes=[naca0012_surfaces()],
    order=1, mesh_size=mesh_size, smooth=True)
mesh = UnstructuredMesh.from_macro_mesh(macro, UnitSquareTensorized(dim=2, order=2))
mesh.label_boundary("airfoil", lambda x: np.linalg.norm(x, axis=-1) < 2.0)
mesh.label_boundary("farfield", lambda x: np.linalg.norm(x, axis=-1) >= 2.0)

# Euler equations, slip wall on the airfoil, free stream at the far field
model = AbstractPhysicalConservativeModel(EulerPDE(dim=2, gamma=1.4))
model.add_boundary_condition("airfoil", Wall())
model.add_boundary_condition("farfield", Dirichlet(lambda _x: W_INF))

# First-order finite volumes with the HLLC flux
scheme = FiniteVolumeScheme(model, VariablesFV(mesh, nb_variables=4), EulerHLLCFlux(1.4),
                            assemble_second_order=False, assemble_reaction=False,
                            assemble_source=False)

# Pseudo-time march with a local time step per cell, then a Newton-Krylov finish
w0 = xp.broadcast_to(W_INF, (mesh.n_cells_total, 4))
dofs, history = march_to_steady_state(scheme, w0, wave_speed, cfl=0.8, n_steps=30000)
solver = NewtonKrylov(tol=1e-6 * residual_norm(dofs), max_iter=10,
                      cg_solver="gmres:100", max_iter_linear=2)
solved = FiniteVolumeScheme.solve(scheme, dofsl_init=dofs, solver=solver)
