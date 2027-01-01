# Rayleigh-Taylor instability (Liska and Wendroff 2003): heavy fluid (rho = 2)
# above light fluid (rho = 1), interface y = 1/2 + 0.01 cos(6 pi x), gravity 0.1
def initial_condition(x):
    eta = 0.5 + 0.01 * xp.cos(6.0 * np.pi * x[0])
    heavy = x[1] >= eta
    rho = xp.where(heavy, 2.0, 1.0)
    p = xp.where(heavy, 2.4 + 0.2 * (1.0 - x[1]),  # hydrostatic, p = 2.4 at y = 1
                 2.4 + 0.2 * (1.0 - eta) + 0.1 * (eta - x[1]))
    return euler_conserved(rho, xp.zeros(2), p, 1.4)

# 100 x 400 cells on half of the mushroom, one Gauss point per face
mesh = cartesian_mesh([100, 400], quad_order=1, bounds=[(0.0, 1 / 6), (0.0, 1.0)])

# Euler equations with gravity (a state-dependent source), reflecting walls
model = AbstractPhysicalConservativeModel(
    EulerPDE(dim=2, gamma=1.4, gravity=(0.0, -0.1)))
for side in ("west", "east", "south", "north"):
    model.add_boundary_condition(side, Wall())

# Second-order finite volumes: HLLC flux, MUSCL reconstruction of the primitive
# variables (least-squares gradients, monotonized central limiter)
spatial = FiniteVolumeScheme(
    model, VariablesFV(mesh, nb_variables=4), EulerHLLCFlux(1.4),
    assemble_second_order=False, assemble_reaction=True, assemble_source=False,
    reconstruction=MUSCLReconstruction(MCLimiter(), variables="primitive"))

# Heun's method (SSPRK2) to t = 8.5, CFL 0.6
nt = 10 * round(8.5 / (0.6 / (2.3 * (600 + 400))) / 10)
scheme = TimeDiscreteFVscheme(spatial, build_rk2_tableau(), dt=8.5 / nt)
averages = VariablesFV(cartesian_mesh([100, 400], quad_order=2,
                                      bounds=[(0.0, 1 / 6), (0.0, 1.0)]),
                       nb_variables=4).projector(scimba.vmap(initial_condition))
w = scheme.solve_final(averages, t0=0.0, nt=nt)
