# Time-harmonic Maxwell scattering by a perfectly conducting disk, k0 = 10 pi:
#   curl curl E - k0^2 E = 0 in the square minus the disk, n x E = 0 on the disk,
#   impedance condition on the square, plane wave E_inc = (0, exp(i k0 x))
macro = macro_mesh_from_loops(square, holes=[ExactCircle(0.0, 0.0, 0.4)],
                              order=2, mesh_size=mesh_size)   # graded Q2 cells
meshes = mesh_hierarchy(macro, n_levels=3)                    # nested 1-to-4 refinements

def model(shift, outer_condition):
    pde = AbstractPhysicalWeakModel(dim=2)
    pde.add_weak_form("main", MaxwellWeakForm(k0, shift=shift))
    pde.add_boundary_condition("obstacle", Dirichlet(zero))
    pde.add_boundary_condition("outer", outer_condition)
    return pde

# Nedelec_2 space, real and imaginary parts as two fields
def shifted_scheme(level_macro):
    mesh = labelled_mesh(level_macro)          # "obstacle" and "outer" sides
    variables = VariablesVectorElement(basis=nedelec_basis(mesh, order=2), nb_variables=2,
                                       n_fields=2, dof_map=UnstructuredFaceDofMap)
    return EllipticFEscheme(model(SHIFT, MaxwellImpedance(k0, incident=incident)), variables)

# FGMRES preconditioned by one V-cycle of a multigrid on the shifted operator,
# with a Hiptmair smoother (relaxation in the H(curl) space and its potentials)
hierarchy = build_hierarchy_nested(shifted_scheme, meshes)
multigrid = MG(hierarchy, HiptmairSmoother(potential, omega=0.35, omega_aux=1.0),
               nu_pre=2, nu_post=2, own_operator=True)
solver = LinearKrylov(tol=1e-8, cg_solver="fgmres:50", preconditioner=multigrid,
                      max_iter_linear=1500)
scheme = copy.copy(hierarchy.levels[-1].scheme)
scheme.pde = model(0.0, MaxwellImpedance(k0, incident=incident))   # unshifted problem
dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
