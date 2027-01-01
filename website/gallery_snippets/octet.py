# Periodic homogenisation of an octet-truss cell: struts of radius 0.1 (cell edges)
# and 0.05 (face diagonals), linear elasticity (E = 1, nu = 0.3), Q1 hexahedra
gmsh_mesh = gmsh_hex_octet_truss(0.1, 1.0, 0.15, face_strut_radius=0.05)
mesh = gmsh_mesh.unstructured_mesh(UnitSquareTensorized(dim=3, order=2))

# Displacement fluctuation, periodic on the three pairs of opposite faces
dof_map = periodic_unstructured_nodal_dof_map({a: (0.0, 1.0) for a in range(3)})
space = lagrange_space(mesh, 1, 3, basis_type="field", dof_map=dof_map)

# One cell problem per unit Mandel strain: -div sigma(E + eps(u)) = 0
mu, lam = lame_parameters(1.0, 0.3)
strains = scimba.xp.asarray(mandel_basis(3))          # six macroscopic strains

def cell_model(strain):
    form = LinearElasticityWeakForm(dim=3, mu=mu, lam=lam, macro_strain=strain)
    return AbstractPhysicalWeakModel.from_weak_form(form)

scheme = EllipticFEscheme(cell_model(strains[0]), space)

# CG preconditioned by a two-level multigrid: the coarse level is P1 on the
# tetrahedra the hexahedra were split from
level = level_from_scheme(scheme)
transfer = simplex_coarse_transfer(space, gmsh_mesh.simplices)
multigrid = MG(Hierarchy([galerkin_matrix_level(level, transfer), level], [transfer]),
               ChebyshevSmoother(lower_fraction=0.1), nu_pre=3, nu_post=3,
               coarse_kernel="constants")           # rigid translations of the cell

# The six cell problems in one batch: one vmap, one compilation
@scimba.jit
def solve_cells(scheme, multigrid, strains):
    return EllipticFEscheme.solve_pure_batch(
        cell_problem, scheme, strains,
        solver=LinearKrylov(tol=tol, cg_solver="lax", preconditioner=multigrid))

dofs, report = solve_cells(scheme, multigrid, strains)
C = isotropic_mandel_stiffness(3, 1.0, 0.3) * solid + loads @ dofs.T   # homogenised 6x6 stiffness
