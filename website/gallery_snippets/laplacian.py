# -Delta u = 1 on an irregular domain (a kidney), unstructured curved Q3 quads from GMSH
points = kidney_wall(max_seg=0.03)             # boundary polygon
macro = macro_mesh_from_points(points, order=3, mesh_size=0.15, smooth=True)
mesh = UnstructuredMesh.from_macro_mesh(macro, UnitSquareTensorized(dim=2, order=8))

model = AbstractPhysicalWeakModel.from_weak_form(
    LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(())),
    dirichlet=lambda x: scimba.xp.zeros(1),
)
# Isoparametric Lagrange space: the geometry uses the same shape functions as u
variables = lagrange_space(mesh, 3, dof_map=UnstructuredLagrangeDofMap)
scheme = EllipticFEscheme.solve(EllipticFEscheme(model, variables), max_iter=1)

# The same problem with discontinuous Galerkin (SIPG, penalty from each face's own size)
dg = EllipticDGscheme(model, VariablesDG(basis=lagrange_basis(mesh, 3), nb_variables=1),
                      SIPGFlux(sigma=12, h=None))
dg = EllipticDGscheme.solve(dg, max_iter=1)
