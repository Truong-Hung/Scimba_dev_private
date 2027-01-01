# Scattering by a sound-soft disk at wavenumber k = 40, on an annulus:
#   Delta u + k^2 u = 0,  u = -u_inc on the hole,  du/dn - i k u = 0 outside
k = 40.0
macro = macro_mesh_from_loops(
    ExactCircle(0.0, 0.0, 1.0), holes=[ExactCircle(0.0, 0.0, 0.25)],
    order=2, mesh_size=2 * h)          # curved Q2 cells, both circles exact
coarse = UnstructuredMesh.from_macro_mesh(macro, quad)
coarse.label_boundary("hole", on_hole)
coarse.label_boundary("outer", on_outer_circle)
coarse_mesh, mesh = unstructured_mesh_hierarchy(coarse, n_levels=2).levels

model = AbstractPhysicalWeakModel(dim=2)       # real and imaginary parts as 2 fields
model.add_weak_form("main", HelmholtzWeakForm(dim=2, kappa=k**2))
model.add_boundary_condition("hole", Dirichlet(SoundSoftData(k)))
model.add_boundary_condition("outer", Sommerfeld(k))
scheme = EllipticFEscheme(
    model, lagrange_space(mesh, 2, 2, basis_type="vec", dof_map=UnstructuredLagrangeDofMap)
)

# Optimized Schwarz domain decomposition (impedance transmission conditions),
# 6x6 = (k/5)^2 subdomains, multiplicative combination
rule = Subdomains(parts=64, overlap=1)
schwarz = Schwarz(rule, combine="multiplicative",
                  transmission=complex_robin(0.0, -k), local_solver="complex_inverse")
solver = LinearKrylov(tol=1e-8, cg_solver="fgmres:20", max_iter_linear=500,
                      preconditioner=schwarz.freeze(scheme))
solved = EllipticFEscheme.solve(scheme, solver=solver)
