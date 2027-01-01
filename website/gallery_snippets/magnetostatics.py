class MagnetoStaticWeakForm(AbstractWeakForm):
    """nu grad A . grad v = M . grad v, with nu and M read per region."""

    def __init__(self, mu, bc):
        super().__init__(dim=2)
        self.mu, self.bc = mu, bc

    def bilinear_form(self, u, v):
        nu = self.per_region({k: 1.0 / m for k, m in self.mu.items()}, default=1.0)
        return nu * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        m = self.per_region({"magnet": xp.array([0.0, self.bc])}, default=xp.zeros(2))
        return v.gradient("x").dot(m)

# Unit square, with the magnet and the pole piece as named regions
mesh = Mesh(dim=2, n_cells=(60, 60), ref_quad=UnitSquareTensorized(dim=2, order=3),
            mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]))
mesh.label_cells("magnet", inside((0.3, 0.5, 0.3, 0.6)))   # mu_r = 1.01, M = Bc e_y
mesh.label_cells("polar", inside((0.5, 0.6, 0.2, 0.7)))    # mu_r = 2000

scheme = EllipticFEscheme(
    AbstractPhysicalWeakModel.from_weak_form(
        MagnetoStaticWeakForm({"magnet": 1.01, "polar": 2000.0}, 1.0), dirichlet=zero
    ),
    lagrange_space(mesh, 1, by_logical=False),
)
scheme = EllipticFEscheme.solve(scheme)
