# -eps u'' + u' = 1 on (0, 1), u(0) = u(1) = 0: a boundary layer of width eps at x = 1.
# The mesh mapping (ONE parameter s) is trained on the physical residual only.
EPS = 0.02  # layer width; smaller makes the mapping matter more
N_CELLS = 12  # deliberately coarse: uniform cells cannot resolve the layer
POLY_ORDER = 3
QUAD_ORDER = 6
DIM, OUT_DIM = 1, 1
S_INIT = 0.3  # mapping starts near the identity (s = 0 is exactly it)
N_EPOCHS, N_COLLOC = 300, 800
SEED = 0


class RefinementMap1D(InvertibleNet):
    # phi(xi) = (e^{s xi} - 1) / (e^s - 1): the boundary points never move, phi' > 0
    # for every s (the mesh cannot fold), s = 0 is the identity.
    s: scimba.xp.ndarray = trainable(True)  # the ONLY parameter of the case

    def __init__(self, s_init: float = S_INIT):
        super().__init__(size=1, conditional_size=0, layers_list=[])
        self.s = scimba.xp.asarray(s_init, dtype=float)

    def _s_safe(self):
        return scimba.xp.where(scimba.xp.abs(self.s) < 1e-6, 1.0, self.s)

    def __call__(self, xi):
        xi = scimba.xp.atleast_1d(xi)
        s = self._s_safe()
        stretched = scimba.xp.expm1(s * xi) / scimba.xp.expm1(s)
        return scimba.xp.where(scimba.xp.abs(self.s) < 1e-6, xi, stretched)

    def derivative(self, xi):
        s = self._s_safe()
        d = s * scimba.xp.exp(s * xi) / scimba.xp.expm1(s)
        return scimba.xp.where(scimba.xp.abs(self.s) < 1e-6, scimba.xp.ones_like(d), d)

    def backward(self, x):  # physical -> logical, by Newton
        x = scimba.xp.atleast_1d(x)

        def newton_step(xi, _):
            return xi - (self(xi) - x) / self.derivative(xi[0]), None

        xi, _ = scimba.lax.scan(newton_step, x, None, length=8)
        return xi


class AdvectionDiffusionResidual(InteriorResidual):
    """-eps u'' + u' - 1, written in ParamFunction."""

    def __init__(self, domain, model_type="x_dofsl"):
        super().__init__(domain=domain, size=1, model_type=model_type,
                         f_rhs=lambda x: scimba.xp.ones(1))

    def construct_residual(self, *vars):
        u = vars[0]
        return -EPS * u.laplacian("x") + u.gradient("x").dot(scimba.xp.ones(1))


def make_space(mapping_module):
    """A DG approximation space on a mesh carrying ``mapping_module``."""
    mesh = Mesh(
        dim=DIM,
        n_cells=(N_CELLS,),
        ref_quad=UnitSquareTensorized(dim=DIM, order=QUAD_ORDER),
        mapping=Mapping(mappings=[mapping_module]),
        is_identity_mapping=False,  # otherwise the mapping is never applied
    )
    basis = AnalyticBasis(
        nb_basis=POLY_ORDER + 1, out_dim=OUT_DIM, mesh=mesh,
        local_basis=lambda c, i, m: local_taylor_basis(c, i, m, order=POLY_ORDER, out_dim=OUT_DIM),
        basis_type="scalar",
    )
    weak_form = EllipticWeakForm(
        dim=DIM,
        A=lambda x: EPS * scimba.xp.eye(DIM),
        b=lambda x: scimba.xp.ones(DIM),
        c=lambda x: scimba.xp.zeros(()),
        f=lambda x: scimba.xp.ones(OUT_DIM),
    )
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.weak_forms = {"interior": weak_form}
    model.boundary_conditions = {"boundary": Dirichlet(lambda x: scimba.xp.zeros(OUT_DIM))}
    scheme = EllipticDGscheme(
        model,
        VariablesDG(basis=basis, nb_variables=OUT_DIM),
        SumFlux([SIPGFlux(sigma=POLY_ORDER * (POLY_ORDER + 1) * DIM, h=None), UpwindFlux()]),
    )
    return DGEllipticApproximationSpace(
        dims={"x": DIM, "dofsl": 1}, list_assemblers=[scheme],
        model_type="x_dofsl", newton_kwargs={"max_iter": 1, "tol": 1e-12},
    )


domain = Segment1D([0.0, 1.0], is_main_domain=True)
space = make_space(RefinementMap1D())
model = AdvectionDiffusionDG(main_domain=domain)  # interior residual + weak Dirichlet
sampler = TensorizedSampler([DomainSampler(domain)], bc=True)

key = scimba.random.key(SEED)
key, sample_dict = sampler.sample(key, N_COLLOC)
pinn = Projector(model, space, sampler)

# The residual is the only signal: the mapping is what the optimiser moves
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC)
space_opt = pinn.space
