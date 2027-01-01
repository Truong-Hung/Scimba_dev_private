# -Delta u + c(x) u = f on the unit disk: recover c from observations of u, through a
# differentiable FEM solve (c_theta is a pytree child of the scheme).
DIM, ORDER, QUAD_ORDER = 2, 2, 4
MESH_N = 4  # refinement of the O-grid
N_OBS, OBS_RADIUS = 200, 0.97  # observations, kept off the discrete circle
N_EPOCHS = 100
C_AMPLITUDE = 10.0
DAMPING = 1e-6  # regularisation of the ENG Gram matrix
SEED = 0


def radius(x):
    """``|x|``, with a finite derivative at the origin."""
    return scimba.xp.sqrt(scimba.xp.maximum(x[0] ** 2 + x[1] ** 2, 1e-30))


def u_exact(x):
    """``2 - r^2``: radial, quadratic and never zero on the disk."""
    return scimba.xp.array([2.0 - (x[0] ** 2 + x[1] ** 2)])


def c_exact(x):
    """``10 r (1 - r)``: zero at the centre and on the circle."""
    return C_AMPLITUDE * radius(x) * (1.0 - radius(x))


def f_source(x):
    """``-Delta u + c u`` with ``-Delta(2 - r^2) = 4``."""
    return 4.0 + c_exact(x) * (2.0 - (x[0] ** 2 + x[1] ** 2))


def positive(*args):
    """Softplus: the learned coefficient stays positive."""
    return scimba.nn.softplus(args[0])


# Observations of u (noise free).
generator = np.random.default_rng(1)
r = OBS_RADIUS * np.sqrt(generator.uniform(size=N_OBS))
angle = generator.uniform(0.0, 2.0 * np.pi, size=N_OBS)
points = scimba.xp.asarray(np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1))
observations = scimba.vmap(u_exact)(points)

# The learnable coefficient and the finite element scheme that carries it.
key = scimba.random.key(SEED)
network = MLP(in_size=DIM, out_size=1, hidden_sizes=[16, 16], key=key)
coefficient = ApproximationSpace(
    {"x": DIM}, [(network, "scalar", None)], post_processing=positive
)

macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=MESH_N, order=2)
mesh = UnstructuredMesh.from_macro_mesh(
    macro, UnitSquareTensorized(dim=DIM, order=QUAD_ORDER)
)
weak_model = AbstractPhysicalWeakModel(dim=DIM)
weak_model.add_weak_form(
    "main",
    LaplacianReactionWeakFormLearnableCoeff(dim=DIM, c=coefficient, f=f_source),
)
weak_model.add_boundary_condition("boundary", Dirichlet(u_exact))
scheme = EllipticFEscheme(
    weak_model, lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap)
)
space = DGEllipticApproximationSpace(
    dims={"x": DIM, "dofsl": 1},
    list_assemblers=[scheme],
    model_type="x_dofsl",
    newton_kwargs={"solver": LinearSolve(tol=1e-7)},
)


# The loss is the data misfit only: the physics is inside the differentiable solve.
class DataFittingModel(AbstractPhysicalModel):
    """Data residual on the observations of ``u``."""

    def __init__(self, domain, data):
        super().__init__(main_domain=domain)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x_dofsl", data=data
        )


domain = Disk2D(center=(0.0, 0.0), radius=1.0, is_main_domain=True)
model = DataFittingModel(domain, data=(points, observations))
sampler = TensorizedSampler(
    [DomainSampler(domain)], bc=False, data_samplers=model.data_residuals
)

projector = Projector(
    model, space, sampler, optimizer="ENG", matrix_regularization=DAMPING
)
key, projector = projector.project(
    key, space, N_EPOCHS, n_dl_colloc=len(points), verbose=False
)


def coefficient_of(sp, x):
    """``c_theta`` as the assembly reads it (softplus included)."""
    c_weak = sp.assemblers[0].pde.weak_forms["main"].c
    (c_fn,) = c_weak.create_variables()
    return c_fn(c_weak, x)[0]
