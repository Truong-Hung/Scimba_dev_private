r"""Neural operator whose encoder is a DG solve on a learned patchwise basis.

.. math::

    -u'' = f \text{ on } (0, 1), \qquad u(0) = u(1) = 0,

for two sources, :math:`f = 4\pi^2 \sin(2\pi x)` and
:math:`f = (2.1\pi)^2 \sin(2.1\pi x)`. The operator ``DGsolverPatchwiseBases``
maps a physical model to its DG solution (SIPG, 10 cells, degree 4): the
encoder assembles and solves the DG system, the propagator is the identity and
the decoder evaluates the DG expansion. The basis of each cell is its Taylor
basis multiplied by ``2 + 0.1 * N(x)``, ``N`` a small MLP
(``PatchwiseParametricBasis``). The MLP is trained with SS-BFGS so that the DG
solutions satisfy the strong residual of both problems; both solutions are
then plotted against the exact ones.
"""

import time

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import (
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (
    AbstractPhysicNO,
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
)
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAY_TYPE,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletDG
from scimba_jax.utils.functional_fields import (
    make_functional_field_class,
)
from scimba_jax.utils.scimba_pytree import dynamic

physical_dim = 1
out_dim = 1
seed = 1


def f_rhs(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return (4 * scimba.xp.pi**2.0) * scimba.xp.sin(2.0 * scimba.xp.pi * x[0:1])


def f_rhs2(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return ((2.1**2) * scimba.xp.pi**2.0) * scimba.xp.sin(2.1 * scimba.xp.pi * x[0:1])


def u_exact(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.sin(2.0 * scimba.xp.pi * x[..., 0:1])


def u_exact2(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.sin(2.1 * scimba.xp.pi * x[..., 0:1])


def dirichlet_bc(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.zeros(out_dim)


def make_mesh(n_cells, quad_order):
    mapping_id = InvertibleFunction(lambda x: x, lambda y: y)
    return Mesh(
        dim=physical_dim,
        n_cells=(n_cells,),
        ref_quad=UnitSquareTensorized(dim=physical_dim, order=quad_order),
        mapping=Mapping(mappings=[mapping_id]),
    )


# ── Learnable DG parameters ───────────────────────────────────────────────────

n_cells_learn = 10
poly_deg_learn = 4
quad_order_learn = 5
N_COLLOC = 6000
N_EPOCHS = 1000

print()
print("=" * 60)
print("Learnable DG (BasisNN + PINN)")
print("=" * 60)

nb_basis_learn = poly_deg_learn + 1
mesh_learn = make_mesh(n_cells_learn, quad_order_learn)
sigma_learn = (poly_deg_learn + 1) * (poly_deg_learn + physical_dim) / physical_dim


class BasisNN(MLP):
    def __init__(self, key):
        super().__init__(in_size=1, out_size=1, hidden_sizes=[12, 12], key=key)

    def __call__(self, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return super().__call__(y)


def custom_local_basis(u, coords, i, mesh):
    val = local_taylor_basis(coords, i, mesh, order=poly_deg_learn, out_dim=out_dim)
    return val * (2.0 + 0.1 * u[0])


def create_variables(key) -> VariablesDG:
    pw_basis = PatchwiseParametricBasis(
        nb_basis=nb_basis_learn,
        out_dim=out_dim,
        mesh=mesh_learn,
        patchwise_parametric_function=BasisNN(key=key),
        local_basis=custom_local_basis,
        basis_type="scalar",
    )
    return VariablesDG(basis=pw_basis, nb_variables=out_dim)


dx = Segment1D((0.0, 1.0), is_main_domain=True)
fClass = make_functional_field_class("f")
model = LaplacianDirichletDG(main_domain=dx, f_rhs=fClass(f_rhs), bc="weak")
model2 = LaplacianDirichletDG(main_domain=dx, f_rhs=fClass(f_rhs2), bc="weak")

key = scimba.random.key(seed)
key, subkey = scimba.random.split(key)


class DGsolverPatchwiseBases(AbstractPhysicNO):
    flux: SIPGFlux
    variables: VariablesDG = dynamic()

    def __init__(self, key, sigma=sigma_learn, h=mesh_learn.h, **newton_kwargs):
        super().__init__(model_type="x", model_size=1, type_model="scalar")
        self.flux = SIPGFlux(sigma=sigma, h=h)
        self.variables = create_variables(key=key)
        self.newton_kwargs = newton_kwargs

    def ndof(self) -> int:
        return self.variables.ndof

    def alpha_shape(self) -> tuple[int, ...]:
        return (
            self.variables.mesh.n_cells_total,
            self.variables.trial_basis.nb_basis,
            self.variables._nb_variables_pre_postprocessing,
        )

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        assert isinstance(physical_model, LaplacianDirichletDG)
        assert physical_model.main_domain is not None
        label = physical_model.main_domain.get_label()
        residual = physical_model.physical_residuals[label]
        weakform = LaplacianWeakForm(dim=1, f=residual.f_rhs)
        # The scheme takes a MODEL, not a bare weak form: the boundary
        # condition lives in the model and is no longer passed to the solve.
        weak_model = AbstractPhysicalWeakModel.from_weak_form(
            weakform, dirichlet=dirichlet_bc
        )
        assembler = EllipticDGscheme(
            weak_model,
            self.variables,
            self.flux,
        )

        solved = type(assembler).solve(
            assembler,
            matrix_free=False,
            **self.newton_kwargs,
        )

        return solved.variables.dofsl

    def beta_shape(self) -> tuple[int, ...]:
        return self.alpha_shape()

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        # The encoder ALREADY does the DG solve and returns the solution's
        # dofs, so the propagator (the step that inverts the matrix) is the
        # identity. A split faithful to the encoder / propagator / decoder
        # pattern would move the solve here; that would be another example.
        return alpha

    def decoder(self, alpha: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        var = self.variables
        return var.local_evaluate_pure(var, alpha, *args)


no = DGsolverPatchwiseBases(subkey)
space = PhysicNOApproximationSpace(
    dims={"x": 1},
    list_models=[no],
    model_type="x",
)


sampler = TensorizedSampler([DomainSampler(dx)], bc=True, model_type="x")
key, sample_dict = sampler.sample(key, N_COLLOC)
projector = ContinuousBatchedProjector(
    [model, model2], space, sampler, optimizer="SS-BFGS"
)

key, batched_pdes, _ = projector.sample_physical_models(key, 1)

loss_func = projector.build_losses_function()
loss_func = scimba.jit(loss_func)

loss0 = loss_func(space, sample_dict, batched_pdes)
print("Initial loss : ", loss0)
print(f"Training ({N_EPOCHS} epochs) ...")

t0 = time.perf_counter()
key, projector = projector.project(key, space, N_EPOCHS, 2, N_COLLOC)
new_loss = projector.best_loss
nspace = projector.space
loss_history = projector.losses.losses_history
scimba.block_until_ready(scimba.tree_util.tree_leaves(new_loss))
t_learnable = time.perf_counter() - t0
new_space = projector.space

print(f"Final loss   : {new_loss['total']:.6e}")
print(f"Training time (JIT included) : {t_learnable:.2f} s")

projector.plot([model], exact_sol=u_exact, equal_aspect=False)

projector.plot([model2], exact_sol=u_exact2, equal_aspect=False)
