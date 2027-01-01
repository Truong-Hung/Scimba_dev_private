"""Cell-centred finite-volume assembly and solver checks."""

import scimba
from scimba_jax.linear_approximation.finite_volume import (
    EllipticFVScheme,
    FVFaceContext,
    GodunovFlux,
    TPFADiffusionFlux,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
)
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)


def test_projection_supports_cell_average_and_center_and_is_differentiable():
    mesh = cartesian_mesh([4], quad_order=3)
    average = VariablesFV(mesh, projection="average")
    center = VariablesFV(mesh, projection="center")

    def field(x):
        return x[:, :1] ** 2

    avg_values = average.projector(field)
    center_values = center.projector(field)
    h = 1.0 / 4.0
    assert scimba.xp.allclose(avg_values[0, 0], h**2 / 3.0)
    assert scimba.xp.allclose(center_values[0, 0], h**2 / 4.0)

    derivative = scimba.grad(
        lambda amplitude: scimba.xp.sum(
            VariablesFV._project_pure(average, lambda x: amplitude * x[:, :1])
            * average.mesh.cell_measures()[:, None]
        )
    )(1.0)
    assert scimba.xp.allclose(derivative, 0.5)


def test_assembly_flags_skip_inactive_physical_constructors():
    class SourceOnlyPDE(AbstractConservativePDE):
        def __init__(self):
            super().__init__(dim=1)

        def construct_F(self, u):  # noqa: N802
            raise AssertionError("inactive first-order term was constructed")

        def construct_A(self, u):  # noqa: N802
            raise AssertionError("inactive second-order term was constructed")

        def construct_R(self, u):  # noqa: N802
            raise AssertionError("inactive reaction term was constructed")

        def construct_rhs(self):
            return ParamScalarFunction(
                {"x": 1, "mu": 0},
                lambda _scheme, _x: scimba.xp.array(2.0),
                f_type="x",
            )

    mesh = cartesian_mesh([4], quad_order=2)
    model = AbstractPhysicalConservativeModel(SourceOnlyPDE())
    scheme = EllipticFVScheme(
        model,
        VariablesFV(mesh),
        TPFADiffusionFlux(),
        assemble_first_order=False,
        assemble_second_order=False,
        assemble_reaction=False,
    )
    assert scimba.xp.allclose(scheme.assembly_scheme(), -0.5 * scimba.xp.ones(4))


def test_godunov_flux_receives_the_face_physical_data():
    context = FVFaceContext(
        point=scimba.xp.array([0.5]),
        normal=scimba.xp.array([1.0]),
        center_left=scimba.xp.array([0.25]),
        distance_left=scimba.xp.array(0.25),
        physical_flux_left=scimba.xp.array([[3.0]]),
        physical_flux_right=scimba.xp.array([[1.0]]),
    )
    flux = GodunovFlux(
        lambda _model, u_left, _u_right, ctx: u_left * ctx.physical_flux_left[0, 0]
    )
    assert scimba.xp.allclose(
        flux.first_order(None, scimba.xp.array([2.0]), scimba.xp.array([1.0]), context),
        scimba.xp.array([6.0]),
    )


def test_jacobi_preconditioner_is_the_inverse_diagonal_of_the_jacobian():
    """Read by colouring the mesh and one JVP per colour: the exact diagonal."""
    from scimba_jax.linear_approximation.finite_volume import FVJacobiPreconditioner
    from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
        ParamMatrixFunction,
    )

    class Diffusion(AbstractConservativePDE):
        def __init__(self):
            super().__init__(dim=2)

        def construct_F(self, u):  # noqa: N802
            return None

        def construct_A(self, u):  # noqa: N802
            return ParamMatrixFunction(
                u.dims,
                lambda _sp, x: (1.0 + x[0]) * scimba.xp.eye(2),
                f_type=u.f_type,
            )

        def construct_R(self, u):  # noqa: N802
            return None

        def construct_rhs(self):
            return ParamScalarFunction(
                {"x": 2, "mu": 0}, lambda _sp, x: scimba.xp.array(1.0), f_type="x"
            )

    model = AbstractPhysicalConservativeModel.from_pde(
        Diffusion(), dirichlet=lambda _x: scimba.xp.zeros(1)
    )
    scheme = EllipticFVScheme(
        model,
        VariablesFV(cartesian_mesh([3, 3], quad_order=2), projection="average"),
        TPFADiffusionFlux(),
        assemble_first_order=False,
        assemble_reaction=False,
    )
    dofs = scheme.variables.dofsl
    n = int(scimba.xp.size(dofs))

    def residual(d):
        return EllipticFVScheme._assembly_scheme_pure(scheme, d.reshape(dofs.shape))

    def jvp(d, v):
        return scimba.jvp(residual, (d,), (v,))[1].reshape(d.shape)

    dense = scimba.jacfwd(lambda d: residual(d).reshape(-1))(dofs.reshape(-1))
    apply = FVJacobiPreconditioner().build(scheme, dofs, None, jvp)
    expected = 1.0 / scimba.xp.diagonal(dense.reshape(n, n))
    assert scimba.xp.allclose(apply(scimba.xp.ones(n)), expected, rtol=1e-12)
