"""Unitary tests for the residuals classes in abstract_residuals.py."""

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.base import SurfacicDomain
from scimba_jax.domains.meshless_domains.domains_1d import Point1D, Segment1D

# from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
# ApproximationSpace,
# )
# from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_residuals import (
    BoundaryResidual,
    DataResidual,
    InitialResidual,
    InteriorResidual,
    PhysicalResidual,
    dynamic,
)
from scimba_jax.utils.functional_fields import (
    AbstractFunctionalField,
    make_functional_field_class,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


# Define a dummy implementation of PhysicalResidual for testing
class DummyPhysicalResidual(PhysicalResidual):
    def construct_residual(self, *rho):
        assert all(isinstance(r, ParamScalarFunction) for r in rho)
        assert len(rho) == 3
        return ParamScalarFunction(
            rho[0].argnums,
            lambda model, *args: (
                rho[0](model, *args) + rho[1](model, *args) + rho[2](model, *args)
            ),
            rho[0].f_type,
        )


def test_physical_residual_initialization():
    """Test initialization of PhysicalResidual."""
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    residual = DummyPhysicalResidual(domain=domain_x, size=1, model_type="x_mu")

    assert residual.size == 1
    assert residual.model_type == "x_mu"
    assert residual.domain is domain_x
    assert residual.time_domain == tuple()
    assert residual.f_rhs is not None
    # A `FixedFunction`, EQUAL for every residual of that size: a functional
    # field is built only for a FAMILY of sources (batching), and a fresh one
    # per residual made two identical residuals differ in treedef.
    assert not isinstance(residual.f_rhs, AbstractFunctionalField)
    assert (
        residual.f_rhs
        == DummyPhysicalResidual(domain=domain_x, size=1, model_type="x_mu").f_rhs
    )

    # check that f_rhs is zero func
    x = scimba.xp.ones((1, 1))
    mu = scimba.xp.ones((1, 1))
    z = residual.f_rhs(x, mu)
    assert z.shape == (1,)
    assert z.dtype == scimba.xp.float64
    assert scimba.xp.all(z == scimba.xp.zeros((1,)))

    residual = DummyPhysicalResidual(
        domain=domain_x, size=1, model_type="t_x_mu", time_domain=(0.0, 1.0)
    )
    assert residual.size == 1
    assert residual.model_type == "t_x_mu"
    assert residual.domain is domain_x
    assert residual.time_domain == (0.0, 1.0)
    assert residual.f_rhs is not None

    def f_rhs(x, mu):
        return x + mu

    residual = DummyPhysicalResidual(
        domain=domain_x, size=1, model_type="x_mu", f_rhs=f_rhs
    )

    assert residual.f_rhs.func is f_rhs

    functional_field_class = make_functional_field_class("test")
    el = functional_field_class(f_rhs)
    residual = DummyPhysicalResidual(
        domain=domain_x, size=1, model_type="x_mu", f_rhs=el
    )
    assert isinstance(residual.f_rhs, AbstractFunctionalField)
    assert residual.f_rhs is el

    with pytest.raises(AssertionError):
        DummyPhysicalResidual(domain=None, size=1, model_type="x_mu")

    with pytest.raises(AssertionError):
        DummyPhysicalResidual(domain=domain_x, size=1, model_type="t_x_mu")

    DummyPhysicalResidual(domain=domain_x, size=1, model_type="mu")

    DummyPhysicalResidual(domain=domain_x, size=1, model_type="x")

    DummyPhysicalResidual(size=1, model_type="t", time_domain=(0.0, 1.0))

    DummyPhysicalResidual(domain=None, size=1, model_type="")


# Define a dummy implementation of InteriorResidual for testing
class DummyInteriorResidual(InteriorResidual):
    def construct_residual(self, *rho):
        assert all(isinstance(r, ParamScalarFunction) for r in rho)
        assert len(rho) == 3
        return ParamScalarFunction(
            rho[0].argnums,
            lambda model, *args: (
                rho[0](model, *args) + rho[1](model, *args) + rho[2](model, *args)
            ),
            rho[0].f_type,
        )


def test_interior_residual_initialization():
    """Test initialization of PhysicalResidual."""
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    residual = DummyInteriorResidual(domain=domain_x, size=1, model_type="x_mu")

    assert residual.dim == 1

    residual = DummyInteriorResidual(
        domain=domain_x, size=1, model_type="t_x_mu", time_domain=(0.0, 1.0)
    )

    assert residual.dim == 2

    DummyInteriorResidual(domain=domain_x, size=1, model_type="x")

    DummyInteriorResidual(size=1, model_type="t", time_domain=(0.0, 1.0))

    with pytest.raises(AssertionError):
        DummyInteriorResidual(size=1, model_type="")


# Define a dummy implementation of BoundaryResidual for testing
class DummyBoundaryResidual(BoundaryResidual):
    def construct_residual(self, *rho):
        assert all(isinstance(r, ParamScalarFunction) for r in rho)
        assert len(rho) == 3
        return ParamScalarFunction(
            rho[0].argnums,
            lambda model, *args: (
                rho[0](model, *args) + rho[1](model, *args) + rho[2](model, *args)
            ),
            rho[0].f_type,
        )


def test_boundary_residual_initialization():
    """Test initialization of PhysicalResidual."""
    domain: dict[str, SurfacicDomain] = {
        "left": Point1D(0.0, True),
        "right": Point1D(1.0, False),
    }
    residual = DummyBoundaryResidual(domain=domain, size=1, model_type="x_mu")

    assert residual.dim == {"left": 1, "right": 1}

    residual = DummyBoundaryResidual(
        domain=domain, size=1, model_type="t_x_mu", time_domain=(0.0, 1.0)
    )

    assert residual.dim == {"left": 2, "right": 2}

    with pytest.raises(AssertionError):
        DummyBoundaryResidual(
            domain=domain, size=1, model_type="t_mu", time_domain=(0.0, 1.0)
        )

    DummyBoundaryResidual(domain=domain, size=1, model_type="x")


# Define a dummy implementation of InitialResidual for testing
class DummyInitialResidual(InitialResidual):
    def construct_residual(self, *rho):
        assert all(isinstance(r, ParamScalarFunction) for r in rho)
        assert len(rho) == 3
        return ParamScalarFunction(
            rho[0].argnums,
            lambda model, *args: (
                rho[0](model, *args) + rho[1](model, *args) + rho[2](model, *args)
            ),
            rho[0].f_type,
        )


def test_initial_residual_initialization():
    """Test initialization of PhysicalResidual."""
    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    residual = DummyInitialResidual(
        domain=domain, time_domain=(0.0,), size=1, model_type="t_x_mu"
    )

    assert residual.dim == 1
    assert residual.model_type == "x_mu"

    ddomain: dict[str, SurfacicDomain] = {
        "left": Point1D(0.0, True),
        "right": Point1D(1.0, False),
    }

    residual = DummyInitialResidual(
        domain=ddomain, time_domain=(0.0,), size=1, model_type="t_x_mu"
    )

    assert residual.dim == {"left": 1, "right": 1}
    assert residual.model_type == "x_mu"

    with pytest.raises(AssertionError):
        DummyInitialResidual(
            domain=ddomain, time_domain=(0.0,), size=1, model_type="x_mu"
        )

    DummyInitialResidual(time_domain=(0.0,), size=1, model_type="t")


# Define a dummy implementation of DataResidual for testing
class DummyDataResidual(DataResidual):
    def __init__(
        self,
        size: int = 1,
        model_type: str = "x_mu",
        data: tuple[scimba.xp.ndarray, ...] = tuple(),
        batchable_args: bool = False,
    ):
        super().__init__(size, model_type, data=data, batchable_args=batchable_args)

    def construct_residual(self, *rho):
        assert all(isinstance(r, ParamScalarFunction) for r in rho)
        assert len(rho) == 3
        return ParamScalarFunction(
            rho[0].argnums,
            lambda model, *args: (
                rho[0](model, *args) + rho[1](model, *args) + rho[2](model, *args)
            ),
            rho[0].f_type,
        )


def test_data_residual_error():
    """Test that a Warning is raised when DataResidual is created without data."""
    key = scimba.random.key(0)

    n_points = 10
    x_data = scimba.random.uniform(key, shape=(n_points, 2))
    data = (x_data,)

    with pytest.raises(ValueError):
        DummyDataResidual(size=2, model_type="x_mu", data=data)


# ──────────────────────────────────────────────────────────────────────────────
# Tests for the dynamic() mechanism
# ──────────────────────────────────────────────────────────────────────────────


class ResidualWithLearnable(InteriorResidual):
    """Residual with one dynamic coefficient (nu) and one static (dim_ns)."""

    nu: float = dynamic(1.0)

    def __init__(self, domain, nu=1.0, model_type="x_mu"):
        super().__init__(domain=domain, size=1, model_type=model_type)
        self.nu = nu
        self.dim_ns = 2  # static, not in _dynamic_coefficients

    def construct_residual(self, *rho):
        return rho[0]

    def tree_flatten(self):
        parent_children, parent_aux = super().tree_flatten()
        return parent_children, {"dim_ns": self.dim_ns, "parent": parent_aux}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = super(ResidualWithLearnable, cls).tree_unflatten(aux["parent"], children)
        obj.dim_ns = aux["dim_ns"]
        return obj


class ResidualChild(ResidualWithLearnable):
    """Subclass adding a second dynamic coefficient (kappa)."""

    kappa: float = dynamic(0.5)

    def __init__(self, domain, nu=1.0, kappa=0.5, model_type="x_mu"):
        super().__init__(domain=domain, nu=nu, model_type=model_type)
        self.kappa = kappa

    def tree_flatten(self):
        parent_children, parent_aux = super().tree_flatten()
        return parent_children, parent_aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return super(ResidualChild, cls).tree_unflatten(aux, children)


def test_dynamic_coefficients_populated():
    """__init_subclass__ fills _dynamic_coefficients at class definition."""
    assert ResidualWithLearnable._dynamic_coefficients == ("nu",)
    assert ResidualChild._dynamic_coefficients == ("nu", "kappa")


def test_learnable_default_replaced():
    """Class attribute is replaced with the actual default value."""
    assert ResidualWithLearnable.nu == 1.0
    assert ResidualChild.kappa == 0.5
