"""Unitary tests for the abstract class in abstract_physical_model.py."""

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Point1D, Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    DataResidual,
    PhysicalResidual,
)
from scimba_jax.utils.functional_fields import (
    # AbstractFunctionalField,
    make_functional_field_class,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


class DummyPhysicalModel(AbstractPhysicalModel):
    pass


class IdResidual(PhysicalResidual):
    def __init__(self, domain, size, model_type, f_rhs):
        super().__init__(domain, size, model_type, f_rhs)

    def construct_residual(self, *rho):
        return rho[0]


class CollocDataResidual(DataResidual):
    def __init__(self, size: int = 1, model_type: str = "x_mu"):
        super().__init__(size, model_type)

    def construct_residual(self, *vars):
        return vars[0]


class Projection(AbstractPhysicalModel):
    def __init__(self, main_domain, size, model_type, f_rhs):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            "interior": IdResidual(
                domain=main_domain,
                size=1,
                model_type="x_mu",
                f_rhs=f_rhs,
            ),
        }


def f_rhs_one(xy, mu):
    return scimba.xp.ones_like(xy[0:1])


def test_abstract_physical_model_initialization():
    """Test initialization of AbstractResidual."""

    model = DummyPhysicalModel(time_domain=(0.0, 1.0))
    assert model.main_domain is None
    assert model.time_domain == (0.0, 1.0)
    assert model.dim == 1

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)

    model = DummyPhysicalModel(main_domain=domain_x)
    assert model.main_domain is domain_x
    assert model.time_domain == tuple()
    assert model.dim == 1

    model = DummyPhysicalModel(main_domain=domain_x, time_domain=(0.0, 1.0))
    assert model.main_domain is domain_x
    assert model.time_domain == (0.0, 1.0)
    assert model.dim == 2

    with pytest.raises(AssertionError):
        DummyPhysicalModel()

    proj = Projection(domain_x, 1, "x_mu", f_rhs_one)

    assert proj.main_domain is domain_x
    assert proj.time_domain == tuple()
    assert proj.dim == 1
    assert isinstance(proj.boundaries, dict)
    assert all(
        isinstance(key, str) and isinstance(val, dict)
        for key, val in proj.boundaries.items()
    )
    assert all(
        isinstance(vv, Point1D) for v in proj.boundaries.values() for vv in v.values()
    )
    assert isinstance(proj.physical_residuals, dict)
    assert isinstance(proj.data_residuals, dict)

    domain_x = Segment1D((0.0, 1.0), is_main_domain=False)
    with pytest.raises(AssertionError):
        Projection(domain_x, 1, "x_mu", f_rhs_one)

    class MSegment1D(Segment1D):
        def get_all_boundaries(self):
            raise NotImplementedError

    domain_x = MSegment1D((0.0, 1.0), is_main_domain=True)
    proj = Projection(domain_x, 1, "x_mu", f_rhs_one)
    assert proj.boundaries == {group: {} for group in domain_x.boundaries}


def test_abstract_physical_model_get_physical_residuals():
    """Test get_physical_residuals of AbstractResidual."""

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    proj = Projection(domain_x, 1, "x_mu", f_rhs_one)

    assert proj.get_physical_residuals() == proj.physical_residuals


def test_abstract_physical_model_get_data_residuals():
    """Test get_data_residuals of AbstractResidual."""

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    proj = Projection(domain_x, 1, "x_mu", f_rhs_one)

    assert proj.get_data_residuals() == proj.data_residuals


def test_abstract_physical_model_add_data_residuals():
    """Test add_data_residuals of AbstractResidual."""

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    proj = Projection(domain_x, 1, "x_mu", f_rhs_one)

    with pytest.warns():
        proj.add_data_residual("data_1", CollocDataResidual())
    assert "data_1" in proj.data_residuals.keys()

    with pytest.warns():
        proj.add_data_residual("data_2", CollocDataResidual())
    assert "data_2" in proj.data_residuals.keys()

    with pytest.warns():
        with pytest.warns(RuntimeWarning):
            proj.add_data_residual("data_2", CollocDataResidual())


def test_abstract_physical_model_create_batch():
    """Test create_batch."""
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    fClass = make_functional_field_class("f")
    B = 10
    models = [
        Projection(
            main_domain=domain_x,
            size=1,
            model_type="x_mu",
            f_rhs=fClass(lambda x, mu, i=i: scimba.xp.sin((i + 1) * scimba.xp.pi * x)),
        )
        for i in range(B)
    ]
    batched_models = Projection.create_batch(models)
    assert isinstance(batched_models, Projection)

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyx, keymu, key = scimba.random.split(key, 3)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 0), minval=-2.0, maxval=2.0)

    def evaluate_f_rhs(model: AbstractPhysicalModel, x, mu):
        return model.physical_residuals["interior"].f_rhs(x, mu)

    batched_evaluate_f_rhs = scimba.vmap(evaluate_f_rhs, in_axes=(None, 0, 0))
    batched_evaluate = scimba.vmap(batched_evaluate_f_rhs, in_axes=(0, None, None))
    values = batched_evaluate(batched_models, x, mu)
    assert isinstance(values, scimba.xp.ndarray)
    assert values.shape == (B, N_COLLOC, 1)
    for i in range(B):
        f_batched = scimba.vmap(fClass.function_registry[i])
        assert scimba.xp.all(values[i, ...] == f_batched(x, mu))

    with pytest.raises(ValueError):
        Projection.create_batch(models + [DummyPhysicalModel(main_domain=domain_x)])

    with pytest.raises(ValueError):
        DummyPhysicalModel.create_batch(
            models + [DummyPhysicalModel(main_domain=domain_x)]
        )
