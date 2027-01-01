import scimba
from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.utils.scimba_pytree import dynamic
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class DummyNeuralOperator(AbstractPhysicNO):
    coeffs: NDARRAY_TYPE = dynamic()
    shape: tuple[int, ...]

    def __init__(self, model_type: str, model_size: int, type_model: str):
        super().__init__(model_type, model_size, type_model)
        self.coeffs = scimba.xp.ones((1, 1))
        self.shape = (5, 1)

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        return scimba.xp.ones(self.shape)

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return alpha

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return self.coeffs * scimba.xp.ones((1,))

    def ndof(self) -> int:
        return 1

    def alpha_shape(self) -> tuple[int, ...]:
        return self.shape

    def beta_shape(self) -> tuple[int, ...]:
        return self.alpha_shape()


def test_abstract_neural_operator_init():
    dummy_neural_operator = DummyNeuralOperator(
        model_type="x", model_size=1, type_model="scalar"
    )
    assert dummy_neural_operator.model_type == "x"
    assert dummy_neural_operator.model_size == 1
    assert dummy_neural_operator.type_model == "scalar"


def test_abstract_neural_operator_call():
    """Test __call__ invokes encoder then decoder."""
    from scimba_jax.domains.meshless_domains.domains_1d import Segment1D

    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    from scimba_jax.physical_models.ode.anti_derivative import AntiDerivative1D

    model = AntiDerivative1D(main_domain=domain)

    dummy = DummyNeuralOperator("x", 1, "scalar")

    # __call__ should return decoder(encoder(model), *args)
    x_test = scimba.xp.array([[0.5]])
    result = dummy(model, x_test)
    assert isinstance(result, scimba.xp.ndarray)
    assert result.shape == (1, 1)
