"""Une simulation est un couple (u, mu) : l'operateur et le projecteur le savent."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.layers.modulated_linear import ModulatedLinear
from scimba_jax.nonlinear_approximation.numerical_solvers.no_projectors import (
    NOProjector,
)

jax.config.update("jax_enable_x64", True)

N_SAMPLES, N_POINTS, P_IN, Q_OUT, P_MU = 64, 24, 3, 2, 2


class _ModulatedOperator(AbstractNeuralOperator):
    """Le plus petit operateur qui utilise vraiment mu : une couche modulee."""

    def __init__(self, key):
        self.layer = ModulatedLinear(P_IN, Q_OUT, P_MU, key, latent_size=4)

    def __call__(self, u, mu=None):
        """Applique la couche modulee.

        Args:
            u: les valeurs d'entree,
            mu: les parametres de la simulation.

        Returns:
            les valeurs de sortie.
        """
        return self.layer(u, mu)


def _dataset(key):
    key_u, key_mu, key_teacher = scimba.random.split(key, 3)
    inputs = scimba.random.normal(key_u, (N_SAMPLES, N_POINTS, P_IN))
    params = scimba.random.normal(key_mu, (N_SAMPLES, P_MU))
    teacher = _ModulatedOperator(key_teacher)
    targets = scimba.vmap(teacher)(inputs, params)
    return inputs, params, targets


def test_the_operator_receives_one_mu_per_sample():
    """vmap(operator)(batch_u, batch_mu) : in_axes=(0, 0)."""
    key = scimba.random.key(0)

    inputs, params, targets = _dataset(key)
    assert targets.shape == (N_SAMPLES, N_POINTS, Q_OUT)
    # deux simulations de parametres differents ne donnent pas la meme sortie
    assert not scimba.xp.allclose(targets[0], targets[1])


def test_predictions_depend_on_mu():
    """Sans cela, le parametre ne servirait a rien."""
    key = scimba.random.key(0)

    inputs, params, targets = _dataset(key)
    projector = NOProjector(_ModulatedOperator(key), (inputs, params, targets))
    other = params + 1.0
    assert not scimba.xp.allclose(
        projector.evaluate(), projector.evaluate(inputs, other)
    )


def test_non_parametric_data_still_works():
    """Le couple (inputs, targets) reste valide : mu vaut None."""
    key = scimba.random.key(0)

    inputs, _, targets = _dataset(key)
    from scimba_jax.neural_operator.discrete_no.pointwise_operators import (
        PointwiseLinearOperator,
    )

    operator = PointwiseLinearOperator(P_IN, Q_OUT, key)
    projector = NOProjector(operator, (inputs, targets))
    assert projector.params is None
    assert projector.evaluate().shape == (N_SAMPLES, N_POINTS, Q_OUT)


def test_a_malformed_dataset_is_refused():
    """Deux ou trois tableaux, rien d'autre ; et des axes d'echantillon egaux."""
    key = scimba.random.key(0)

    inputs, params, targets = _dataset(key)
    operator = _ModulatedOperator(key)
    with pytest.raises(ValueError, match="got 4 arrays"):
        NOProjector(operator, (inputs, params, targets, targets))
    with pytest.raises(ValueError, match="share their sample axis"):
        NOProjector(operator, (inputs, params[:-1], targets))
