"""Custom Linear layer based on ScimbaPytree (replaces eqx.nn.Linear)."""

from math import sqrt

import scimba
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.scimba_pytree import trainable


class Linear(ScimbaModule):
    """A fully-connected linear layer.

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
        use_bias: Whether to include a bias term. Defaults to True.
        key: JAX random key for parameter initialization.
    """

    weight = trainable(True)
    bias = trainable(True)
    # Optional fine-tuning adapter (see ``nonlinear_approximation/fine_tuning``).
    # A plain class attribute, NOT a declared field: a layer without adapter keeps
    # exactly its treedef, its ``n_theta`` and its checkpoints.
    adapter = None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_bias: bool = True,
        *,
        key: scimba.Array,
    ):
        if in_features > 0:
            lim = 1.0 / sqrt(in_features)
            key_w, key_b = scimba.random.split(key)
            self.weight = scimba.random.uniform(
                key_w, shape=(out_features, in_features), minval=-lim, maxval=lim
            )
            self.bias = (
                scimba.random.uniform(
                    key_b, shape=(out_features,), minval=-lim, maxval=lim
                )
                if use_bias
                else None
            )
        else:
            self.weight = scimba.xp.zeros((out_features, in_features))
            self.bias = scimba.xp.zeros((out_features,)) if use_bias else None

    @property
    def in_features(self) -> int:
        """Number of input features (inferred from weight shape)."""
        return self.weight.shape[1]

    @property
    def out_features(self) -> int:
        """Number of output features (inferred from weight shape)."""
        return self.weight.shape[0]

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the linear transformation."""
        out = x @ self.weight.T
        if self.adapter is not None:
            out = out + self.adapter(x, self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out
