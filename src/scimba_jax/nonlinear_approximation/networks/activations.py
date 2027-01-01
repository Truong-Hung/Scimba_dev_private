"""Activation layers, fixed and adaptive.

Every activation takes `**kwargs` at construction, so all share one signature.
"""

from typing import Any

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, ValueEquality, trainable


def _identity(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The identity."""
    return x


def _hat(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The hat function ``max(0, 1 - |x|)``."""
    return scimba.nn.relu(1 + x) * (x <= 0) + scimba.nn.relu(1 - x) * (x > 0)


def _regularized_hat(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """A smooth hat, ``exp(-12 tanh(x^2 / 2))``."""
    return scimba.xp.exp(-12 * scimba.xp.tanh(x**2 / 2))


#: The parameter-free activations, by name.
ELEMENTWISE = {
    "id": _identity,
    "tanh": scimba.xp.tanh,
    "silu": scimba.nn.silu,
    "gelu": scimba.nn.gelu,
    "sigmoid": scimba.nn.sigmoid,
    "softplus": scimba.nn.softplus,
    "hat": _hat,
    "regularized_hat": _regularized_hat,
}


class Elementwise(ValueEquality, ScimbaPytree):
    """A parameter-free activation applied componentwise, chosen by name.

    Args:
        name: A key of :data:`ELEMENTWISE`.
        **kwargs: Keyword arguments (not used here).
    """

    def __init__(self, name: str, **kwargs: Any):
        self.name = name

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return ELEMENTWISE[self.name](x)


class AdaptativeTanh(ScimbaPytree):
    """Tanh with a trainable slope ``a``: ``tanh(a x)``.

    Args:
        key: Random key for initialization.
        **kwargs: Keyword arguments including:

            * `mu` (:code:`float`): the mean of the Gaussian law. Defaults to 0.0.
            * `sigma` (:code:`float`): std of the Gaussian law. Defaults to 0.1.
    """

    a = trainable(True)

    def __init__(self, key: scimba.Array = scimba.random.key(0), **kwargs: Any):
        mu = kwargs.get("mu", 0.0)
        sigma = kwargs.get("sigma", 0.1)
        self.a = scimba.random.normal(key, ()) * sigma + mu

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return scimba.xp.tanh(self.a * x)


class Sine(ValueEquality, ScimbaPytree):
    r"""Class for the :math:`\sin` activation function.

    Args:
        **kwargs: Keyword arguments including:
            - freq: The frequency of the sinus. Defaults to 1.0.
    """

    def __init__(self, **kwargs: Any):
        self.freq = kwargs.get("freq", 1.0)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return scimba.xp.sin(self.freq * x)


class Cosine(ValueEquality, ScimbaPytree):
    r"""Class for the :math:`\cos` activation function.

    Args:
        **kwargs: Keyword arguments including:

            * `freq` (:code:`float`): The frequency of the cosine. Defaults to 1.0.
    """

    def __init__(self, **kwargs: Any):
        self.freq = kwargs.get("freq", 1.0)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return scimba.xp.cos(self.freq * x)


class Heaviside(ValueEquality, ScimbaPytree):
    r"""Class for Regularized Heaviside activation function.

    .. math::
        H_k(x) &= 1/(1+e^{-2 k x}) \\
        k >> 1,  \quad H_k(x) &= H(x)

    Args:
        **kwargs: Keyword arguments including:

            * `k` (:code:`float`): the regularization parameter. Defaults to 100.0.
    """

    def __init__(self, **kwargs: Any):
        self.k = kwargs.get("k", 100.0)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return 1.0 / (1.0 + scimba.xp.exp(-2.0 * self.k * x))


class Swish(ScimbaPytree):
    """Swish activation function.

    Args:
        key: Random key for initialization (only used if dynamic=True).
        **kwargs: Keyword arguments including:

            - dynamic: Whether the beta parameter is dynamic. Defaults to False.
            - beta: The beta parameter. Defaults to 1.0.
    """

    beta = trainable(True)

    def __init__(self, key: scimba.Array = scimba.random.key(0), **kwargs: Any):
        self.dynamic = kwargs.get("dynamic", False)
        if self.dynamic:
            self.beta = 1.0 + scimba.random.normal(key, ()) * 0.1
        else:
            self.beta = scimba.xp.array(kwargs.get("beta", 1.0))

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return x / (1 + scimba.xp.exp(-self.beta * x))


class Softmax(ValueEquality, ScimbaPytree):
    """Softmax activation function.

    Args:
        dim: Dimension along which to apply softmax. Defaults to -1.
        **kwargs: Keyword arguments.
    """

    def __init__(self, dim: int = -1, **kwargs: Any):
        self.dim = dim

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return scimba.nn.softmax(x, axis=self.dim)


# Activations below act on the whole input vector, not componentwise.


class IsotropicRadial(ScimbaPytree):
    r"""Isotropic radial basis activation :math:`\phi(x, m, \sigma)`, Lp norm.

    With :math:`r = \|x-m\|_p^p` (``p = norm``): Gaussian :math:`e^{-r/\sigma^2}`,
    otherwise :math:`1/\sqrt{1+2 r \sigma^2}`.

    Args:
        in_size: Size of the inputs.
        m: Center tensor for the radial basis function.
        key: Random key for initialization.
        **kwargs: Keyword arguments including:

            * `norm` (:code:`int`): Number of norm. Defaults to 2.
            * `type_rbf` (:code:`str`): "gaussian" (default) or other.

    The shape parameter ``sig`` is trainable.
    """

    sig = trainable(True)

    def __init__(
        self,
        in_size: int,
        m: scimba.xp.ndarray,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.dim = in_size
        self.norm = kwargs.get("norm", 2)
        self.m = scimba.lax.stop_gradient(m)
        self.sig = scimba.xp.abs(10 * scimba.random.normal(key, ()) * 0.1 + 0.01)
        self.type_rbf = kwargs.get("type_rbf", "gaussian")

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        # |x - m|_p^p, differentiable at x = m (a norm is not).
        norm = scimba.xp.sum(scimba.xp.abs(x - self.m) ** self.norm, axis=-1)
        if self.type_rbf == "gaussian":
            exp_m = scimba.xp.exp(-norm / self.sig**2)
        else:
            exp_m = 1.0 / (1.0 + (norm * self.sig**2) * 2.0) ** 0.5
        return exp_m


class AnisotropicRadial(ScimbaPytree):
    r"""Anisotropic radial basis activation, shape :math:`\Sigma = A^t A + 0.01 I_d`.

    Gaussian :math:`e^{-(x-m, \Sigma(x-m))}` or :math:`1/\sqrt{1+(x-m, \Sigma(x-m))^2}`.

    Args:
        in_size: Size of the inputs.
        m: Center tensor for the radial basis function.
        key: Random key for initialization.
        **kwargs: `type_rbf` (:code:`str`), "gaussian" (default) or other.

    The shape matrix ``A`` is trainable.
    """

    A = trainable(True)

    def __init__(
        self,
        in_size: int,
        m: scimba.xp.ndarray,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.dim = in_size
        self.m = scimba.lax.stop_gradient(m)
        self.A = scimba.random.uniform(key, (self.dim, self.dim))
        self.type_rbf = kwargs.get("type_rbf", "gaussian")

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        sid = 0.01 * scimba.xp.eye(self.dim)
        sig2 = scimba.xp.matmul(scimba.xp.transpose(self.A), self.A) + sid
        diff = x - self.m
        norm = scimba.xp.vdot(scimba.xp.matmul(diff, sig2), diff)
        if self.type_rbf == "gaussian":
            exp_m = scimba.xp.exp(-norm)
        else:
            exp_m = 1.0 / (1.0 + norm**2) ** 0.5
        return exp_m


class Rational(ScimbaPytree):
    r"""Rational activation :math:`P(x)/Q(x)`, trainable cubic over quadratic.

    Initialised as the best approximation of ReLU on :math:`[-1, 1]`.

    Args:
        **kwargs: Additional keyword arguments (not used here).
    """

    p0 = trainable(True)
    p1 = trainable(True)
    p2 = trainable(True)
    p3 = trainable(True)
    q0 = trainable(True)
    q1 = trainable(True)
    q2 = trainable(True)

    def __init__(self, **kwargs: Any):
        self.p0 = scimba.xp.array([0.0218])
        self.p1 = scimba.xp.array([0.5])
        self.p2 = scimba.xp.array([1.5957])
        self.p3 = scimba.xp.array([1.1915])
        self.q0 = scimba.xp.array([1.0])
        self.q1 = scimba.xp.array([0.0])
        self.q2 = scimba.xp.array([2.3830])

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        P = self.p0 + x * (self.p1 + x * (self.p2 + x * self.p3))
        Q = self.q0 + x * (self.q1 + x * self.q2)
        return P / Q


class ReLUk(ValueEquality, ScimbaPytree):
    r"""ReLU activation function raised to the power k.

    .. math::
        \text{ReLU}_k(x) = (\max(0,x))^k

    Args:
        k: The exponent k.
        **kwargs: Keyword arguments (not used here).
    """

    def __init__(self, k: int | float, **kwargs: Any):
        self.k = k

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the activation function to a tensor x."""
        return scimba.nn.relu(x) ** self.k


def activation_function(
    ac_type: str | None,
    in_size: int = 1,
    key: scimba.Array = scimba.random.key(0),
    **kwargs,
):
    r"""Function to choose the activation function.

    Args:
        ac_type: The name of the activation function (converted to lowercase).
        in_size: The dimension (useful for radial basis). Defaults to 1.
        key: Random key for initialization. Defaults to jax.random.key(0).
        **kwargs: Additional keyword arguments passed to the activation function.

    Returns:
        The activation function instance.

    Raises:
        ValueError: If the activation function name is unknown or invalid.
    """
    ac_type_lower = "none" if ac_type is None else ac_type.lower()
    match ac_type_lower:
        case name if name in ELEMENTWISE:
            return Elementwise(name)
        case "adaptative_tanh":
            return AdaptativeTanh(key=key, **kwargs)
        case "sine" | "sin":
            return Sine(**kwargs)
        case "cosine" | "cos":
            return Cosine(**kwargs)
        case "swish":
            return Swish(key=key, **kwargs)
        case "isotropic_radial":
            return IsotropicRadial(in_size, key=key, **kwargs)
        case "anisotropic_radial":
            return AnisotropicRadial(in_size, key=key, **kwargs)
        case "softmax":
            return Softmax(**kwargs)
        case "rational":
            return Rational(**kwargs)
        case "heaviside":
            return Heaviside(**kwargs)
        case _ if ac_type_lower.startswith("relu"):
            k_str = ac_type_lower[4:]  # Extract suffix after "relu"

            if k_str == "":  # plain "relu"
                k = 1
            else:
                try:
                    k_float = float(k_str)  # parse as float
                except ValueError:
                    raise ValueError(
                        f"Invalid value for 'relu': '{ac_type_lower}'."
                        " It must end with an int or float."
                    )

                # Convert to int only if k is integer-valued
                k = int(k_float) if k_float.is_integer() else k_float

            return ReLUk(k, **kwargs)
        case "none" | "identity":
            return Elementwise("id")
        case _:
            raise ValueError(f"Unknown activation function: {ac_type_lower}")
