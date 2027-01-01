"""ParamFunction.compose and the ``<<`` operator (``f << g`` is ``f(g(.))``).

``compose(g, inverse=False)`` gives ``self(m, g(m, *args))`` for a ParamFunction
``g`` (``self(m, g(*args))`` for a callable, any argument name) and inherits the
inner signature; ``compose(g, inverse=True)`` gives ``g(self(m, *args))``.
"""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
)

xp = scimba.xp
DIMS = {"t": 0, "x": 2, "v": 0, "mu": 0}
DIMS_MU = {"t": 0, "x": 2, "v": 0, "mu": 1}
X, MU = xp.array([1.0, 2.0]), xp.array([2.0])
# s(x) = |x|^2, d(x) = 2 x, s_mu(x, mu) = |x|^2 mu, d_mu(x, mu) = mu x
S = ParamScalarFunction(DIMS, lambda m, x: xp.array([x[0] ** 2 + x[1] ** 2]), "x")
D = ParamFieldFunction(DIMS, lambda m, x: 2.0 * x, "x", "x")
S_MU = ParamScalarFunction(
    DIMS_MU, lambda m, x, mu: xp.array([(x[0] ** 2 + x[1] ** 2) * mu[0]]), "x_mu"
)
D_MU = ParamFieldFunction(DIMS_MU, lambda m, x, mu: mu[0] * x, "x_mu", "x")


def ring(w):
    return 3.0 * w


CASES = [  # (composed function, arguments, value, class)
    (S.compose(lambda w: 2.0 * w, inverse=True), (X,), 10.0, ParamScalarFunction),
    (S.compose(lambda w: float(w[0]) + 1.0, inverse=True), (X,), 6.0, None),
    (D.compose(lambda w: xp.sum(w**2), inverse=True), (X,), 20.0, ParamFieldFunction),
    (S.compose(lambda y: y + 1.0), (X,), 13.0, ParamScalarFunction),
    (S.compose(D), (X,), 20.0, ParamScalarFunction),
    (D.compose(S, inverse=True), (X,), 20.0, None),
    (S_MU.compose(lambda z: z + 1.0, inverse=True), (X, MU), 11.0, None),
    (S.compose(D_MU), (X, MU), 20.0, None),
    ((lambda w: 2.0 * w) << S, (X,), 10.0, ParamScalarFunction),
    ((lambda w: 2.0 * w) << D, (X,), xp.array([4.0, 8.0]), ParamFieldFunction),
    (S << (lambda x: x + 1.0), (X,), 13.0, ParamScalarFunction),
    (S << D, (X,), 20.0, ParamScalarFunction),
    (S << D_MU, (X, MU), 20.0, None),
    (ring << S << D, (X,), 60.0, None),
    (S << D << (lambda x: x + 1.0), (X,), 52.0, None),
    (S << D << D, (X,), 80.0, None),
]


def test_compose_and_lshift_values_and_types():
    for i, (h, args, value, cls) in enumerate(CASES):
        assert xp.allclose(xp.squeeze(h(None, *args)), value), i
        if cls is not None:
            assert isinstance(h, cls), i
    # the non-inverse result inherits the inner signature
    for outer, inner in ((S, D), (S, D_MU)):
        h = outer.compose(inner)
        assert (h.f_type, h.dims) == (inner.f_type, inner.dims)
    assert (S << D_MU).f_type == "x_mu"
    assert xp.allclose((ring << S)(None, X), S.compose(ring, inverse=True)(None, X))
    with pytest.raises(TypeError):
        _ = S << 42
