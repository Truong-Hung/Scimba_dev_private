"""``ConservativeWeakForm`` in 2D, every term against a hand computation.

``a(u, v) = -F(u) . grad v + c grad u . grad v + u v`` for ``F(u) = b u``,
``A = c``, ``R(u) = u``; ``l(v) = f v``.
"""

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import ConservationLawPDE
from scimba_jax.physical_models.classical_weakform.conservative_weak_form import (
    ConservativeWeakForm,
)

B = scimba.xp.array([1.0, 2.0])
C, F = 0.3, 0.7
DIMS = {"x": 2, "mu": 0}


class _Law(ConservationLawPDE):
    def construct_A(self, u):  # noqa: N802
        return ParamFunction(u.dims, lambda *args: scimba.xp.array(C), f_type=u.f_type)

    def construct_R(self, u):  # noqa: N802
        return u

    def construct_rhs(self):
        return ParamScalarFunction(DIMS, lambda _s, x: scimba.xp.array([F]), f_type="x")


def u_fn(x):
    return x[0] * x[1]


def v_fn(x):
    return scimba.xp.sin(x[0]) + x[1] * x[1]


def test_every_term():
    form = ConservativeWeakForm(_Law(B.__mul__, dim=2))
    u = ParamScalarFunction(DIMS, lambda _s, x: u_fn(x)[None], f_type="x")
    v = ParamScalarFunction(DIMS, lambda _s, x: v_fn(x)[None], f_type="x")
    x = scimba.xp.array([0.4, -0.7])
    grad_u, grad_v = scimba.grad(u_fn)(x), scimba.grad(v_fn)(x)
    expected = (
        -scimba.xp.dot(B * u_fn(x), grad_v)
        + C * scimba.xp.dot(grad_u, grad_v)
        + u_fn(x) * v_fn(x)
    )
    bilinear = form.bilinear_form(u, v)
    assert isinstance(bilinear, ParamScalarFunction)
    assert scimba.xp.allclose(bilinear(None, x), expected)
    assert scimba.xp.allclose(form.linear_form(v)(None, x), F * v_fn(x))
