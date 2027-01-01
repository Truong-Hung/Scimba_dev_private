"""``NLEllipticWeakForm``: ``A=None`` is no diffusion, coefficients read ``x``.

Two fixes (2026-10-31). ``A=None`` used to mean a Laplacian here while it
means no diffusion in ``EllipticWeakForm``: one meaning now, no diffusion.
And the coefficients read the point as the LAST argument of the trial
function, which is ``mu`` for a ``"x_mu"`` function: they read ``x`` by name.
"""

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    state_identity_matrix,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)

DIMS = {"x": 2, "mu": 1}


def _u(x, mu):
    return scimba.xp.reshape(x[0] * x[0] + 2.0 * x[1] + mu[0], (1,))


def _v(x, mu):
    return scimba.xp.reshape(1.0 + x[0] * x[1], (1,))


def _form_at(form, x, mu):
    u = ParamScalarFunction(DIMS, lambda th, x, mu: _u(x, mu), "x_mu")
    v = ParamScalarFunction(DIMS, lambda th, x, mu: _v(x, mu), "x_mu")
    return float(np.asarray(form.bilinear_form(u, v)(None, x, mu)).reshape(-1)[0])


X = scimba.xp.asarray([0.3, 0.7])
MU = scimba.xp.asarray([5.0])
U, V = float(_u(X, MU)[0]), float(_v(X, MU)[0])
GRAD_U = np.array([2.0 * 0.3, 2.0])
GRAD_V = np.array([0.7, 0.3])


def test_a_none_is_no_diffusion():
    form = NLEllipticWeakForm(dim=2, c=lambda x, u: 2.0 + 0.0 * u[0])
    assert abs(_form_at(form, X, MU) - 2.0 * U * V) < 1e-12


def test_the_identity_is_passed_explicitly_for_a_laplacian():
    form = NLEllipticWeakForm(dim=2, A=state_identity_matrix(2))
    assert abs(_form_at(form, X, MU) - float(GRAD_U @ GRAD_V)) < 1e-12
