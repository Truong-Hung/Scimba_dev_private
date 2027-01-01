"""Time-harmonic Maxwell in 2D (transverse electric), real and imaginary parts.

    curl(mu_r^-1 curl E) - k0^2 eps_r E = 0                  in Omega,
    i k0 Y n x (E x n) - n x (mu_r^-1 curl E) = h            on the boundary,

with the time dependence ``exp(-i omega t)``. ``E = E_re + i E_im`` lives in
ONE Nedelec space holding two fields (``VariablesVectorElement(n_fields=2)``);
the forms read the trial function as the tuple ``(E_re, E_im)``, test with one
field ``w`` and return two rows, the real and the imaginary equation (the
complex-symmetric, bilinear convention of ``HelmholtzWeakForm``).
"""

from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryWeakForm,
)


def _coefficient(value: float | Callable) -> float | ParamScalarFunction:
    """A coefficient as the algebra wants it: a number, or a ParamScalarFunction."""
    if not callable(value):
        return value
    return ParamScalarFunction(
        {"x": 2, "mu": 0},
        lambda pytree, x, _fn=value: scimba.xp.reshape(_fn(x), ()),
        f_type="x",
    )


class MaxwellWeakForm(AbstractWeakForm):
    """``(mu_r^-1 curl E, curl w) - k0^2 (1 + i shift)(eps_r E, w)``, Re and Im.

    ``shift = 0`` is the Maxwell operator; ``shift > 0`` the damped one a
    shifted-Laplacian preconditioner inverts.

    Args:
        k0: Wavenumber in vacuum.
        eps_r: Relative permittivity, a number or ``x -> eps_r(x)`` (a
            ``ParametricField`` for a differentiable or batched medium).
        mu_r: Relative permeability, a number or ``x -> mu_r(x)``.
        shift: Imaginary part of the shift, ``k0^2 -> k0^2 (1 + i shift)``.
    """

    def __init__(
        self,
        k0: float,
        eps_r: float | Callable = 1.0,
        mu_r: float | Callable = 1.0,
        shift: float = 0.0,
    ):
        super().__init__(dim=2)
        self.k0 = k0
        self.eps_r = eps_r
        self.mu_r = mu_r
        self.shift = shift

    def bilinear_form(self, u: tuple, v: ParamFieldFunction) -> ParamVecFunction:
        """The real and the imaginary equation, tested with ``v``.

        Args:
            u: ``(E_re, E_im)``.
            v: The test field.

        Returns:
            ``(Re, Im)`` rows.
        """
        e_re, e_im = u
        mass = self.k0**2 * _coefficient(self.eps_r)
        damping = mass * self.shift
        inv_mu = (
            _coefficient(lambda x, _mu=self.mu_r: 1.0 / _mu(x))
            if callable(self.mu_r)
            else 1.0 / self.mu_r
        )
        curl_v = v.curl("x")
        re = (
            inv_mu * e_re.curl("x") * curl_v
            - mass * e_re.dot(v)
            + damping * e_im.dot(v)
        )
        im = (
            inv_mu * e_im.curl("x") * curl_v
            - mass * e_im.dot(v)
            - damping * e_re.dot(v)
        )
        return ParamVecFunction.cat([re, im])

    def linear_form(self, v: ParamFieldFunction) -> ParamVecFunction:
        """No volume source.

        Args:
            v: The test field.

        Returns:
            Zero rows.
        """
        zero = 0.0 * v.dot(v)
        return ParamVecFunction.cat([zero, zero])


class PlaneWave:
    """Incident TE plane wave ``E = p exp(i k0 d.x)``, ``p`` the quarter turn of ``d``.

    ``curl E = i k0 exp(i k0 d.x)`` (``d x p = 1``).

    Args:
        k0: Wavenumber.
        direction: Propagation direction (normalised here).
    """

    def __init__(self, k0: float, direction: Any = (1.0, 0.0)):
        d = scimba.xp.asarray(direction, dtype=float)
        self.k0 = k0
        self.direction = d / scimba.xp.linalg.norm(d)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The complex field at ``x``.

        Args:
            x: A point, ``(2,)``.

        Returns:
            ``(2,)`` complex.
        """
        d = self.direction
        polarisation = scimba.xp.array([-d[1], d[0]])
        return polarisation * scimba.xp.exp(1j * self.k0 * scimba.xp.dot(d, x))


def _curl_2d(field: Callable, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``d_x E_y - d_y E_x`` of a complex field of a real point."""
    jac = scimba.jacfwd(lambda y: scimba.xp.real(field(y)))(x) + 1j * scimba.jacfwd(
        lambda y: scimba.xp.imag(field(y))
    )(x)
    return jac[1, 0] - jac[0, 1]


class MaxwellImpedance(AbstractBoundaryWeakForm):
    """``i k0 Y n x (E x n) - n x (mu_r^-1 curl E) = h``, Re and Im.

    Contributes ``i k0 Y (E_t, w_t)`` and ``(h, w)``. ``Y = -sqrt(eps_r / mu_r)``
    (the default) makes it the first-order absorbing condition for the
    ``exp(-i omega t)`` convention: an outgoing plane wave at normal incidence
    satisfies it with ``h = 0``. With an ``incident`` field, ``h`` is that
    field's own left-hand side, so that the incident wave crosses the boundary
    and only the scattered field is absorbed.

    Args:
        k0: Wavenumber.
        admittance: ``Y``; ``-1`` in vacuum.
        incident: ``x -> (2,)`` complex incident field, or None (``h = 0``).
        mu_r: Relative permeability next to the boundary.
    """

    def __init__(
        self,
        k0: float,
        admittance: float = -1.0,
        incident: Callable | None = None,
        mu_r: float = 1.0,
    ):
        super().__init__(dim=2)
        self.k0 = k0
        self.admittance = admittance
        self.incident = incident
        self.mu_r = mu_r

    def data(self, x: scimba.xp.ndarray, n: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``h = i k0 Y E_inc,t - n x (mu_r^-1 curl E_inc)``, complex ``(2,)``.

        Args:
            x: A boundary point.
            n: The outward unit normal there.

        Returns:
            ``(2,)`` complex.
        """
        e = self.incident(x)
        tangential = e - scimba.xp.dot(e, n) * n
        curl = _curl_2d(self.incident, x) / self.mu_r
        n_cross_curl = scimba.xp.array([n[1] * curl, -n[0] * curl])
        return 1j * self.k0 * self.admittance * tangential - n_cross_curl

    def bilinear_form(self, u: tuple, v: ParamFieldFunction) -> ParamVecFunction:
        """``i k0 Y (E_t, w_t)``: rows ``-k0 Y (E_im,t, w)`` and ``k0 Y (E_re,t, w)``.

        Args:
            u: ``(E_re, E_im)``, with normals.
            v: The test field, with normals.

        Returns:
            ``(Re, Im)`` rows.
        """
        e_re, e_im = u
        n = self.normal(v)
        coef = self.k0 * self.admittance

        def tangential_product(e):
            return e.dot(v) - e.dot(n) * v.dot(n)

        return ParamVecFunction.cat(
            [-coef * tangential_product(e_im), coef * tangential_product(e_re)]
        )

    def linear_form(self, v: ParamFieldFunction) -> ParamVecFunction | None:
        """``(h, w)``, Re and Im; None without incident field.

        Args:
            v: The test field, with normals.

        Returns:
            ``(Re, Im)`` rows, or None.
        """
        if self.incident is None:
            return None

        def part(take):
            def fn(*args):
                return take(self.data(args[v.argnums["x"]], args[v.argnums["n"]]))

            return ParamFieldFunction(v.dims, fn, v.f_type)

        return ParamVecFunction.cat(
            [v.dot(part(scimba.xp.real)), v.dot(part(scimba.xp.imag))]
        )
