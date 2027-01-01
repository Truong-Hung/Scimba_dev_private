"""Modal-decay artificial viscosity for DG shock capturing.

Flags troubled cells from their modal decay and adds ``-div(nu(x) grad u)``
there. Passed as ``artificial_viscosity=`` to ``TimeDiscreteDGscheme``, which
re-flags the cells once per time step from the previous state.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import _cell_size
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.utils.scimba_pytree import ValueEquality


def tensor_mode_shells(nb_basis: int, dim: int) -> tuple[int, np.ndarray]:
    r"""Degree and per-mode shell ``max_l p_l`` of a tensor-product modal basis.

    Modes in ``itertools.product(range(p + 1), repeat=dim)`` order, as
    :func:`~scimba_jax.linear_approximation.basis.analytic_bases.local_taylor_basis`
    numbers them. Shell ``n`` holds the modes of ``Q_n`` not in ``Q_{n-1}``;
    in 1D shell ``n`` is mode ``n``.

    Args:
        nb_basis: Number of basis functions, ``(p + 1)^dim``.
        dim: Dimension of the cells.

    Returns:
        ``(p, shells)``, ``shells`` an integer array of shape ``(nb_basis,)``.

    Raises:
        ValueError: If ``nb_basis`` is not ``(p + 1)^dim``.
    """
    order = round(nb_basis ** (1.0 / dim)) - 1
    if (order + 1) ** dim != nb_basis:
        raise ValueError(
            f"nb_basis={nb_basis} is not (p + 1)^{dim}: artificial viscosity "
            "needs a tensor-product hierarchical basis (Taylor Q_p, modal Legendre)"
        )
    shells = np.array(
        [max(mode) for mode in itertools.product(range(order + 1), repeat=dim)],
        dtype=np.int64,
    )
    return order, shells


def _shell_energies(dofsl: scimba.xp.ndarray, dim: int) -> scimba.xp.ndarray:
    """Coefficient energy per shell, ``(n_cells, p + 1)``."""
    order, shells = tensor_mode_shells(dofsl.shape[1], dim)
    one_hot = (shells[:, None] == np.arange(order + 1)[None, :]).astype(np.float64)
    energy_per_mode = scimba.xp.sum(dofsl * dofsl, axis=-1)  # (n_cells, nb_basis)
    return energy_per_mode @ scimba.xp.asarray(one_hot, dtype=dofsl.dtype)


def modal_smoothness_indicator(
    dofsl: scimba.xp.ndarray, dim: int = 1
) -> scimba.xp.ndarray:
    r"""Persson-Peraire indicator ``log10(E_top / E_total)`` per cell.

    ``E_top`` is the energy of the top shell (the modes of degree ``p`` in
    some direction, :func:`tensor_mode_shells`); in 1D, the last mode. Needs
    a hierarchical basis ordered low to high degree (Taylor, modal Legendre);
    a nodal Lagrange basis needs a modal transform first.

    Args:
        dofsl: DOFs, ``(n_cells, nb_basis, out_dim)``, basis modes ordered
            low to high degree.
        dim: Dimension of the cells (tensor-product basis of ``(p + 1)^dim``).

    Returns:
        Per-cell indicator, ``(n_cells,)``.
    """
    energy_per_shell = _shell_energies(dofsl, dim)
    total_energy = scimba.xp.sum(energy_per_shell, axis=-1)
    top_energy = energy_per_shell[:, -1]
    eps = scimba.xp.finfo(dofsl.dtype).tiny
    return scimba.xp.log10((top_energy + eps) / (total_energy + eps))


def _skyline_pessimize(magnitudes: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Klockner et al.'s skyline pessimization (eq. 4.9): suffix max over modes."""
    return scimba.xp.flip(
        scimba.lax.cummax(scimba.xp.flip(magnitudes, axis=1), axis=1), axis=1
    )


def decay_rate_smoothness_indicator(
    dofsl: scimba.xp.ndarray, order: int, dim: int = 1
) -> scimba.xp.ndarray:
    r"""Klockner-Warburton-Hesthaven decay exponent ``s`` (``|q_n| ~ n^-s``) per cell.

    Least-squares fit on the non-constant shells (:func:`tensor_mode_shells`;
    in 1D the modes) after skyline and baseline corrections (Sec. 4.1); ``s``
    near 1 is a jump, near 3 smooth.

    Args:
        dofsl: DOFs, ``(n_cells, nb_basis, out_dim)``, basis modes ordered
            low to high degree, hierarchical (mode 0 the cell mean).
        order: Polynomial degree ``p``, ``nb_basis = (p + 1)^dim``, ``>= 2``.
        dim: Dimension of the cells.

    Returns:
        Per-cell fitted decay exponent ``s``, ``(n_cells,)``.
    """
    dtype = dofsl.dtype
    eps = scimba.xp.finfo(dtype).tiny

    energy_per_shell = _shell_energies(dofsl, dim)  # (n_cells, order + 1)
    total_energy = scimba.xp.sum(energy_per_shell, axis=-1)  # (n_cells,)
    energy_n = energy_per_shell[:, 1:]  # (n_cells, order), shells n = 1..order

    n_values = scimba.xp.arange(1, order + 1, dtype=dtype)  # (order,)
    inv_pow_n = scimba.xp.ones_like(n_values)
    for _ in range(order):  # 1 / n**order by repeated division
        inv_pow_n = inv_pow_n / n_values
    baseline = inv_pow_n / scimba.xp.sqrt(
        scimba.xp.sum(inv_pow_n * inv_pow_n)
    )  # (order,)
    baseline_energy = total_energy[:, None] * (baseline * baseline)[None, :]

    magnitude = scimba.xp.sqrt(energy_n + baseline_energy + eps)  # (n_cells, order)
    skyline = _skyline_pessimize(magnitude)

    log_x = scimba.xp.log10(n_values)  # (order,)
    dx = log_x - scimba.xp.mean(log_x)
    var_x = scimba.xp.sum(dx * dx)
    log_y = scimba.xp.log10(skyline + eps)  # (n_cells, order)
    dy = log_y - scimba.xp.mean(log_y, axis=-1, keepdims=True)
    slope = scimba.xp.sum(dx[None, :] * dy, axis=-1) / var_x  # (n_cells,)
    return -slope  # log|q_n| ~ log(c) - s log(n): s = -slope


def _smoothstep(ramp: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """C1 blend: 0 for ramp <= 0, 1 for ramp >= 1, cosine in between."""
    ramp = scimba.xp.clip(ramp, 0.0, 1.0)
    return 0.5 * (1.0 - scimba.xp.cos(scimba.xp.pi * ramp))


_DECAY_S0 = 2.0
_DECAY_KAPPA = 1.0
_INDICATORS = ("single_mode", "decay_rate")


class ArtificialViscosity(ValueEquality):
    r"""Modal-decay artificial viscosity settings, equal by value.

    ``wave_speed`` compares by identity: pass the same function object.

    Args:
        wave_speed: Speed (e.g. ``|f'(u)|``) of the cell states, batched:
            ``(n_cells, out_dim)`` in, ``(n_cells,)`` or ``(n_cells, k)`` out
            (reduced by ``max |.|``); default 1.
        nu0: Strength multiplier, ``nu_max = nu0 * h * speed / p``.
        indicator: ``"single_mode"`` (Persson-Peraire) or ``"decay_rate"``.
        kappa: Blend half-width around ``s0 = -4 log10(p)``, ``"single_mode"`` only.
        sigma: SIPG penalty of the diffusion; ``None`` uses ``(p + 1)(p + 2)``.

    Raises:
        ValueError: If ``indicator`` is not one of the supported indicators.
    """

    def __init__(
        self,
        wave_speed: Callable[
            [scimba.xp.ndarray], scimba.xp.ndarray
        ] = lambda u: scimba.xp.ones_like(u),
        nu0: float = 1.0,
        indicator: str = "single_mode",
        kappa: float = 0.5,
        sigma: float | None = None,
    ):
        if indicator not in _INDICATORS:
            raise ValueError(
                f"indicator must be one of {_INDICATORS}, got {indicator!r}"
            )
        self.wave_speed = wave_speed
        self.nu0 = float(nu0)
        self.indicator = indicator
        self.kappa = float(kappa)
        self.sigma = None if sigma is None else float(sigma)

    def sigma_for(self, order: int) -> float:
        """The SIPG penalty to use for the added diffusion term at degree ``order``.

        Args:
            order: Polynomial degree of the local basis.

        Returns:
            The SIPG penalty coefficient.
        """
        return self.sigma if self.sigma is not None else (order + 1) * (order + 2)

    @staticmethod
    def basis_order(variables: VariablesDG) -> int:
        """Degree ``p`` of the space's tensor-product basis, ``(p + 1)^dim`` modes.

        Args:
            variables: The DG space.

        Returns:
            The polynomial degree of the local basis.
        """
        order, _ = tensor_mode_shells(
            variables.trial_basis.nb_basis, int(variables.mesh.dim)
        )
        return order

    def cell_viscosities(
        self, variables: VariablesDG, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Per-cell artificial-viscosity coefficient, from the current DOFs.

        Zero at ``order == 0``, and at ``order == 1`` with ``"decay_rate"``.
        ``order`` is the degree ``p`` of the ``(p + 1)^dim`` tensor basis.

        Args:
            variables: The DG space (mesh + basis) ``dofsl`` lives on.
            dofsl: Current DOFs, ``(n_cells, nb_basis, out_dim)``.

        Returns:
            Per-cell ``nu``, ``(n_cells,)``.
        """
        order = self.basis_order(variables)
        if order == 0 or (self.indicator == "decay_rate" and order < 2):
            return scimba.xp.zeros(dofsl.shape[0])

        mesh = variables.mesh
        dim = int(mesh.dim)
        h_cells = scimba.vmap(lambda i: _cell_size(mesh, i))(
            scimba.xp.arange(mesh.n_cells_total)
        )
        speed = scimba.xp.abs(self.wave_speed(dofsl[:, 0, :]))
        if speed.ndim > 1:
            speed = scimba.xp.max(speed, axis=-1)
        nu_max = self.nu0 * h_cells * speed / order

        if self.indicator == "decay_rate":
            s = decay_rate_smoothness_indicator(dofsl, order, dim)
            ramp = (s - (_DECAY_S0 - _DECAY_KAPPA)) / (2.0 * _DECAY_KAPPA)
            return nu_max * (1.0 - _smoothstep(ramp))

        indicator = modal_smoothness_indicator(dofsl, dim)
        s0 = -4.0 * math.log10(order)
        ramp = (indicator - (s0 - self.kappa)) / (2.0 * self.kappa)
        return nu_max * _smoothstep(ramp)

    def nu_field(self, variables: VariablesDG, dofsl: scimba.xp.ndarray) -> Callable:
        """The viscosity as an ``x -> scalar`` field, piecewise constant per cell.

        Args:
            variables: The DG space ``dofsl`` lives on.
            dofsl: Current DOFs.

        Returns:
            ``x -> nu``, piecewise-constant per cell.
        """
        nu_cells = self.cell_viscosities(variables, dofsl)
        mesh = variables.mesh

        def nu(x):
            # A single-point (1, dim) query returns a scalar cell index.
            _, cell_index = mesh.find_cell_index(x[scimba.xp.newaxis, :])
            return nu_cells[cell_index]

        return nu


class WithArtificialViscosity(AbstractWeakForm):
    r"""Add ``nu(x) grad(u).grad(v)`` (per component for a vector field) to a weak form.

    Exposes ``fields["A"] = nu(x) I``: pair with
    ``SumFlux([base_flux, SIPGFlux(sigma=..., h=None)])`` for the face term.

    Args:
        base: The problem's own spatial weak form.
        nu: The viscosity ``x -> scalar``, e.g. :meth:`ArtificialViscosity.nu_field`.
    """

    def __init__(self, base: AbstractWeakForm, nu: Callable):
        super().__init__(dim=base.dim)
        self.base = base
        dim = base.dim

        def a_field(x):
            return nu(x) * scimba.xp.eye(dim)

        self.A = a_field

    def _base_accessor(self) -> Callable:
        accessor = self._current_pde_accessor or (lambda pytree: pytree)
        return lambda pytree, _a=accessor: _a(pytree).base

    def bilinear_form(self, u: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Wrapped base bilinear form plus the artificial-viscosity diffusion.

        Args:
            u: Trial function.
            v: Test function.

        Returns:
            the bilinear form evaluated at ``u`` and ``v``, with the
            diffusion term added.
        """
        base_term = self.base._eval_bilinear_form(
            u, v, pde_accessor=self._base_accessor()
        )
        fields = self.get_fields()
        A = fields["A"]
        if isinstance(u, ParamScalarFunction):
            diffusion = v.gradient("x").dot(A @ u.gradient("x"))
        else:
            diffusion = ParamVecFunction.cat(
                [
                    v_i.gradient("x").dot(A @ u_i.gradient("x"))
                    for u_i, v_i in zip(u.components(), v.components())
                ]
            )
        return base_term + diffusion

    def linear_form(self, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """The base linear form (the diffusion is bilinear).

        Args:
            v: Test function.

        Returns:
            the linear form of the base form evaluated at ``v``.
        """
        return self.base._eval_linear_form(v, pde_accessor=self._base_accessor())
