"""Physical conservative operators for finite-volume discretisations.

The conservative counterpart of :mod:`abstract_weak_form`, and the generic
:class:`ConservationLawPDE` of a pointwise flux (also used by the PINN models).
"""

from __future__ import annotations

import abc
from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.physical_models.abstract_field_model import AbstractFieldModel
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE


def diffusive_flux(a: scimba.xp.ndarray, jac: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``A grad W``, one row per conserved variable.

    ``A`` takes the shapes of ``TPFADiffusionFlux``: a scalar, a ``(dim,)``
    diagonal, a ``(dim, dim)`` tensor, or ``(n_vars, dim, dim)`` for uncoupled
    components.

    Args:
        a: The diffusion coefficient.
        jac: ``grad W``, shape ``(n_vars, dim)``.

    Returns:
        ``A grad W``, shape ``(n_vars, dim)``.

    Raises:
        ValueError: For a coupled diffusion tensor (more than 3 axes).
    """
    a = scimba.xp.asarray(a)
    if a.ndim == 0:
        return a * jac
    if a.ndim == 1:
        return jac * a
    if a.ndim == 2:
        return jac @ a.T
    if a.ndim == 3:
        return scimba.xp.einsum("vij,vj->vi", a, jac)
    raise ValueError(
        "the diffusion is a scalar, a spatial diagonal or tensor, or one tensor "
        f"per component, not of shape {a.shape}"
    )


def normal_component(
    physical_flux: Any, normal: scimba.xp.ndarray, state: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Contract a physical flux ``F(w)`` with a unit normal: ``F(w) . n``.

    Accepts the flux shapes of :class:`ConservationLawPDE`: ``(n_vars, dim)``,
    ``(dim,)`` for a scalar law, ``(n_vars,)`` in 1D, and a scalar.

    Args:
        physical_flux: The flux of the state ``state``.
        normal: The unit normal, shape ``(dim,)``.
        state: The conserved state the flux was evaluated at.

    Returns:
        The normal flux, of the shape of ``state``.

    Raises:
        ValueError: If the flux shape does not fit the state and the normal.
    """
    physical_flux = scimba.xp.asarray(physical_flux)
    if physical_flux.ndim == 0:
        return scimba.xp.full_like(state, physical_flux * normal[0])
    if physical_flux.ndim == 1:
        if scimba.xp.size(state) == 1 and physical_flux.shape[0] == normal.shape[0]:
            return scimba.xp.full_like(state, scimba.xp.dot(physical_flux, normal))
        if normal.shape[0] == 1:
            return physical_flux * normal[0]
    if physical_flux.ndim == 2 and physical_flux.shape[1] == normal.shape[0]:
        return physical_flux @ normal
    raise ValueError(
        "physical flux shape is incompatible with the state and face normal: "
        f"got {physical_flux.shape}, state {state.shape}, normal {normal.shape}"
    )


class AbstractConservativePDE(AbstractFieldModel):
    """``div(F(u)) - div(A(u) grad(u)) + R(u) = f``.

    Each term is built from a state ``ParamFunction``; the source takes no state.
    """

    @abc.abstractmethod
    def construct_F(self, u: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:  # noqa: N802
        """Build the first-order physical flux ``F(u, x, t, mu)``.

        Args:
            u: The state ``u``, as a ``ParamFunction``.

        Returns:
            the first-order physical flux ``F(u, x, t, mu)``.
        """

    @abc.abstractmethod
    def construct_A(self, u: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:  # noqa: N802
        """Build the diffusion coefficient ``A(u, x, t, mu)``.

        Args:
            u: The state ``u``, as a ``ParamFunction``.

        Returns:
            the diffusion coefficient ``A(u, x, t, mu)``.
        """

    @abc.abstractmethod
    def construct_R(self, u: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:  # noqa: N802
        """Build the reaction ``R(u, x, t, mu)``.

        Args:
            u: The state ``u``, as a ``ParamFunction``.

        Returns:
            the reaction ``R(u, x, t, mu)``.
        """

    def construct_rhs(self) -> PARAM_FUNC_TYPE | None:
        """Build the state-independent source ``f(x, t, mu)``, or ``None``.

        Returns:
            the source ``f(x, t, mu)``, or ``None`` when
                the problem has no state-independent source.
        """
        return None

    def reflect(self, w: Any, normal: Any) -> Any:
        """The mirror state a reflecting ``Wall`` boundary sees.

        Args:
            w: Conserved state on the interior side.
            normal: Outward unit normal of the wall.

        Returns:
            The exterior (mirrored) state.

        Raises:
            NotImplementedError: Unless the PDE says what a mirror is.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not define reflect(): a Wall boundary "
            "needs the physics to say which components are reversed"
        )

    def to_primitive(self, w: Any) -> Any:
        """The primitive variables of one state (a MUSCL reconstruction option).

        Args:
            w: Conserved state, shape ``(n_variables,)``.

        Returns:
            The primitive state, same shape.

        Raises:
            NotImplementedError: Unless the PDE defines primitive variables.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not define primitive variables; "
            "reconstruct the conserved ones (variables='conserved')"
        )

    def to_conserved(self, q: Any) -> Any:
        """Inverse of :meth:`to_primitive`.

        Args:
            q: Primitive state, shape ``(n_variables,)``.

        Returns:
            The conserved state.

        Raises:
            NotImplementedError: Unless the PDE defines primitive variables.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not define primitive variables"
        )

    @property
    def has_primitive_variables(self) -> bool:
        """Whether :meth:`to_primitive` is defined by the PDE."""
        return type(self).to_primitive is not AbstractConservativePDE.to_primitive

    def admissible(self, w: Any) -> Any:
        """Whether one state is physically admissible (finite by default).

        A MUSCL reconstruction falls back to first order in a cell whose
        reconstructed face states are not.

        Args:
            w: Conserved state, shape ``(n_variables,)``.

        Returns:
            A boolean scalar.
        """
        return scimba.xp.all(scimba.xp.isfinite(w))

    @property
    def has_fast_normal_flux(self) -> bool:
        """Whether the PDE provides ``normal_flux(w, n)`` without the flux tensor."""
        return False

    def _eval_F(  # noqa: N802
        self, u: PARAM_FUNC_TYPE, pde_accessor: Callable | None = None
    ) -> PARAM_FUNC_TYPE:
        """Evaluate :meth:`construct_F` with a live PDE accessor."""
        return self._with_accessor(lambda pde: pde.construct_F(u), pde_accessor)

    def _eval_A(  # noqa: N802
        self, u: PARAM_FUNC_TYPE, pde_accessor: Callable | None = None
    ) -> PARAM_FUNC_TYPE:
        """Evaluate :meth:`construct_A` with a live PDE accessor."""
        return self._with_accessor(lambda pde: pde.construct_A(u), pde_accessor)

    def _eval_R(  # noqa: N802
        self, u: PARAM_FUNC_TYPE, pde_accessor: Callable | None = None
    ) -> PARAM_FUNC_TYPE:
        """Evaluate :meth:`construct_R` with a live PDE accessor."""
        return self._with_accessor(lambda pde: pde.construct_R(u), pde_accessor)

    def _eval_rhs(self, pde_accessor: Callable | None = None) -> PARAM_FUNC_TYPE | None:
        """Evaluate :meth:`construct_rhs` with a live PDE accessor."""
        return self._with_accessor(lambda pde: pde.construct_rhs(), pde_accessor)


class ConservationLawPDE(AbstractConservativePDE):
    r"""``W_t + div F(W) = 0`` for a pointwise flux ``F``, scalar or system.

    ``construct_F`` composes the flux with the state (``F << W``), so it serves
    any ``f_type``: finite-volume states of ``x``, space-time PINN networks of
    ``(t, x)``. The flux is returned as the ``(n_vars, dim)`` tensor.

    A concrete law either passes ``flux`` or overrides :meth:`flux`, with its
    parameters as attributes (``EulerPDE``, ``IsentropicEulerPDE``).

    Args:
        flux: The flux ``F(w)``, from ``w`` of shape ``(n_vars,)`` to an array of
            shape ``(n_vars, dim)``; ``(dim,)`` for a scalar law and ``(n_vars,)``
            in 1D are accepted. ``None`` for a subclass overriding :meth:`flux`.
        dim: Physical dimension.
    """

    def __init__(self, flux: Callable | None = None, dim: int = 1):
        super().__init__(dim=dim)
        # Leading underscore: get_fields() would register a public callable.
        self._flux = flux

    def flux(self, w: Any) -> Any:
        """The flux ``F(w)`` on arrays.

        Args:
            w: The conserved state, shape ``(n_vars,)``.

        Returns:
            The flux, of shape ``(n_vars, dim)``, ``(dim,)`` or ``(n_vars,)``.
        """
        return self._flux(w)

    def normal_flux(self, w: Any, n: Any) -> Any:
        """The normal flux ``F(w) . n``, shape ``(n_vars,)``.

        The finite-volume and DG numerical fluxes call this, never ``flux``
        followed by a contraction. The default builds the flux tensor and
        contracts it, so every law works unchanged. Overriding is recommended
        for performance when ``F . n`` has a cheap closed form: written as
        scalar operations per state it avoids building the ``(n_vars, dim)``
        tensor (about 3 to 4 times faster than the tensor route for Euler).
        The override must equal ``flux(w) @ n`` to rounding.

        Args:
            w: The conserved state, shape ``(n_vars,)``.
            n: The unit normal, shape ``(dim,)``.

        Returns:
            The normal flux.
        """
        return normal_component(self.flux(w), n, w)

    @property
    def has_fast_normal_flux(self) -> bool:
        """Whether :meth:`normal_flux` is overridden (the tensor is then skipped)."""
        return type(self).normal_flux is not ConservationLawPDE.normal_flux

    def construct_F(self, u: PARAM_FUNC_TYPE) -> ParamMatrixFunction:  # noqa: N802
        """The flux tensor ``F(u)``, shape ``(n_vars, dim)``.

        Args:
            u: The conserved state.

        Returns:
            The physical flux.
        """
        flux = self.flux << u
        dim = self.dim
        return ParamMatrixFunction(
            flux.dims, lambda *args: flux(*args).reshape(-1, dim), f_type=flux.f_type
        )

    def construct_A(self, u: PARAM_FUNC_TYPE) -> None:  # noqa: N802
        """No diffusion.

        Args:
            u: The conserved state.

        Returns:
            ``None``.
        """
        return None

    def construct_R(self, u: PARAM_FUNC_TYPE) -> None:  # noqa: N802
        """No reaction.

        Args:
            u: The conserved state.

        Returns:
            ``None``.
        """
        return None
