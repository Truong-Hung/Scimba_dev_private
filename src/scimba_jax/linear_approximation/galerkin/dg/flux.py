"""Module for computing Discontinuous Galerkin fluxes."""

import abc
import inspect
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def _flux_key(value: Any) -> Any:
    """A flux attribute value, made hashable if it can be."""
    if isinstance(value, (np.ndarray, scimba.xp.ndarray)):
        array = np.asarray(value)
        return (array.shape, array.dtype.str, array.tobytes())
    if isinstance(value, (list, tuple)):
        parts = tuple(_flux_key(item) for item in value)
        return NotImplemented if NotImplemented in parts else parts
    try:
        hash(value)
    except TypeError:
        return NotImplemented
    return value


class _FluxIdentity:
    """Value equality for a flux, inherited by all its subclasses.

    A flux sits in the scheme's ``aux_data``, which JAX compares to reuse an
    executable. Falls back to identity when an attribute is not hashable.
    """

    def _identity(self):
        """Value key of the flux, computed once."""
        # `_scimba_` attributes are caches, outside the pytree and the key.
        key = self.__dict__.get("_scimba_flux_identity", "unset")
        if key == "unset":
            parts = []
            for name, value in sorted(vars(self).items()):
                if name.startswith("_scimba_"):
                    continue
                item = _flux_key(value)
                if item is NotImplemented:
                    parts = None
                    break
                parts.append((name, item))
            key = None if parts is None else (type(self), tuple(parts))
            self.__dict__["_scimba_flux_identity"] = key
        return key

    def __eq__(self, other: object) -> bool:
        """Two fluxes of the same class and with the same constants."""
        if type(self) is not type(other):
            return NotImplemented
        mine, theirs = self._identity(), other._identity()
        if mine is None or theirs is None:
            return self is other
        return mine == theirs

    def __hash__(self) -> int:
        """Hash of the value key."""
        key = self._identity()
        return id(self) if key is None else hash(key)


class AbstractFlux(_FluxIdentity, ScimbaPytree):
    """Abstract class for numerical fluxes in DG schemes.

    ``jacobian_symmetric = False`` declares a flux whose Jacobian is not
    symmetric (upwind, Riemann): the default Newton-Krylov then uses GMRES.
    """

    jacobian_symmetric = None

    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Compute the numerical flux given left and right variables."""

    @abc.abstractmethod
    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Compute the boundary flux given the interior-side variables.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
                          ``fields`` is a dict ``{name: value}``.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x).
        """

    def for_space(self, space: int) -> "AbstractFlux":
        """The flux of the equation that lives on ``space``.

        A flux reads the whole state at a face, so by default one flux writes
        every equation; :class:`PerSpaceFlux` gives one per space.

        Args:
            space: The space of the equation being assembled.

        Returns:
            This flux.
        """
        return self


class CenteredFlux(AbstractFlux):
    """Central flux ``{u} v`` of a first-order (advection) term.

    For the Laplacian, use :class:`SIPGFlux`.
    """

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Central flux between the two sides' traces, test function included."""
        uL, vL, _graduL, _gradvL, _nL, _fieldsL = varL
        uR, vR, _graduR, _gradvR, _nR, _fieldsR = varR
        avg = 0.5 * (uL + uR)
        return avg * vL, -avg * vR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Boundary flux against the ghost state ``u = g``.

        Args:
            var_interior: ``(u, v, gradu, gradv, fields)`` from the interior cell.
            n_interior: Outward normal of the interior cell.
            dirichlet_val: Prescribed value ``g(x)``.

        Returns:
            The boundary contribution, test function included.
        """
        u, v, _gradu, _gradv, _fields = var_interior
        return 0.5 * (u + dirichlet_val) * v


_FIELD_HELP = {
    "A": "the diffusion tensor: a model whose get_fields() exposes 'A' "
    "(LaplacianWeakForm, EllipticWeakForm and the other elliptic weak forms do)",
    "D": "the diagonal diffusivity (out_dim,): a model exposing 'D', for "
    "DiagonalSIPGFlux",
    "h_face": "the face size, added by the DG assembly (EllipticDGscheme and "
    "the interface flux); a flux called by hand must be given it, or built "
    "with a global h",
}


def _field(fields: Any, name: str) -> Any:
    """``fields[name]``, with a message that says how to provide a missing field."""
    try:
        return fields[name]
    except KeyError:
        help_ = _FIELD_HELP.get(name, "a field of the model's get_fields()")
        raise KeyError(
            f"the DG flux needs the field {name!r} ({help_}); the fields "
            f"present are {sorted(fields)}."
        ) from None


def _apply_diffusion(
    A: scimba.xp.ndarray,  # noqa: N803
    grad: scimba.xp.ndarray,
) -> scimba.xp.ndarray:
    """Apply a diffusion tensor to a gradient or a Jacobian."""
    if grad.ndim == 1:
        return A @ grad
    return scimba.xp.einsum("jk,ik->ij", A, grad)


class SIPGFlux(AbstractFlux):
    """Symmetric interior penalty (SIPG) flux for ``-div(A grad u) = f``.

    ``A`` is read from ``fields["A"]`` (the identity for ``LaplacianWeakForm``)
    and shared by every component; see :class:`DiagonalSIPGFlux` for a
    per-component diffusivity.

    Args:
        sigma: Penalty constant, ``p (p + 1)`` on affine cells; use
            ``2 p (p + 1)`` or more on curved cells.
        h: Global mesh size, or ``None`` for each face's own size (needed on
            mapped, block-structured or unstructured meshes).
    """

    def __init__(self, sigma: float, h: float | None = None):
        super().__init__()
        self.sigma = float(sigma)
        self.h = None if h is None else float(h)
        self.penalty = None if h is None else float(sigma) / float(h)

    def _penalty(self, fields: Any) -> Any:
        """Penalty coefficient, global or taken from the face."""
        if self.penalty is not None:
            return self.penalty
        return self.sigma / _field(fields, "h_face")

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """SIPG interior flux between the two sides' traces."""
        uL, vL, graduL, gradvL, nL, fieldsL = varL
        uR, vR, graduR, gradvR, nR, fieldsR = varR

        AL = _field(fieldsL, "A")
        AR = _field(fieldsR, "A")

        avg_A = 0.5 * (AL + AR)
        avg_A_grad_u = 0.5 * (
            _apply_diffusion(AL, graduL) + _apply_diffusion(AR, graduR)
        )
        jump_u = uL - uR
        avg_dot_nL = avg_A_grad_u @ nL
        # Penalty scaled by n^T <A> n, so that it dominates an anisotropic A.
        penalty_eff = self._penalty(fieldsL) * (nL @ avg_A @ nL)

        fluxL = (
            -avg_dot_nL * vL
            - 0.5 * (_apply_diffusion(AL, gradvL) @ nL) * jump_u
            + penalty_eff * jump_u * vL
        )
        fluxR = (
            avg_dot_nL * vR
            + 0.5 * (_apply_diffusion(AR, gradvR) @ nR) * jump_u
            - penalty_eff * jump_u * vR
        )
        return fluxL, fluxR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """SIPG boundary flux against the ghost state ``u = g``.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x).

        Returns:
            The SIPG boundary contribution.
        """
        u, v, gradu, gradv, fields = var_interior
        A = _field(fields, "A")
        penalty_eff = self._penalty(fields) * (n_interior @ A @ n_interior)
        jump_u = u - dirichlet_val
        return (
            -_apply_diffusion(A, gradu) @ n_interior * v
            - (_apply_diffusion(A, gradv) @ n_interior) * jump_u
            + penalty_eff * jump_u * v
        )


def _complex_diffusion(fields: Any, grad: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``Λ grad u`` on a complex field, ``Λ`` complex; the identity without one."""
    if "diffusion" not in fields:
        return grad
    by_re = scimba.xp.einsum("ij,cj->ci", _field(fields, "diffusion"), grad)
    by_im = scimba.xp.einsum("ij,cj->ci", _field(fields, "diffusion_im"), grad)
    return scimba.xp.stack([by_re[0] - by_im[1], by_re[1] + by_im[0]])


def _symmetry_term(
    fields: Any, gradv: scimba.xp.ndarray, n: scimba.xp.ndarray, jump: scimba.xp.ndarray
):
    """``[u] (Λ grad v)·n`` as a complex product, one entry per test component."""
    if "diffusion" not in fields:
        return (gradv @ n) * jump
    by_re = scimba.xp.einsum("ij,cj->ci", _field(fields, "diffusion"), gradv) @ n
    by_im = scimba.xp.einsum("ij,cj->ci", _field(fields, "diffusion_im"), gradv) @ n
    return scimba.xp.stack(
        [
            jump[0] * by_re[0] - jump[1] * by_im[0],
            jump[0] * by_im[1] + jump[1] * by_re[1],
        ]
    )


def _times_i(c: scimba.xp.ndarray, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``(i c) w`` componentwise on the real pair ``(re, im)``."""
    return scimba.xp.stack([-c[1] * w[0], c[0] * w[1]])


class HelmholtzSIPGFlux(AbstractFlux):
    """Interior penalty flux of the Helmholtz operator, ``u = (u_re, u_im)``.

    For ``HelmholtzWeakForm`` (volume term ``-∫ Λ ∇u·∇v``), the faces add
    ``{Λ ∇u}·n [v] + [u] {Λ ∇v}·n - (σ/h) (n·{Re Λ}·n) [u][v]``, with ``Λ`` the
    PML tensor or the identity. ``alpha``/``beta`` add the UWVF jumps
    ``i α k [u][v] + i (β/k) [∂_n u][∂_n v]`` (``sigma = 0, alpha = beta = 1/2``
    is the UWVF flux). Absorbing boundaries are model conditions (``Sommerfeld``).

    Args:
        sigma: Penalty constant, ``15 p (p + 1)`` in the Helmholtz examples.
        h: A global mesh size, or None for each face's own.
        k: The reference wavenumber of the UWVF terms (required with them).
        alpha: Weight of ``i k [u][v]``.
        beta: Weight of ``i / k [∂_n u][∂_n v]``.

    Raises:
        ValueError: If ``alpha`` or ``beta`` is given without ``k``.
    """

    def __init__(
        self,
        sigma: float,
        h: float | None = None,
        k: float | None = None,
        alpha: float = 0.0,
        beta: float = 0.0,
    ):
        super().__init__()
        if (alpha or beta) and k is None:
            raise ValueError("the UWVF terms (alpha, beta) need the wavenumber k")
        self.sigma = float(sigma)
        self.h = None if h is None else float(h)
        self.k = None if k is None else float(k)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def _penalty(self, fields: Any) -> Any:
        """``sigma / h``, ``h`` global or the face's."""
        h = _field(fields, "h_face") if self.h is None else self.h
        return self.sigma / h

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """The interior faces."""
        uL, vL, graduL, gradvL, nL, fieldsL = varL
        uR, vR, graduR, gradvR, nR, fieldsR = varR
        avg_flux = 0.5 * (
            _complex_diffusion(fieldsL, graduL) + _complex_diffusion(fieldsR, graduR)
        )
        jump_u = uL - uR
        normal_weight = 1.0
        if "diffusion" in fieldsL:
            avg_re = 0.5 * (_field(fieldsL, "diffusion") + _field(fieldsR, "diffusion"))
            normal_weight = nL @ avg_re @ nL
        penalty = self._penalty(fieldsL) * normal_weight
        fluxL = (
            (avg_flux @ nL) * vL
            + 0.5 * _symmetry_term(fieldsL, gradvL, nL, jump_u)
            - penalty * jump_u * vL
        )
        fluxR = (
            (avg_flux @ nR) * vR
            - 0.5 * _symmetry_term(fieldsR, gradvR, nR, jump_u)
            + penalty * jump_u * vR
        )
        if self.alpha or self.beta:
            t, s = self.alpha * self.k, self.beta / self.k
            jump_dn = graduL @ nL + graduR @ nR
            fluxL = (
                fluxL + t * _times_i(jump_u, vL) + s * _times_i(jump_dn, gradvL @ nL)
            )
            fluxR = (
                fluxR - t * _times_i(jump_u, vR) + s * _times_i(jump_dn, gradvR @ nR)
            )
        return fluxL, fluxR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """A Dirichlet boundary, weakly: the same flux against ``u = g``.

        Args:
            var_interior: ``(u, v, grad u, grad v, fields)``.
            n_interior: The outward normal.
            dirichlet_val: ``g(x)``, ``(2,)``.

        Returns:
            The contribution.
        """
        u, v, gradu, gradv, fields = var_interior
        jump_u = u - dirichlet_val
        normal_weight = 1.0
        if "diffusion" in fields:
            normal_weight = n_interior @ _field(fields, "diffusion") @ n_interior
        penalty = self._penalty(fields) * normal_weight
        return (
            (_complex_diffusion(fields, gradu) @ n_interior) * v
            + _symmetry_term(fields, gradv, n_interior, jump_u)
            - penalty * jump_u * v
        )


class StokesDGFlux(AbstractFlux):
    """Interior penalty flux of (Navier-)Stokes on a velocity-pressure state.

    Velocity on space 0, pressure on space 1, volume terms from
    ``StokesWeakForm`` / ``NavierStokesWeakForm``. Faces: SIPG on each velocity
    component, ``{p} [v.n]`` and ``{q} [u.n]`` (symmetric system), and with
    ``convection`` the upwind term of ``((w.grad) u, v)``. The pressure's
    Dirichlet datum is not read.

    Args:
        dim: Physical dimension (the velocity's component count).
        viscosity: ``nu``.
        sigma: Penalty constant, ``p (p + 1)`` or more (see ``SIPGFlux``).
        h: Global mesh size, or ``None`` (default) for each face's own size
            ``_field(fields, "h_face")``, as ``SIPGFlux`` (needed on mapped,
            block-structured or unstructured meshes).
        convection: Add the upwind convection face terms (Navier-Stokes).
    """

    def __init__(
        self,
        dim: int,
        viscosity: float,
        sigma: float,
        h: float | None = None,
        convection: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        # scimba.xp: varies with Re without recompiling.
        self.viscosity = scimba.xp.asarray(viscosity, dtype=float)
        self.sigma = float(sigma)
        self.h = None if h is None else float(h)
        self.convection = bool(convection)

    def _penalty(self, fields: Any) -> Any:
        """``sigma nu / h``, ``h`` global or the face's own."""
        h = _field(fields, "h_face") if self.h is None else self.h
        return self.sigma * self.viscosity / h

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Interior face, both sides."""
        uL, vL, graduL, gradvL, nL, fieldsL = varL
        uR, vR, graduR, gradvR, nR, _ = varR
        d, nu = self.dim, self.viscosity
        penalty = self._penalty(fieldsL)
        velL, velR = uL[:d], uR[:d]
        jump = velL - velR
        avg_flux = 0.5 * nu * (graduL[:d] + graduR[:d]) @ nL  # (d,)
        p_avg = 0.5 * (uL[d] + uR[d])
        normal_jump = velL @ nL + velR @ nR

        momentumL = (
            -avg_flux * vL[:d]
            - 0.5 * nu * (gradvL[:d] @ nL) * jump
            + penalty * jump * vL[:d]
            + p_avg * nL * vL[:d]
        )
        momentumR = (
            avg_flux * vR[:d]
            + 0.5 * nu * (gradvR[:d] @ nR) * jump
            - penalty * jump * vR[:d]
            + p_avg * nR * vR[:d]
        )
        if self.convection:
            wn = 0.5 * (velL + velR) @ nL
            momentumL = momentumL - scimba.xp.minimum(wn, 0.0) * jump * vL[:d]
            momentumR = momentumR + scimba.xp.minimum(-wn, 0.0) * jump * vR[:d]
        continuityL = 0.5 * vL[d] * normal_jump
        continuityR = 0.5 * vR[d] * normal_jump
        return (
            scimba.xp.concatenate([momentumL, continuityL[None]]),
            scimba.xp.concatenate([momentumR, continuityR[None]]),
        )

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Boundary face, against the velocity's Dirichlet data.

        Args:
            var_interior: ``(u, v, grad u, grad v, fields)`` from the interior.
            n_interior: Outward normal.
            dirichlet_val: The concatenated data of every space; the first
                ``dim`` entries are the velocity's.

        Returns:
            The contribution, one entry per state component.
        """
        u, v, gradu, gradv, fields = var_interior
        d, nu = self.dim, self.viscosity
        penalty = self._penalty(fields)
        g = dirichlet_val[:d]
        jump = u[:d] - g
        momentum = (
            -nu * (gradu[:d] @ n_interior) * v[:d]
            - nu * (gradv[:d] @ n_interior) * jump
            + penalty * jump * v[:d]
            + u[d] * n_interior * v[:d]
        )
        if self.convection:
            gn = g @ n_interior
            momentum = momentum - scimba.xp.minimum(gn, 0.0) * jump * v[:d]
        continuity = v[d] * (jump @ n_interior)
        return scimba.xp.concatenate([momentum, continuity[None]])


class DiagonalSIPGFlux(SIPGFlux):
    """SIPG flux for a per-component diffusion ``diag(D_1, ..., D_n)``.

    Reads the ``(out_dim,)`` diffusivity from ``_field(fields, "D")``, for instance
    from ``DiagonalReactionDiffusionWeakForm``. Same arguments as
    :class:`SIPGFlux`.
    """

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Diagonal SIPG interior flux between the two sides' traces."""
        uL, vL, graduL, gradvL, nL, fieldsL = varL
        uR, vR, graduR, gradvR, nR, fieldsR = varR

        DL = _field(fieldsL, "D")
        DR = _field(fieldsR, "D")

        dun_L = graduL @ nL
        dun_R = graduR @ nL
        avg_D_dun = 0.5 * (DL * dun_L + DR * dun_R)
        jump_u = uL - uR
        dvn_L = gradvL @ nL
        dvn_R = gradvR @ nR
        # Penalty scaled by <D>, the diagonal analogue of n^T <A> n.
        penalty_eff = self._penalty(fieldsL) * (0.5 * (DL + DR))

        fluxL = -avg_D_dun * vL - 0.5 * DL * dvn_L * jump_u + penalty_eff * jump_u * vL
        fluxR = avg_D_dun * vR + 0.5 * DR * dvn_R * jump_u - penalty_eff * jump_u * vR
        return fluxL, fluxR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Diagonal SIPG boundary flux against the ghost state ``u = g``.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x).

        Returns:
            The diagonal SIPG boundary contribution.
        """
        u, v, gradu, gradv, fields = var_interior
        D = _field(fields, "D")
        dun = gradu @ n_interior
        dvn = gradv @ n_interior
        jump_u = u - dirichlet_val
        penalty_eff = self._penalty(fields) * D
        return -D * dun * v - D * dvn * jump_u + penalty_eff * jump_u * v


class NIPGFlux(AbstractFlux):
    """Non-symmetric interior penalty (NIPG) flux.

    SIPG with the sign of ``<[u], {A grad v}>`` reversed: L2 rate ``O(h^p)``
    instead of ``O(h^{p+1})`` (Rivière, Wheeler and Girault, in Arnold et al.
    2002). The penalty is scaled by ``n^T {A} n`` exactly as in
    :class:`SIPGFlux` (it dominates an anisotropic ``A``); for ``A = I`` this
    factor is 1. Before 2026-11-13 the factor was missing in NIPG.

    Args:
        sigma: Penalty constant, typically ``p (p + 1)``.
        h: Global mesh size, or ``None`` for each face's own size.
    """

    def __init__(self, sigma: float, h: float | None = None):
        super().__init__()
        self.sigma = float(sigma)
        self.h = None if h is None else float(h)
        self.penalty = None if h is None else float(sigma) / float(h)

    def _penalty(self, fields: Any) -> Any:
        """Penalty coefficient, global or taken from the face."""
        if self.penalty is not None:
            return self.penalty
        return self.sigma / _field(fields, "h_face")

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """NIPG interior flux between the two sides' traces."""
        uL, vL, graduL, gradvL, nL, fieldsL = varL
        uR, vR, graduR, gradvR, nR, fieldsR = varR

        AL = _field(fieldsL, "A")
        AR = _field(fieldsR, "A")

        avg_A = 0.5 * (AL + AR)
        avg_A_grad_u = 0.5 * (
            _apply_diffusion(AL, graduL) + _apply_diffusion(AR, graduR)
        )
        jump_u = uL - uR
        avg_dot_nL = avg_A_grad_u @ nL
        # Penalty scaled by n^T <A> n, as in SIPGFlux.
        penalty_eff = self._penalty(fieldsL) * (nL @ avg_A @ nL)

        fluxL = (
            -avg_dot_nL * vL
            + 0.5 * (_apply_diffusion(AL, gradvL) @ nL) * jump_u
            + penalty_eff * jump_u * vL
        )
        fluxR = (
            avg_dot_nL * vR
            - 0.5 * (_apply_diffusion(AR, gradvR) @ nR) * jump_u
            - penalty_eff * jump_u * vR
        )
        return fluxL, fluxR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """NIPG boundary flux against the ghost state ``u = g``.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x).

        Returns:
            The NIPG boundary contribution.
        """
        u, v, gradu, gradv, fields = var_interior
        A = _field(fields, "A")
        penalty_eff = self._penalty(fields) * (n_interior @ A @ n_interior)
        jump_u = u - dirichlet_val
        return (
            -_apply_diffusion(A, gradu) @ n_interior * v
            + (_apply_diffusion(A, gradv) @ n_interior) * jump_u
            + penalty_eff * jump_u * v
        )


class BabuSkaZlamalFlux(AbstractFlux):
    """Babuška-Zlámal flux: a pure penalty ``mu [u][v]`` on the jump.

    Inconsistent; optimal with the superpenalty ``mu = eta h^{-(2p+1)}``
    (Arnold et al. 2002, Table 3.2).

    Args:
        mu: Superpenalty constant, typically ``eta * h^{-(2p+1)}``.
    """

    def __init__(self, mu: float):
        super().__init__()
        self.mu = float(mu)

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """BZ interior flux: a pure jump penalty, no gradient-averaging term."""
        # mu [[u]].[[v]] = mu (uL - uR)(vL - vR), since nR = -nL.
        uL, vL, _graduL, _gradvL, _nL, _fieldsL = varL
        uR, vR, _graduR, _gradvR, _nR, _fieldsR = varR
        jump_u = uL - uR
        return self.mu * jump_u * vL, -self.mu * jump_u * vR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """BZ boundary flux: a pure jump penalty against the ghost state.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x).

        Returns:
            The BZ boundary contribution.
        """
        u, v, _gradu, _gradv, _fields = var_interior
        return self.mu * (u - dirichlet_val) * v


class MagnetoStaticSIPGFlux(SIPGFlux):
    """SIPG flux for magneto-static problems, with the magnetization source.

    Expects ``MagnetoStaticWeakForm`` to expose the magnetization ``M(x)`` as a
    field, so it arrives in ``_field(fields, "M")`` (built by ``get_fields()``). The
    interface source ``sigma_m = [[M]].n_L = (M_L - M_R).n_L`` is computed from
    the jump of the magnetization across each interior face.
    """

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """SIPG interior flux plus the magnetization jump source term."""
        fluxL, fluxR = super().__call__(varL, varR)
        _, vL, _, _, nL, fieldsL = varL
        _, vR, _, _, _, fieldsR = varR
        m_left = _field(fieldsL, "M")
        m_right = _field(fieldsR, "M")
        sigma_m = (m_left - m_right) @ nL  # [[M]].n_L
        return fluxL - sigma_m * vL / 2, fluxR - sigma_m * vR / 2


class NLSIPGFlux(SIPGFlux):
    """SIPG flux for nonlinear diffusion ``-div(A(x, u) grad u) = f``.

    Same as :class:`SIPGFlux`; ``fields["A"]`` is evaluated at the trace.
    """


class _TracePenaltyFlux(SIPGFlux):
    """Interior penalty on one trace of a vector field, the other trace left free.

    ``-{D u}.[T v] - {D v}.[T u] + sigma/h [T u].[T v]``, with ``T`` the trace
    a vector element glues and ``D`` the derivative its weak form integrates
    by parts, all three times :meth:`_scale`. One row per side (a vector
    element has one coefficient per shape function).
    """

    def _scale(self) -> Any:
        """The coefficient of the three terms (a viscosity); 1 by default."""
        return 1.0

    @staticmethod
    def _trace(normal: Any, w: Any) -> Any:
        """The trace ``T`` of ``w`` on a face of normal ``normal``."""
        raise NotImplementedError

    @staticmethod
    def _derivative(jacobian: Any, normal: Any) -> Any:
        """``D`` of a field on the face, from its Jacobian ``d w_i / d x_j``."""
        raise NotImplementedError

    @staticmethod
    def _check(u: Any, normal: Any) -> None:
        if u.shape != normal.shape:
            raise ValueError(
                f"{u.shape} components against a normal of {normal.shape}: this "
                "flux reads one vector field of the space's dimension (a vector "
                "element with one field)."
            )

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Interior-penalty rows of both sides, test functions included."""
        uL, vL, jac_uL, jac_vL, nL, fieldsL = varL
        uR, vR, jac_uR, jac_vR, _nR, _fieldsR = varR
        self._check(uL, nL)
        xp = scimba.xp
        jump = self._trace(nL, uL - uR)
        average = 0.5 * (self._derivative(jac_uL, nL) + self._derivative(jac_uR, nL))
        penalty = self._penalty(fieldsL)
        # Both sides' test traces are taken with the left normal: [T v] = T(vL - vR).
        t_left, t_right = self._trace(nL, vL), self._trace(nL, vR)
        flux_left = (
            -xp.sum(average * t_left)
            - 0.5 * xp.sum(self._derivative(jac_vL, nL) * jump)
            + penalty * xp.sum(jump * t_left)
        )
        flux_right = (
            xp.sum(average * t_right)
            - 0.5 * xp.sum(self._derivative(jac_vR, nL) * jump)
            - penalty * xp.sum(jump * t_right)
        )
        scale = self._scale()
        return scale * xp.reshape(flux_left, (1,)), scale * xp.reshape(flux_right, (1,))

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Nitsche imposition of the glued trace of ``g``.

        Args:
            var_interior: ``(u, v, jac_u, jac_v, fields)`` from the interior cell.
            n_interior: Outward normal of the interior cell.
            dirichlet_val: Prescribed field ``g(x)``; only its trace is imposed.

        Returns:
            The boundary contribution, shape ``(1,)``.
        """
        u, v, jac_u, jac_v, fields = var_interior
        self._check(u, n_interior)
        xp = scimba.xp
        jump = self._trace(n_interior, u - dirichlet_val)
        t_v = self._trace(n_interior, v)
        value = (
            -xp.sum(self._derivative(jac_u, n_interior) * t_v)
            - xp.sum(self._derivative(jac_v, n_interior) * jump)
            + self._penalty(fields) * xp.sum(jump * t_v)
        )
        return self._scale() * xp.reshape(value, (1,))


class HdivSIPGFlux(_TracePenaltyFlux):
    """Interior penalty on the normal trace, for ``u - grad div u = f`` in H(div).

    ``-{div u}[v.n] - {div v}[u.n] + sigma/h [u.n][v.n]``: what integrating
    ``-grad div u . v`` by parts leaves on a face where ``u.n`` may jump
    (Raviart-Thomas patches glued weakly). The tangential trace stays free, as
    in a conforming RT space.

    Args:
        sigma: Penalty constant; ``10 (k + 1)^2`` is safe for RT_k on mapped
            cells.
        h: Global mesh size, or ``None`` for each face's own size.
    """

    @staticmethod
    def _trace(normal: Any, w: Any) -> Any:
        return w @ normal

    @staticmethod
    def _derivative(jacobian: Any, normal: Any) -> Any:
        return scimba.xp.trace(jacobian)


class HcurlSIPGFlux(_TracePenaltyFlux):
    """Interior penalty on the tangential trace, for ``curl curl u + u = f``.

    ``-{curl u}.[n x v] - {curl v}.[n x u] + sigma/h [n x u].[n x v]``: what
    integrating ``curl curl u . v`` by parts leaves on a face where ``n x u``
    may jump (Nedelec patches glued weakly). In 2D the curl and ``n x w`` are
    scalars. The normal trace stays free, as in a conforming Nedelec space.

    Args:
        sigma: Penalty constant; ``10 (k + 1)^2`` is safe for N_k on mapped
            cells.
        h: Global mesh size, or ``None`` for each face's own size.
    """

    @staticmethod
    def _trace(normal: Any, w: Any) -> Any:
        if normal.shape[-1] == 2:
            return normal[0] * w[1] - normal[1] * w[0]
        return scimba.xp.cross(normal, w)

    @staticmethod
    def _derivative(jacobian: Any, normal: Any) -> Any:
        if jacobian.shape[-1] == 2:
            return jacobian[1, 0] - jacobian[0, 1]
        return scimba.xp.stack(
            [
                jacobian[2, 1] - jacobian[1, 2],
                jacobian[0, 2] - jacobian[2, 0],
                jacobian[1, 0] - jacobian[0, 1],
            ]
        )


class TangentialSIPGFlux(_TracePenaltyFlux):
    """Interior penalty on the tangential trace, for ``nu (grad u, grad v)``.

    ``nu (-{grad u n}.[v_t] - {grad v n}.[u_t] + sigma/h [u_t].[v_t])`` with
    ``w_t = w - (w.n) n``: the viscous term of Stokes on a divergence-conforming
    velocity (the spline H(div) member, Evans-Hughes), whose normal trace is
    glued by the extraction. ``boundary_call`` is Nitsche on the tangential
    trace.

    Args:
        sigma: Penalty constant, ``10 (p + 1)^2`` is safe on mapped cells.
        h: Global mesh size, or ``None`` for each face's own size.
        viscosity: ``nu`` (an array: a batch may vary it).
    """

    def __init__(self, sigma: float, h: float | None = None, viscosity: Any = 1.0):
        super().__init__(sigma, h)
        self.viscosity = scimba.xp.asarray(viscosity, dtype=float)

    def _scale(self) -> Any:
        return self.viscosity

    @staticmethod
    def _trace(normal: Any, w: Any) -> Any:
        return w - (w @ normal) * normal

    @staticmethod
    def _derivative(jacobian: Any, normal: Any) -> Any:
        return jacobian @ normal


class UpwindFlux(AbstractFlux):
    """Upwind face term of the advection ``b . grad u``.

    The advection volume term is non-conservative, so the face term carries
    both the coupling and the penalty: ``-(b.n) [u] {v} + 1/2 |b.n| [u] [v]``.
    ``b`` is read from ``_field(fields, "b")``.

    Args:
        scale: Multiplier on the jump penalty only: ``1`` is upwind, ``0``
            centred.
    """

    jacobian_symmetric = False

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = float(scale)

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """``-(b.n) [[u]] {{v}} + scale/2 |b.n| [[u]] [[v]]`` on an interior face."""
        uL, vL, _, _, nL, fieldsL = varL
        uR, vR, _, _, _, fieldsR = varR

        b_avg = 0.5 * (_field(fieldsL, "b") + _field(fieldsR, "b"))
        bn = b_avg @ nL
        penalty = 0.5 * self.scale * scimba.xp.abs(bn)
        coupling = 0.5 * bn  # {{v}} = (vL + vR) / 2, hence the same sign on both
        jump_u = uL - uR
        return (penalty - coupling) * jump_u * vL, (-penalty - coupling) * jump_u * vR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Upwind term against the prescribed trace, zero on outflow faces.

        Args:
            var_interior: ``(u, v, gradu, gradv, fields)``.
            n_interior: Outward normal of the interior cell.
            dirichlet_val: Prescribed trace ``g(x)``.

        Returns:
            The contribution of this face.
        """
        u, v, _, _, fields = var_interior
        bn = _field(fields, "b") @ n_interior
        weight = 0.5 * self.scale * scimba.xp.abs(bn) - 0.5 * bn
        # scale = 1: |b.n| (u - g) v on inflow (b.n < 0), zero on outflow.
        return weight * (u - dirichlet_val) * v


def two_wave_flux(
    f_left: Any, f_right: Any, u_left: Any, u_right: Any, s_left: Any, s_right: Any
) -> Any:
    """The HLL flux of two bounding wave speeds ``S_L <= S_R`` (Toro, sec. 10.3).

    ``F_L`` if ``S_L >= 0``, ``F_R`` if ``S_R <= 0``, else
    ``(S_R F_L - S_L F_R + S_L S_R (u_R - u_L)) / (S_R - S_L)``. Shared by the
    DG approximate Riemann fluxes and the finite-volume ``HLLFlux``.

    Args:
        f_left: The normal physical flux of the left state.
        f_right: The normal physical flux of the right state.
        u_left: The left state.
        u_right: The right state.
        s_left: The lower wave speed.
        s_right: The upper wave speed.

    Returns:
        The numerical flux.
    """
    # scimba.xp.where evaluates both branches: avoid 0/0 in the unused one.
    safe_denom = scimba.xp.where(
        (s_left >= 0.0) | (s_right <= 0.0), 1.0, s_right - s_left
    )
    middle = (
        s_right * f_left - s_left * f_right + s_left * s_right * (u_right - u_left)
    ) / safe_denom
    return scimba.xp.where(
        s_left >= 0.0, f_left, scimba.xp.where(s_right <= 0.0, f_right, middle)
    )


def rusanov_flux(
    f_left: Any, f_right: Any, u_left: Any, u_right: Any, alpha: Any
) -> Any:
    """The Rusanov flux ``{F.n} - alpha/2 (u_R - u_L)``.

    Shared by the DG ``LocalLaxFriedrichsFlux`` and the finite-volume
    ``RusanovFlux``.

    Args:
        f_left: The normal physical flux of the left state.
        f_right: The normal physical flux of the right state.
        u_left: The left state.
        u_right: The right state.
        alpha: The wave-speed bound.

    Returns:
        The numerical flux.
    """
    return 0.5 * (f_left + f_right) - 0.5 * alpha * (u_right - u_left)


class ApproximateRiemannFlux(AbstractFlux):
    r"""Two-wave approximate Riemann flux for a 1D law ``u_t + f(u)_x = 0``.

    ``F = F_L`` if ``S_L >= 0``, ``F_R`` if ``S_R <= 0``, else
    ``(S_R F_L - S_L F_R + S_L S_R (u_R - u_L)) / (S_R - S_L)`` (Toro, sec.
    10.3). Subclasses give the wave speeds ``S_L <= S_R``. For HLL, HLLC or Roe,
    use :class:`HyperbolicFluxDG`.

    Args:
        flux_fn: The flux ``f(u)``, applied to the traces; ``(out_dim,) ->
            (out_dim,)`` for a system, elementwise for a scalar law.
    """

    def __init__(self, flux_fn: Callable):
        super().__init__()
        self.flux_fn = flux_fn

    @abc.abstractmethod
    def _wave_speeds(self, a: Any, b: Any) -> Any:
        """The two bounding wave speeds ``S_L <= S_R``."""

    def _riemann_x(self, a, b):
        sL, sR = self._wave_speeds(a, b)
        return two_wave_flux(self.flux_fn(a), self.flux_fn(b), a, b, sL, sR)

    def _numerical_flux(self, uL, uR, nL):  # noqa: N803
        # The formula assumes the left state at smaller x: swap when nL = -1.
        sign = nL[0]
        a = scimba.xp.where(sign > 0, uL, uR)
        b = scimba.xp.where(sign > 0, uR, uL)
        return sign * self._riemann_x(a, b)

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Approximate-Riemann interior flux between the two sides' traces."""
        uL, vL, _graduL, _gradvL, nL, _fieldsL = varL
        uR, vR, _graduR, _gradvR, _nR, _fieldsR = varR
        f_hat = self._numerical_flux(uL, uR, nL)
        return f_hat * vL, -f_hat * vR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Approximate-Riemann boundary flux against the ghost state.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x).

        Returns:
            The approximate-Riemann boundary contribution.
        """
        u, v, _gradu, _gradv, _fields = var_interior
        f_hat = self._numerical_flux(u, dirichlet_val, n_interior)
        return f_hat * v


class LocalLaxFriedrichsFlux(ApproximateRiemannFlux):
    r"""Local Lax-Friedrichs (Rusanov) flux.

    ``f_hat = {f(u).n} - (alpha/2) [u]`` with ``alpha = max(|f'(uL)|,
    |f'(uR)|)`` at each face. For a system, ``dflux_fn`` returns one wave-speed
    bound shared by every component. A two-argument ``flux_fn(u, n)`` selects
    the multi-dimensional form.

    Args:
        flux_fn: ``f(u)`` in 1D, or ``f(u, n)``, the flux contracted with the
            unit normal, in any dimension.
        dflux_fn: Wave-speed bound ``u -> |f'(u)|``, without the normal.
    """

    def __init__(self, flux_fn: Callable, dflux_fn: Callable):
        super().__init__(flux_fn)
        self.dflux_fn = dflux_fn
        n_params = sum(
            1
            for param in inspect.signature(flux_fn).parameters.values()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )
        self._nd = n_params >= 2

    def _wave_speeds(self, a, b):
        alpha = scimba.xp.maximum(
            scimba.xp.abs(self.dflux_fn(a)), scimba.xp.abs(self.dflux_fn(b))
        )
        return -alpha, alpha

    def _numerical_flux_nd(self, uL, uR, n):  # noqa: N803
        alpha = scimba.xp.maximum(
            scimba.xp.abs(self.dflux_fn(uL)), scimba.xp.abs(self.dflux_fn(uR))
        )
        return rusanov_flux(self.flux_fn(uL, n), self.flux_fn(uR, n), uL, uR, alpha)

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Rusanov interior flux, ND branch if built with a 2-argument ``flux_fn``."""
        if not self._nd:
            return super().__call__(varL, varR)
        uL, vL, _graduL, _gradvL, nL, _fieldsL = varL
        uR, vR, _graduR, _gradvR, _nR, _fieldsR = varR
        f_hat = self._numerical_flux_nd(uL, uR, nL)
        return f_hat * vL, -f_hat * vR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Rusanov boundary flux, ND branch if built with a 2-argument ``flux_fn``.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x).

        Returns:
            The Rusanov boundary contribution.
        """
        if not self._nd:
            return super().boundary_call(var_interior, n_interior, dirichlet_val)
        u, v, _gradu, _gradv, _fields = var_interior
        f_hat = self._numerical_flux_nd(u, dirichlet_val, n_interior)
        return f_hat * v


class LaxFriedrichsFlux(ApproximateRiemannFlux):
    r"""Global Lax-Friedrichs flux, ``S_L = -alpha``, ``S_R = alpha`` fixed.

    More diffusive than :class:`LocalLaxFriedrichsFlux` where the local wave
    speed is below ``alpha``.

    Args:
        flux_fn: The flux ``f(u)``, applied to the traces.
        alpha: Global wave-speed bound (``>= max |f'(u)|`` over every state
            the run will visit).
    """

    def __init__(self, flux_fn: Callable, alpha: float):
        super().__init__(flux_fn)
        self.alpha = float(alpha)

    def _wave_speeds(self, a, b):
        return -self.alpha, self.alpha


class HyperbolicFluxDG(AbstractFlux):
    r"""A DG flux built from a finite-volume Riemann flux.

    Applies a solver of ``finite_volume.hyperbolic`` (Rusanov, HLL, HLLC, Roe)
    to the DG traces. The physical flux ``F(w)`` returns the
    ``(n_variables, dim)`` tensor (``(n_variables,)`` in 1D).

    Args:
        fv_flux: A finite-volume flux, ``first_order(model, u_left, u_right,
            context)``.
        physical_flux: ``w -> F(w)``, or an ``AbstractConservativePDE``
            (its ``construct_F``, evaluated on the state alone; its
            ``normal_flux`` when it overrides it).
        model: Whatever the FV flux expects as ``model`` (its wave-speed
            callables receive it); the Euler solvers ignore it.
    """

    def __init__(self, fv_flux: Any, physical_flux: Any, model: Any = None):
        super().__init__()
        self.fv_flux = fv_flux
        self.model = model
        self.normal_flux = None
        if callable(physical_flux) and not hasattr(physical_flux, "construct_F"):
            self.physical_flux = physical_flux
        elif getattr(physical_flux, "has_fast_normal_flux", False):
            # The PDE gives F.n in closed form, used by the Riemann solvers; the
            # tensor stays available to custom FV fluxes (dropped when unused).
            self.physical_flux = _physical_flux_of_pde(physical_flux)
            self.normal_flux = physical_flux.normal_flux
        else:
            self.physical_flux = _physical_flux_of_pde(physical_flux)

    def _numerical_flux(self, uL, uR, n):  # noqa: N803
        from scimba_jax.linear_approximation.finite_volume.flux import FVFaceContext

        if self.normal_flux is not None:
            context = FVFaceContext(
                point=None,
                normal=n,
                center_left=None,
                distance_left=None,
                physical_flux_left=self.physical_flux(uL),
                physical_flux_right=self.physical_flux(uR),
                normal_flux_left=self.normal_flux(uL, n),
                normal_flux_right=self.normal_flux(uR, n),
            )
        else:
            context = FVFaceContext(
                point=None,
                normal=n,
                center_left=None,
                distance_left=None,
                physical_flux_left=self.physical_flux(uL),
                physical_flux_right=self.physical_flux(uR),
            )
        return self.fv_flux.first_order(self.model, uL, uR, context)

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """The FV Riemann flux on the two traces, weighted by the test traces."""
        uL, vL, _graduL, _gradvL, nL, _fieldsL = varL
        uR, vR, _graduR, _gradvR, _nR, _fieldsR = varR
        f_hat = self._numerical_flux(uL, uR, nL)
        return f_hat * vL, -f_hat * vR

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """The FV Riemann flux against the Dirichlet ghost state.

        Args:
            var_interior: Tuple (u, v, gradu, gradv, fields) from the interior cell.
            n_interior: Outward normal of the interior cell at the boundary face.
            dirichlet_val: Dirichlet boundary value g(x), the ghost state.

        Returns:
            The boundary flux contribution.
        """
        u, v, _gradu, _gradv, _fields = var_interior
        f_hat = self._numerical_flux(u, dirichlet_val, n_interior)
        return f_hat * v


def _physical_flux_of_pde(pde: Any) -> Callable:
    """``w -> F(w)`` from a conservative PDE's ``construct_F``."""
    from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
        ParamVecFunction,
    )

    dims = {"x": pde.dim, "mu": 0}
    origin = scimba.xp.zeros(pde.dim)

    def physical_flux(w):
        state = ParamVecFunction(w.shape[0], dims, lambda _s, _x: w, f_type="x")
        return pde.construct_F(state)(None, origin)

    return physical_flux


class SumFlux(AbstractFlux):
    """Sum of several fluxes on the same face.

    For instance ``SumFlux([SIPGFlux(sigma), UpwindFlux()])`` for
    advection-diffusion.

    Args:
        fluxes: The fluxes to add.
    """

    def __init__(self, fluxes: list[AbstractFlux]):
        super().__init__()
        self.fluxes = list(fluxes)

    @property
    def jacobian_symmetric(self):
        """``False`` when a part is declared non-symmetric, else ``None``."""
        if any(f.jacobian_symmetric is False for f in self.fluxes):
            return False
        return None

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Sum of the parts' interior contributions."""
        outs = [f(varL, varR) for f in self.fluxes]
        return (
            sum(o[0] for o in outs),
            sum(o[1] for o in outs),
        )

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Sum of the parts' boundary contributions.

        Args:
            var_interior: Interior-side variables.
            n_interior: Outward normal.
            dirichlet_val: Prescribed trace.

        Returns:
            The summed contribution.
        """
        return sum(
            f.boundary_call(var_interior, n_interior, dirichlet_val)
            for f in self.fluxes
        )


class PerSpaceFlux(AbstractFlux):
    """One flux per space: equation ``s`` is assembled with ``fluxes[s]``.

    For instance one penalty per degree. Each flux reads the whole state.

    Args:
        fluxes: One flux per space, in the scheme's space order.
    """

    def __init__(self, fluxes: list[AbstractFlux]):
        super().__init__()
        self.fluxes = list(fluxes)

    def for_space(self, space: int) -> AbstractFlux:
        """The flux of space ``space``.

        Args:
            space: The space of the equation being assembled.

        Returns:
            ``fluxes[space]``.
        """
        return self.fluxes[space]

    def __call__(self, varL: Any, varR: Any):  # noqa: N803
        """Not callable as such: a scheme asks :meth:`for_space` first."""
        raise TypeError("PerSpaceFlux is resolved per space: call for_space(s).")

    def boundary_call(self, var_interior: Any, n_interior: Any, dirichlet_val: Any):
        """Not callable as such: a scheme asks :meth:`for_space` first.

        Args:
            var_interior: Interior-side variables.
            n_interior: Outward normal.
            dirichlet_val: Prescribed trace.

        Raises:
            TypeError: Always.
        """
        raise TypeError("PerSpaceFlux is resolved per space: call for_space(s).")
