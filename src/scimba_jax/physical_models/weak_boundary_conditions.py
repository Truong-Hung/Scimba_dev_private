"""Boundary conditions for Galerkin (FEM/DG) schemes.

:class:`Dirichlet` prescribes the solution and each scheme enforces it its own
way; any other condition is an :class:`AbstractBoundaryWeakForm`. The key a
condition is registered under names its boundary: ``"boundary"`` or a side.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree, dynamic
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class AbstractBoundaryCondition(ScimbaPytree):
    """Prescribed data on (part of) the boundary.

    Args:
        g: The prescribed data, ``x -> (out_dim,)``.
    """

    def __init__(self, g: Callable[[NDARRAY_TYPE], NDARRAY_TYPE]):
        self.g = g

    def value(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Prescribed data at a boundary point.

        Args:
            x: Physical point on the boundary.

        Returns:
            The prescribed value, shape ``(out_dim,)``.
        """
        return self.g(x)


class Dirichlet(AbstractBoundaryCondition):
    """``u = g`` on the boundary.

    A constraint on the boundary DOFs in CG-FEM, a ghost state in the DG flux.
    """


class Wall(AbstractBoundaryCondition):
    """A reflecting wall: the exterior state is the interior one mirrored.

    The ghost state is ``AbstractConservativePDE.reflect(w, n)``; no data.
    """

    def __init__(self):
        super().__init__(g=None)


class Transmissive(KeyEquality, AbstractBoundaryCondition):
    """Zero-gradient (outflow) boundary: the exterior state is the interior trace.

    The numerical flux then sees no jump, so a wave leaves the domain with the
    reflection the Riemann solver makes of equal states (none). DG (ghost state
    of the face flux) and finite volumes; no data. Equal by value: every
    instance is the same condition.
    """

    def __init__(self):
        super().__init__(g=None)

    def ghost(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The exterior state at a boundary point.

        Args:
            u: The interior trace.

        Returns:
            ``u``.
        """
        return u

    def _eq_key(self) -> Any:
        return ()


def is_ghost_state_condition(condition: Any) -> bool:
    """Whether a DG/FV scheme imposes ``condition`` as a ghost state of its flux.

    Args:
        condition: A boundary condition.

    Returns:
        True for :class:`Dirichlet` and :class:`Transmissive`.
    """
    return isinstance(condition, (Dirichlet, Transmissive))


class AbstractBoundaryWeakForm(AbstractWeakForm):
    """A weak form integrated on a boundary, with the normal available.

    Contributes ``a(u, v) - l(v)``; a part left ``None`` contributes nothing.
    ``grad u . n`` is ``u.gradient("x").dot(self.normal(u))``.

    Args:
        dim: Physical dimension, optional.
    """

    def __init__(self, dim: int | None = None):
        super().__init__(dim=dim)

    @staticmethod
    def normal(u: PARAM_FUNC_TYPE) -> ParamFieldFunction:
        """The outward unit normal, as a field matching ``u``'s signature.

        Args:
            u: Any function already carrying normals (``f_type`` containing
                ``n``), typically the trial or test function handed in.

        Returns:
            The normal as a ``ParamFieldFunction``, ready to compose.
        """
        return ParamFieldFunction(u.dims, lambda *args: args[u.argnums["n"]], u.f_type)

    @staticmethod
    def local_size(u: PARAM_FUNC_TYPE) -> ParamScalarFunction:
        """The local mesh size ``h``, as a scalar matching ``u``'s signature.

        Supplied by the assembly, ``stop_gradient``-ed.

        Args:
            u: Any function already carrying the size (``f_type`` containing
                ``h``), typically the trial or test function handed in.

        Returns:
            ``h`` as a ``ParamScalarFunction``, ready to compose.
        """
        return ParamScalarFunction(
            u.dims, lambda *args: args[u.argnums["h"]], f_type=u.f_type
        )

    def bilinear_form(
        self, u: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE
    ) -> PARAM_FUNC_TYPE | None:
        """Part of the boundary term involving the solution.

        Args:
            u: The trial function.
            v: The test function.

        Returns:
            The bilinear part of the boundary term, or ``None`` if absent.
        """
        return None

    def linear_form(self, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE | None:
        """Part of the boundary term not involving the solution.

        Args:
            v: The test function.

        Returns:
            The linear part of the boundary term, or ``None`` if absent.
        """
        return None


class Neumann(AbstractBoundaryWeakForm):
    """``A grad u . n = g`` on the boundary: the linear term ``g v`` only.

    Args:
        g: The prescribed flux, ``x -> (out_dim,)``.
        dim: Physical dimension, optional.
    """

    def __init__(
        self,
        g: Callable[[NDARRAY_TYPE], NDARRAY_TYPE],
        dim: int | None = None,
    ):
        super().__init__(dim=dim)
        self.g = g

    def value(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The prescribed data at a boundary point.

        Args:
            x: Physical point on the boundary.

        Returns:
            The prescribed value, shape ``(out_dim,)``.
        """
        return self.g(x)

    def linear_form(self, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``g v``.

        Args:
            v: The test function.

        Returns:
            The linear form ``g v``.
        """
        return self.get_fields()["g"] * v


class Robin(AbstractBoundaryWeakForm):
    """``alpha A grad u . n + beta u = g`` on the boundary.

    The same names as ``RobinResidual`` (PINN): ``alpha`` multiplies the flux,
    ``beta`` the value. Natural condition of ``-div(A grad u)``: contributes
    ``(beta / alpha) u v`` and ``(g / alpha) v``. ``alpha = 0`` (a Dirichlet
    condition) is refused: impose it with ``Dirichlet`` or ``Nitsche``.

    Args:
        beta: Coefficient of ``u``, a constant or ``x -> value`` (first, so
            that ``Robin(beta, g)`` is ``A grad u . n + beta u = g``, the
            condition this class wrote as ``Robin(alpha, g)`` before
            2026-10-31).
        g: Right-hand side, ``x -> (out_dim,)``.
        alpha: Coefficient of the flux ``A grad u . n``, a nonzero constant or
            ``x -> value``; ``1`` by default.
        dim: Physical dimension, optional.

    Raises:
        ValueError: If ``alpha`` is the constant 0.
    """

    def __init__(
        self,
        beta: float | Callable[[NDARRAY_TYPE], NDARRAY_TYPE],
        g: Callable[[NDARRAY_TYPE], NDARRAY_TYPE],
        alpha: float | Callable[[NDARRAY_TYPE], NDARRAY_TYPE] = 1.0,
        dim: int | None = None,
    ):
        super().__init__(dim=dim)
        if not callable(alpha) and float(alpha) == 0.0:
            raise ValueError(
                "Robin with alpha = 0 is the Dirichlet condition beta u = g, "
                "which a weak form cannot impose naturally: use Dirichlet "
                "(strong) or Nitsche (weak)."
            )
        self.alpha = alpha
        self.beta = beta
        self.g = g

    def value(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The prescribed data at a boundary point.

        Args:
            x: Physical point on the boundary.

        Returns:
            The prescribed value, shape ``(out_dim,)``.
        """
        return self.g(x)

    def _coefficient(self, name: str) -> Any:
        fields = self.get_fields()
        return fields[name] if name in fields else getattr(self, name)

    def bilinear_form(self, u: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``(beta / alpha) u v``.

        Args:
            u: The trial function.
            v: The test function.

        Returns:
            The bilinear form ``(beta / alpha) u v``.
        """
        alpha, beta = self._coefficient("alpha"), self._coefficient("beta")
        if isinstance(alpha, (int, float)) and float(alpha) == 1.0:
            return beta * u * v
        return (beta / alpha) * u * v

    def linear_form(self, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``(g / alpha) v``.

        Args:
            v: The test function.

        Returns:
            The linear form ``(g / alpha) v``.
        """
        alpha = self._coefficient("alpha")
        g = self.get_fields()["g"]
        if isinstance(alpha, (int, float)) and float(alpha) == 1.0:
            return g * v
        return (g / alpha) * v


def _zero_complex_data(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
    # Module-level so that two identical conditions compare equal.
    return scimba.xp.zeros((2,))


class ComplexRobin(AbstractBoundaryWeakForm):
    """``d_n u + (β_re + i β_im) u = g`` on a complex field ``u = (u_Re, u_Im)``.

    Sign convention of ``HelmholtzWeakForm`` (``-∇u·∇v + κ u v = f v``):
    contributes ``-β u v`` and ``-g v``.

    Args:
        beta_re: Real part of ``β``.
        beta_im: Imaginary part of ``β``.
        g: Right-hand side, ``x -> (2,)``; zero by default.
        dim: Physical dimension, optional.
    """

    def __init__(
        self,
        beta_re: float,
        beta_im: float,
        g: Callable[[NDARRAY_TYPE], NDARRAY_TYPE] | None = None,
        dim: int | None = None,
    ):
        super().__init__(dim=dim)
        self.beta_re = float(beta_re)
        self.beta_im = float(beta_im)
        self.g = g if g is not None else _zero_complex_data

    def value(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The prescribed data at a boundary point.

        Args:
            x: Physical point on the boundary.

        Returns:
            ``(2,)``.
        """
        return self.g(x)

    def bilinear_form(self, u: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``-(β_re + i β_im) u v``, both real equations at once.

        Args:
            u: The trial field, size 2.
            v: The test field, size 2.

        Returns:
            The bilinear form, size 2.
        """
        from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
            complex_product,
        )

        return -complex_product(u, self.beta_re, self.beta_im) * v

    def linear_form(self, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``-g v``, componentwise.

        Args:
            v: The test field, size 2.

        Returns:
            The linear form, size 2.
        """
        g = self.g
        data = ParamVecFunction(
            2, {"x": self.dim, "mu": 0}, lambda pytree, x: -g(x), f_type="x"
        )
        return data * v


class Sommerfeld(ComplexRobin):
    """The absorbing condition ``d_n u - i k u = 0``: ``ComplexRobin(0, -k)``.

    Args:
        k: The wave number on the boundary.
        dim: Physical dimension, optional.
    """

    def __init__(self, k: float, dim: int | None = None):
        super().__init__(0.0, -float(k), dim=dim)


class NonlocalBoundaryWeakForm(AbstractBoundaryWeakForm):
    """A boundary term that couples every point of its boundary to every other.

    ``a(u, v) = a_loc(u, v) + 1/2 int_G int_G (u(x) - u(y)) k(x, y) (v(x) - v(y))``.
    Subclasses define :meth:`kernel`, and :meth:`kernel_diagonal` when known.

    Args:
        dim: Physical dimension, optional (filled in by the model).
    """

    def kernel(self, x: NDARRAY_TYPE, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The kernel ``k(x, y)`` at two distinct boundary points.

        The scheme symmetrises it: ``(k(x, y) + k(y, x)) / 2``.

        Args:
            x: A boundary point, ``(dim,)``.
            y: Another boundary point, ``(dim,)``.

        Returns:
            The kernel, a scalar.

        Raises:
            NotImplementedError: Always; subclasses define the kernel.
        """
        raise NotImplementedError(f"{type(self).__name__} defines no kernel")

    def kernel_diagonal(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``c(x) = lim_{y -> x} |x - y|^2 k(x, y)``, the diagonal's weight (2D).

        Not overriding it drops the diagonal (first-order accurate).

        Args:
            x: A boundary point.

        Returns:
            ``c(x)``, a scalar.

        Raises:
            NotImplementedError: When the limit is not provided.
        """
        raise NotImplementedError(
            f"{type(self).__name__} gives no diagonal limit of its kernel"
        )


class LaplaceCircleFarField(NonlocalBoundaryWeakForm):
    """Exact far field of ``-div(c grad u) = f`` outside a circle, in 2D.

    Kernel ``c / (pi |x - y|^2)``. Requires a zero net source; it leaves ``u``
    defined up to a constant.

    Args:
        coefficient: ``c``, the diffusion coefficient just inside the circle.
        dim: Physical dimension, optional (must be 2).
    """

    def __init__(self, coefficient: float = 1.0, dim: int | None = None):
        super().__init__(dim=dim)
        self.coefficient = coefficient

    def kernel(self, x: NDARRAY_TYPE, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``c / (pi |x - y|^2)``.

        Args:
            x: A boundary point.
            y: Another boundary point.

        Returns:
            The kernel.
        """
        d = x - y
        return self.coefficient / (scimba.xp.pi * scimba.xp.dot(d, d))

    def kernel_diagonal(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``c / pi``, the kernel times ``|x - y|^2``.

        Args:
            x: A boundary point.

        Returns:
            ``c / pi``.
        """
        return scimba.xp.asarray(self.coefficient / scimba.xp.pi)


def split_space_key(name: str) -> tuple[str | None, str]:
    """Split a boundary key (``"1/west"``, ``"west"``) into space, side.

    The space part is the INDEX of the space in the scheme (``"0/west"``,
    ``"1/west"``): spaces carry no name, so a name such as ``"u/west"`` splits
    here but is refused by the schemes' ``_resolve_key`` with a ``KeyError``.

    Args:
        name: A boundary key, with or without a space part.

    Returns:
        ``(space, side)``; ``space`` is ``None`` when the key names no space.
    """
    if "/" not in name:
        return None, name
    space, side = name.split("/", 1)
    return space.strip(), side.strip()


def boundary_faces(mesh: Any, name: str) -> NDARRAY_TYPE:
    """Face indices of a named boundary.

    Args:
        mesh: The mesh, whose ``boundary_groups`` names the sides.
        name: ``"boundary"`` for the whole boundary, or a side name; the PINN
            spelling ``"boundary west"`` is accepted too.

    Returns:
        The indices of that boundary's faces.

    Raises:
        KeyError: If the name matches no known side.
    """
    _, side = split_space_key(name)
    if side in ("boundary", "all"):
        return mesh.external_faces_idx
    side = side.removeprefix("boundary ").strip()
    if side not in mesh.boundary_groups:
        raise KeyError(
            f"unknown boundary {name!r}; this mesh has "
            f"{sorted(mesh.boundary_groups)} (or 'boundary' for all of it)"
        )
    return mesh.boundary_groups[side]


class BoundaryScale(ScimbaPytree):
    """Per-boundary-condition weight, looked up by name, packed as one leaf.

    Args:
        names: Boundary names, in the order ``values`` is packed.
        values: One weight per name, shape ``(len(names),)``.
    """

    def __init__(self, names: Sequence[str], values: scimba.xp.ndarray):
        self.names = tuple(names)
        self.values = values

    def __getitem__(self, name: str) -> scimba.xp.ndarray:
        """The weight registered for ``name``."""
        return self.values[self.names.index(name)]


def make_boundary_scale(boundary_scale: Any, boundary_conditions: Any) -> BoundaryScale:
    """Build a :class:`BoundaryScale` for a scheme's ``boundary_scale`` argument.

    Args:
        boundary_scale: ``None`` (all ones), one value per condition in
            insertion order, or a :class:`BoundaryScale` (returned as is).
        boundary_conditions: The model's boundary conditions, read for their names.

    Returns:
        A :class:`BoundaryScale` with one packed leaf.

    Raises:
        ValueError: If ``boundary_scale`` is a list/tuple without exactly one
            entry per boundary condition.
    """
    if isinstance(boundary_scale, BoundaryScale):
        return boundary_scale
    names = tuple(boundary_conditions)
    if boundary_scale is None:
        return BoundaryScale(names, scimba.xp.ones(len(names)))
    if len(boundary_scale) != len(names):
        raise ValueError(
            "boundary_scale must have one entry per boundary condition, got "
            f"{len(boundary_scale)} for {len(names)} conditions"
        )
    return BoundaryScale(names, scimba.xp.asarray(boundary_scale, dtype=float))


class Nitsche(AbstractBoundaryWeakForm):
    """``u = g`` imposed weakly, by Nitsche's method, for ``-div(A grad u)``.

    With the conormal derivative ``dn_A w = (A grad w) . n``:
    ``a_N(u,v) = -int (dn_A u) v - int u (dn_A v) + (sigma |A| / h) int u v``
    and ``l_N(v) = -int g (dn_A v) + (sigma |A| / h) int g v``; ``h`` comes
    from the assembly, ``|A|`` is the Frobenius norm of ``A`` at the point
    (``>= `` its largest eigenvalue, so ``sigma`` keeps its ``A = I`` meaning).

    Args:
        g: The prescribed value, ``x -> (out_dim,)``.
        sigma: Penalty coefficient, above a constant of order ``p^2``.
        A: The diffusion tensor of the interior form: a scalar (isotropic), a
            ``(dim, dim)`` array or ``x -> (dim, dim)``. ``1.0`` (the
            Laplacian) by default; with another ``A`` in the interior form,
            pass the same one here, or the terms are not consistent.
        dim: Spatial dimension, filled in by the model.
    """

    def __init__(
        self,
        g: Callable[[NDARRAY_TYPE], NDARRAY_TYPE],
        sigma: float = 10.0,
        A: float | NDARRAY_TYPE | Callable = 1.0,  # noqa: N803
        dim: int | None = None,
    ):
        super().__init__(dim=dim)
        self.g = g
        self.sigma = sigma
        # Kept out of the fields (not wrapped by get_fields): read through
        # `_conormal`, which builds the ParamFunctions it needs.
        self._diffusion = A

    def _conormal(self, u: PARAM_FUNC_TYPE) -> tuple:
        """``(A^T n, |A|)`` as ParamFunctions matching ``u``'s signature.

        ``(A grad w) . n = grad w . (A^T n)``, so one field serves the trial
        and the test function.

        Args:
            u: Any function carrying the normal (the trial or test function).

        Returns:
            The conormal field and the norm of ``A`` (a float for a constant).
        """
        diffusion = self._diffusion
        x_slot, n_slot = u.argnums["x"], u.argnums["n"]
        if callable(diffusion):

            def matrix(x):
                return scimba.xp.asarray(diffusion(x))

        else:
            constant = np.asarray(diffusion, dtype=float)
            if constant.ndim == 0:
                scale = float(constant)
                conormal = ParamFieldFunction(
                    u.dims, lambda *args: scale * args[n_slot], u.f_type
                )
                return conormal, abs(scale)
            values = constant.tolist()  # Python floats: no array in a closure

            def matrix(x):
                return scimba.xp.asarray(values, dtype=x.dtype)

        conormal = ParamFieldFunction(
            u.dims,
            lambda *args: matrix(args[x_slot]).T @ args[n_slot],
            u.f_type,
        )
        norm = ParamScalarFunction(
            u.dims,
            lambda *args: scimba.xp.sqrt(scimba.xp.sum(matrix(args[x_slot]) ** 2)),
            f_type=u.f_type,
        )
        return conormal, norm

    def value(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The prescribed data at a boundary point.

        Args:
            x: Physical point on the boundary.

        Returns:
            The prescribed value, shape ``(out_dim,)``.
        """
        return self.g(x)

    def bilinear_form(self, u: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``-(dn_A u) v - u (dn_A v) + (sigma |A| / h) u v``.

        Args:
            u: The trial function.
            v: The test function.

        Returns:
            The Nitsche bilinear form.
        """
        conormal, norm = self._conormal(u)
        h = self.local_size(u)
        dn_u = u.gradient("x").dot(conormal)
        dn_v = v.gradient("x").dot(conormal)
        return -dn_u * v - u * dn_v + norm * (self.sigma / h) * u * v

    def linear_form(self, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``-g (dn_A v) + (sigma |A| / h) g v``.

        Args:
            v: The test function.

        Returns:
            The Nitsche linear form.
        """
        g = self.get_fields()["g"]
        conormal, norm = self._conormal(v)
        h = self.local_size(v)
        return -g * v.gradient("x").dot(conormal) + norm * (self.sigma / h) * g * v


class TangentialNitsche(Nitsche):
    """``u_t = g_t`` imposed weakly for ``nu (grad u, grad v)``, the normal trace held.

    The boundary half of :class:`~...galerkin.dg.flux.TangentialSIPGFlux`: on a
    divergence-conforming velocity the normal trace is essential (a
    :class:`Dirichlet` on the same side), the tangential one is Nitsche's,
    ``nu (-(grad u n).v_t - (grad v n).(u - g)_t + sigma/h (u - g)_t.v_t)``
    with ``w_t = w - (w.n) n``. Register it under a key of its own on the same
    side (``"0/boundary west"`` next to the ``Dirichlet`` of ``"0/west"``).

    Args:
        g: The prescribed velocity, ``x -> (dim,)``; its tangential part is read.
        sigma: Penalty coefficient (that of the interface flux).
        viscosity: ``nu`` (a batch may vary it).
        dim: Spatial dimension, filled in by the model.
    """

    #: A leaf: two problems of one batch may differ by their viscosity.
    viscosity = dynamic()

    def __init__(
        self,
        g: Callable[[NDARRAY_TYPE], NDARRAY_TYPE],
        sigma: float = 10.0,
        viscosity: float = 1.0,
        dim: int | None = None,
    ):
        super().__init__(g, sigma, dim=dim)
        self.viscosity = viscosity

    def _terms(self, w: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE, with_w: bool) -> Any:
        """The Nitsche terms of a trial ``w`` (or of the datum) against ``v``."""
        n, h = self.normal(v), self.local_size(v)

        def tangential(f):
            return f - f.dot(n) * n

        v_t, dn_v = tangential(v), v.jacobian("x") @ n
        out = -1.0 * dn_v.dot(tangential(w)) + (self.sigma / h) * tangential(w).dot(v_t)
        if with_w:
            out = out - (w.jacobian("x") @ n).dot(v_t)
        return self.viscosity * out

    def bilinear_form(self, u: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """The three Nitsche terms of ``u``.

        Args:
            u: The trial field.
            v: The test field.

        Returns:
            The tangential Nitsche bilinear form.
        """
        return self._terms(u, v, True)

    def linear_form(self, v: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """The datum's two terms.

        Args:
            v: The test field.

        Returns:
            The tangential Nitsche linear form.
        """
        return self._terms(self.get_fields()["g"], v, False)
