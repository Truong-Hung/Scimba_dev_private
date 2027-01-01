"""The (complex) Helmholtz weak form; ``kappa`` complex and heterogeneous if wanted.

With a :class:`PerfectlyMatchedLayer`, the same form in the complex-stretched
coordinates of a PML (Bérenger 1994): ``div(Λ ∇u) + (κ + i κ_im) J u = J f``.
"""

import math
from typing import Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import (
    AbstractWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

#: ``i (u_re + i u_im) = (-u_im, u_re)``: what multiplies a rolled vector.
#: Numbers, not an array: torch.compile cannot trace a ParamFunction times a
#: tensor (it takes the product for a tensor operation).
_I_TIMES = (-1.0, 1.0)


def _zero_complex_source(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    # Module-level (not a lambda): two forms built alike stay equal.
    return scimba.xp.zeros((2,))


def complex_product(
    u: ParamVecFunction,
    re: float | ParamScalarFunction,
    im: float | ParamScalarFunction,
) -> ParamVecFunction:
    """``(re + i im) u`` on a complex field written as ``u = (u_re, u_im)``.

    Computed as ``re u + im (u.roll(1) * (-1, 1))``.

    Args:
        u: The complex field, size 2.
        re: Real part of the coefficient, a float or a scalar ParamFunction.
        im: Imaginary part, likewise.

    Returns:
        The product, size 2.
    """
    out = u * re
    if isinstance(im, (int, float)) and im == 0.0:
        return out
    return out + (u.roll(1) * _I_TIMES) * im


class PerfectlyMatchedLayer(ScimbaPytree):
    """A PML around a rectangle: complex stretching of the coordinates outside it.

    ``s_j = 1 + i σ_j / k0``, ``σ_j(ξ) = σ_max (ξ / δ)^degree`` at depth ``ξ``,
    ``σ_max = -(degree + 1) ln(R0) / (2 δ)``; 2D only, ``k0`` is a leaf.

    Args:
        box: ``(x_min, x_max, y_min, y_max)``, the physical domain.
        thickness: ``δ``, the layer's thickness.
        k0: The reference wavenumber the damping is scaled by.
        reflection: ``R0``, the target reflection of the layer.
        degree: The profile's degree.
    """

    def __init__(
        self,
        box: tuple[float, float, float, float],
        thickness: float,
        k0: float,
        reflection: float = 1e-6,
        degree: int = 2,
    ):
        self.box = tuple(float(b) for b in box)
        self.thickness = float(thickness)
        self.k0 = scimba.xp.asarray(k0, dtype=float)
        self.reflection = float(reflection)
        self.degree = int(degree)
        self.sigma_max = -(degree + 1) * math.log(reflection) / (2.0 * thickness)

    def _damping(self, x: scimba.xp.ndarray) -> tuple:
        """``(a, b) = (σ_1 / k0, σ_2 / k0)`` at a point."""
        x_min, x_max, y_min, y_max = self.box
        depth_x = scimba.xp.maximum(scimba.xp.maximum(x_min - x[0], x[0] - x_max), 0.0)
        depth_y = scimba.xp.maximum(scimba.xp.maximum(y_min - x[1], x[1] - y_max), 0.0)
        scale = self.sigma_max / self.k0
        a = scale * (depth_x / self.thickness) ** self.degree
        b = scale * (depth_y / self.thickness) ** self.degree
        return a, b

    def diffusion(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Re Λ = diag((1 + ab) / (1 + a^2), (1 + ab) / (1 + b^2))``.

        Args:
            x: ``(2,)``.

        Returns:
            ``(2, 2)``.
        """
        a, b = self._damping(x)
        return scimba.xp.diag(
            scimba.xp.stack([(1 + a * b) / (1 + a * a), (1 + a * b) / (1 + b * b)])
        )

    def diffusion_im(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Im Λ = diag((b - a) / (1 + a^2), (a - b) / (1 + b^2))``.

        Args:
            x: ``(2,)``.

        Returns:
            ``(2, 2)``.
        """
        a, b = self._damping(x)
        return scimba.xp.diag(
            scimba.xp.stack([(b - a) / (1 + a * a), (a - b) / (1 + b * b)])
        )

    def jacobian(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``J = s_1 s_2 = (1 - ab) + i (a + b)``.

        Args:
            x: ``(2,)``.

        Returns:
            ``(Re J, Im J)``, shape ``(2,)``.
        """
        a, b = self._damping(x)
        return scimba.xp.stack([1 - a * b, a + b])


class _PMLField(ScimbaPytree):
    """One coefficient of a PML as a field ``x -> value`` (the flux reads it).

    Args:
        pml: The layer.
        part: ``"diffusion"``, ``"diffusion_im"`` or ``"jacobian"``.
    """

    def __init__(self, pml: PerfectlyMatchedLayer, part: str):
        self.pml = pml
        self.part = part

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The coefficient at ``x``."""
        return getattr(self.pml, self.part)(x)


class HelmholtzWeakForm(AbstractWeakForm):
    """Weak form for ``Δu + (κ + i κ_im) u = f``, ``u = (u_Re, u_Im)``.

    Volume form ``-∫ ∇u·∇v + ∫ (κ + i κ_im) u v = ∫ f v``. With ``pml``:
    ``div(Λ ∇u) + (κ + i κ_im) J u = J f``, ``Λ`` exposed as ``diffusion(_im)``.

    Args:
        dim: Spatial dimension.
        kappa: Wave number squared, ``κ = k^2``; a float or ``x -> float``.
        f: Complex source ``x -> [f_Re, f_Im]`` (module-level function or
            pytree: it is part of the compile key). Defaults to zero.
        kappa_im: Imaginary part of the coefficient; a float or ``x -> float``.
        pml: A :class:`PerfectlyMatchedLayer`, or None (no layer).

    Raises:
        ValueError: If ``pml`` is given in a dimension other than 2.
    """

    def __init__(
        self,
        dim: int,
        kappa: float | Callable,
        f: Callable | None = None,
        kappa_im: float | Callable = 0.0,
        pml: PerfectlyMatchedLayer | None = None,
    ):
        super().__init__(dim=dim)
        self.kappa = kappa if callable(kappa) else float(kappa)
        self.kappa_im = kappa_im if callable(kappa_im) else float(kappa_im)
        self.f = f if f is not None else _zero_complex_source
        self.pml = pml
        if pml is not None:
            if dim != 2:
                raise ValueError("PerfectlyMatchedLayer is written in 2D")
            # Fields, so that the DG flux reads the same tensor.
            self.diffusion = _PMLField(pml, "diffusion")
            self.diffusion_im = _PMLField(pml, "diffusion_im")
            self.pml_jacobian = _PMLField(pml, "jacobian")

    def _matrix(self, fn: Callable) -> ParamMatrixFunction:
        """A ``x -> (d, d)`` coefficient, TRANSPOSED, as a matrix ParamFunction."""
        return ParamMatrixFunction(
            {"x": self.dim, "mu": 0},
            lambda pytree, x, _fn=fn: _fn(x).T,
            f_type="x",
        )

    def _complex_jacobian(self) -> tuple:
        """``(Re J, Im J)`` of the layer, as scalar ParamFunctions."""
        jac = self.pml_jacobian
        dims = {"x": self.dim, "mu": 0}
        return (
            ParamScalarFunction(dims, lambda pytree, x: jac(x)[0], f_type="x"),
            ParamScalarFunction(dims, lambda pytree, x: jac(x)[1], f_type="x"),
        )

    def _coefficient(self, value: float | Callable) -> float | ParamScalarFunction:
        """A coefficient as the algebra wants it: a float, or a ParamScalarFunction."""
        if not callable(value):
            return value
        return ParamScalarFunction(
            {"x": self.dim, "mu": 0},
            lambda pytree, x, _fn=value: scimba.xp.reshape(_fn(x), ()),
            f_type="x",
        )

    def bilinear_form(
        self,
        u: ParamVecFunction,
        v: ParamVecFunction,
    ) -> ParamVecFunction:
        """``-∇u·∇v + (κ + i κ_im) u v``, the real and imaginary equations at once.

        Args:
            u: The trial field, components ``(u_Re, u_Im)``.
            v: The test field, components ``(v_Re, v_Im)``.

        Returns:
            The two equations, size 2.
        """
        ones = ParamVecFunction(
            self.dim,
            {"x": self.dim, "mu": 0},
            lambda pytree, x, _d=self.dim: scimba.xp.ones((_d,)),
            f_type="x",
        )
        reaction = complex_product(
            u, self._coefficient(self.kappa), self._coefficient(self.kappa_im)
        )
        if self.pml is None:
            # (J_u * J_v) @ 1 = [grad u_re . grad v_re, grad u_im . grad v_im]
            laplace = (u.jacobian("x") * v.jacobian("x")) @ ones
            return -laplace + reaction * v
        # Complex Λ grad u; i_jac_u = i J_u has the rows (-grad u_im, grad u_re).
        jac_u = u.jacobian("x")
        i_jac_u = jac_u.compose_post_processing_with(
            lambda m, *_: scimba.xp.stack([-m[1], m[0]])
        )
        flux = jac_u @ self._matrix(self.diffusion) + i_jac_u @ self._matrix(
            self.diffusion_im
        )
        laplace = (flux * v.jacobian("x")) @ ones
        reaction = complex_product(reaction, *self._complex_jacobian())
        return -laplace + reaction * v

    def linear_form(
        self,
        v: ParamVecFunction,
    ) -> ParamVecFunction:
        """``f v``, componentwise.

        Args:
            v: The test field, components ``(v_Re, v_Im)``.

        Returns:
            ``[f_Re v_Re, f_Im v_Im]``.
        """
        f = self.f
        source = ParamVecFunction(
            2, {"x": self.dim, "mu": 0}, lambda pytree, x: f(x), f_type="x"
        )
        if self.pml is not None:
            source = complex_product(source, *self._complex_jacobian())
        return source * v
