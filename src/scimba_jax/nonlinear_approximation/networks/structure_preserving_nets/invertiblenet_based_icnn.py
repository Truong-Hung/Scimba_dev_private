"""Invertible map T = ∇u of an ICNN ``u``, inverted by Newton from a warm start."""

from __future__ import annotations

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa E501
    InvertibleNet,
)
from scimba_jax.physical_models.elliptic_pde.monge_ampere import (
    boundary_post_processing,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class InvertibleNetBasedICNN(InvertibleNet):
    """Invertible map ``T = ∇u``, inverse by a fixed number of Newton steps.

    Args:
        u: Strictly convex ICNN ``u(x) → (1,)``.
        size: Spatial dimension d.
        v: Optional MLP ``v(y) ≈ (∇u)⁻¹(y)``, the Newton warm start (``y`` if None).
        n_newton: Fixed Newton iterations (default 4).
        conditional_size: Conditional dimension (default 0).
        level_sets: ``x → φ(x)``, positive inside and zero on ∂Ω; when given,
            ``boundary_post_processing`` is applied after ∇u.
        eps_post: Sharpness of the boundary correction layer.
    """

    def __init__(
        self,
        u: ScimbaPytree,
        size: int,
        v: ScimbaPytree | None = None,
        n_newton: int = 4,
        conditional_size: int = 0,
        level_sets: bool = None,
        eps_post: float = 0.02,
    ):
        super().__init__(
            size=size,
            conditional_size=conditional_size,
            layers_list=[],
        )
        self.u = u
        self.v = v
        self.n_newton = n_newton
        self.level_sets = level_sets
        self.eps_post = eps_post

    def _raw_forward(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.grad(lambda xx: self.u(xx)[0])(x)

    def __call__(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Forward pass T_post(x) = post_processing(∇u(x), x)."""
        x = inputs[: self.size]
        T_x = self._raw_forward(x)
        if self.level_sets is not None:
            T_x = boundary_post_processing(T_x, x, self.level_sets, self.eps_post)
        return T_x

    def backward(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Inverse ``T_post⁻¹(y)`` at a single point: Newton from ``v(y)``.

        Args:
            inputs: ``(size + conditional_size,)``, y concatenated with mu.

        Returns:
            ``(size,)``, x such that T_post(x) ≈ y.
        """
        y = inputs[: self.size]
        x0 = self.v(y) if self.v is not None else y

        def _T_post(xx):  # noqa N802
            T_x = self._raw_forward(xx)
            if self.level_sets is not None:
                T_x = boundary_post_processing(T_x, xx, self.level_sets, self.eps_post)
            return T_x

        _jac_T = scimba.jacobian(_T_post)

        def step(x, _):
            g = _T_post(x) - y
            J = _jac_T(x)
            return x - scimba.xp.linalg.solve(J, g), None

        x_opt, _ = scimba.lax.scan(step, x0, None, length=self.n_newton)
        return x_opt

    def log_abs_det_jacobian(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Log |det J_{T_post}(x)| at a single point.

        Args:
            inputs: ``(size + conditional_size,)``.

        Returns:
            Scalar  log |det J_{T_post}(x)|.
        """
        x = inputs[: self.size]

        def _T_post(xx):  # noqa N802
            T_x = self._raw_forward(xx)
            if self.level_sets is not None:
                T_x = boundary_post_processing(T_x, xx, self.level_sets, self.eps_post)
            return T_x

        J = scimba.jacobian(_T_post)(x)
        sign, logdet = scimba.xp.linalg.slogdet(J)
        return logdet

    def abs_det_jacobian(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """|det J_{T_post}(x)| at a single point, ``exp`` of the log one.

        Overrides ``InvertibleNet.abs_det_jacobian``, a product over the layer
        list, which is empty here (it returned 1).

        Args:
            inputs: ``(size + conditional_size,)``.

        Returns:
            Scalar |det J_{T_post}(x)|.
        """
        return scimba.xp.exp(self.log_abs_det_jacobian(inputs))
