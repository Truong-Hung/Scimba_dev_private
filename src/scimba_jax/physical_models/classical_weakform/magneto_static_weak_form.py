"""Weak form for the 2D magnetostatic problem."""

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    zero_scalar,
    zero_vector,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)


class MagnetoStaticWeakForm(EllipticWeakForm):
    """Weak form for the 2D magnetostatic problem ``-div(nu ∇A) = -div(M)``.

    The diffusion coefficient (the field ``A`` of ``EllipticWeakForm``) is the
    reluctivity ``nu = 1/mu_r``: ``1/1.01`` in the magnet (``mu_r = 1.01``),
    1 outside. The magnetization ``M`` is a field read by
    ``MagnetoStaticSIPGFlux``: the source enters through that DG flux only,
    so a CG-FEM assembly of this form has a zero right-hand side.

    Args:
        magnet_domain: The rectangular magnet subdomain.
        Bc: Magnetization amplitude.
    """

    def __init__(self, magnet_domain: Square2D = None, Bc: float = 1.0):  # noqa: N803
        dim = 2
        self.magnet_domain = magnet_domain
        self.Bc = Bc

        is_inside = magnet_domain.is_inside

        super().__init__(
            dim=dim,
            A=lambda x: scimba.xp.eye(dim)
            * scimba.xp.where(is_inside(x[None])[0], 1.0 / 1.01, 1.0),
            b=zero_vector(dim),
            c=zero_scalar,
            f=zero_scalar,
        )

        self.M = lambda x: scimba.xp.where(
            is_inside(x[None])[0],
            Bc * scimba.xp.array([0.0, 1.0]),
            scimba.xp.zeros(2),
        )

    def bilinear_form(
        self,
        u: ParamScalarFunction,
        v: ParamScalarFunction,
    ) -> ParamScalarFunction:
        """Diffusion-only bilinear form ``a(u, v) = ∫ (nu ∇u).∇v``.

        Args:
            u: Trial function.
            v: Test function.

        Returns:
            The bilinear-form ParamScalarFunction.
        """
        fields = self.get_fields()
        return v.gradient("x").dot(fields["A"] @ u.gradient("x"))

    def linear_form(
        self,
        v: ParamScalarFunction,
    ) -> ParamScalarFunction:
        """Volume linear form ``l(v) = ∫ f v`` (``f = 0`` here).

        Args:
            v: Test function.

        Returns:
            The linear-form ParamScalarFunction.
        """
        return self.get_fields()["f"] * v

    def source_term(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Visualization helper: ``sigma_m = Bc * n_y`` on the magnet boundary.

        Args:
            x: Evaluation point, shape ``(2,)``.

        Returns:
            The scalar surface source at ``x``.
        """
        bounds = self.magnet_domain.bounds
        center = scimba.xp.mean(bounds, axis=1)
        half = (bounds[:, 1] - bounds[:, 0]) / 2
        d = x - center
        normalized = scimba.xp.abs(d) / half
        is_y_face = normalized[1] >= normalized[0]
        n_y = scimba.xp.where(is_y_face, scimba.xp.sign(d[1]), 0.0)
        mask = scimba.xp.where(self.magnet_domain.is_on_boundary(x[None])[0], 1.0, 0.0)
        return n_y * self.Bc * mask
