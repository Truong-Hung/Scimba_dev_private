"""The 1D anti-derivative ODE model u' = f, and a Gaussian random field generator."""

from typing import Callable

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    F_RHS_TYPE,
    NDARRAY_TYPE,
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    DataResidual,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.utils.functional_fields import (
    AbstractFunctionalField,
)

F_TYPE = NDARRAYS_FUNC_TYPE | AbstractFunctionalField | None
KEY_TYPE = scimba.xp.ndarray


class AntiDerivative1DResidual(InteriorResidual):
    """Residual u'=f with f given as callable.

    Args:
        domain: the geometric domain, e.g. a Segment1D.
        f_rhs: the righthand side of the equation.
        model_type: Accepted for a uniform signature; the residual is always
            written in ``"x"``.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        f_rhs: F_TYPE = None,
        model_type: str = "x",
    ):
        super().__init__(domain=domain, size=1, model_type="x", f_rhs=f_rhs)

    def construct_residual(
        self, *rho: PARAM_FUNC_TYPE, precomputed: dict | None = None
    ) -> PARAM_FUNC_TYPE:
        """Construct the residual evaluation function from variables.

        Args:
            *rho: Variables of the approximations space.
            precomputed: a dictionary of precomputed values, defaults to None.

        Returns:
            The residual evaluation function.
        """
        rho_ = rho[0]
        assert isinstance(rho_, ParamScalarFunction)
        d_x = rho_.gradient("x")
        return ParamScalarFunction(
            d_x.dims, lambda model, *args: d_x(model, *args), f_type=d_x.f_type
        )


class AntiDerivative1D(AbstractPhysicalModel):
    """The physical model ``u' = f`` with ``u = g`` on the boundary.

    A Dirichlet residual is put on EVERY boundary label of the domain (both
    ends of a segment), so ``f_bc_rhs`` must give ``g`` at both ends,
    consistent with ``f`` (``g(b) - g(a) = int_a^b f``).

    Args:
        main_domain: the geometric domain, e.g. a Segment1D.
        f_rhs: the righthand side of the equation.
        f_bc_rhs: the righthand side of the boundary condition.
        data: a tuple of batched arrays (x, F(x)). Defaults to None.
        batchable_args: Whether the args (x) in data vary across a batch.
        model_type: The symbols (t, x, n, v, mu) involved, ``"x"`` by default.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: F_RHS_TYPE = None,
        f_bc_rhs: F_RHS_TYPE = None,
        data: tuple[NDARRAY_TYPE, ...] | None = None,
        batchable_args: bool = False,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        assert isinstance(self.main_domain, VolumetricDomain)

        label = self.main_domain.get_label()
        self.physical_residuals[label] = AntiDerivative1DResidual(
            domain=main_domain, f_rhs=f_rhs, model_type=model_type
        )
        self.add_on_every_boundary(
            DirichletResidual,
            model_type=model_type,
            f_rhs=f_bc_rhs,
        )

        if data:
            self.data_residuals["data"] = CollocDataResidual(
                size=1, model_type=model_type, data=data, batchable_args=batchable_args
            )


class AntiDerivative1DResidualWithData(DataResidual):
    """Residual u'=f with f given by a pair (x, f(x)).

    Args:
        data: the pair (x, f(x)).
        batchable_args: Whether the args (x) in data vary across a batch.
        model_type: Accepted for a uniform signature; the residual is always
            written in ``"x"``.
    """

    def __init__(
        self,
        data: tuple[NDARRAY_TYPE, ...],
        batchable_args: bool = False,
        model_type: str = "x",
    ):
        super().__init__(
            size=1, model_type="x", data=data, batchable_args=batchable_args
        )

    def construct_residual(
        self, *rho: PARAM_FUNC_TYPE, precomputed: dict | None = None
    ) -> PARAM_FUNC_TYPE:
        """Construct the residual evaluation function from variables.

        Args:
            *rho: Variables of the approximations space.
            precomputed: a dictionary of precomputed values, defaults to None.

        Returns:
            The residual evaluation function.
        """
        rho_ = rho[0]
        assert isinstance(rho_, ParamScalarFunction)
        d_x = rho_.gradient("x")
        return ParamScalarFunction(
            d_x.dims, lambda model, *args: d_x(model, *args), f_type=d_x.f_type
        )


class AntiDerivative1DWithData(AbstractPhysicalModel):
    """The physical model ``u' = f``, ``u = g`` on the boundary, f given as (x, f(x)).

    As :class:`AntiDerivative1D`: a Dirichlet residual on every boundary
    label of the domain.

    Args:
        main_domain: the geometric domain, e.g. a Segment1D.
        data_interior: the pair (x, f(x)),
        batchable_args_interior: Whether the args (x) in data_interior vary
            across a batch.
        f_bc_rhs: the righthand side of the boundary condition.
        data: a tuple of batched arrays (x, F(x)). Defaults to None.
        batchable_args: Whether the args (x) in data vary across a batch.
        model_type: The symbols (t, x, n, v, mu) involved, ``"x"`` by default.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        data_interior: tuple[NDARRAY_TYPE, ...],
        batchable_args_interior: bool = False,
        f_bc_rhs: F_RHS_TYPE = None,
        data: tuple[NDARRAY_TYPE, ...] | None = None,
        batchable_args: bool = False,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        assert isinstance(self.main_domain, VolumetricDomain)

        self.add_on_every_boundary(
            DirichletResidual,
            model_type=model_type,
            f_rhs=f_bc_rhs,
        )

        self.data_residuals["interior"] = AntiDerivative1DResidualWithData(
            data=data_interior,
            batchable_args=batchable_args_interior,
            model_type=model_type,
        )

        if data:
            self.data_residuals["data"] = CollocDataResidual(
                size=1, model_type=model_type, data=data, batchable_args=batchable_args
            )


def grf_coefficients(
    key: scimba.Array,
    ell: float = 0.2,
    sigma2: float = 1.0,
    M: int = 50,  # noqa: N803
    L: float = 1.0,  # noqa: N803
) -> scimba.Array:
    """The Karhunen-Loeve coefficients of one random field (see :func:`grf_field`).

    Args:
        key: Random seed that determines the concrete realisation.
        ell: Correlation length of the exponential kernel.
        sigma2: Variance of the GRF.
        M: Number of KL eigen-functions to retain (about 50 in the paper).
        L: Length of the domain (the field is defined on [0, L]).

    Returns:
        The ``(M,)`` coefficients.
    """
    key, subkey = scimba.random.split(key)
    xi = scimba.random.normal(subkey, shape=(M,))
    n = scimba.xp.arange(M)
    # Eigenvalues of the exponential kernel
    lam = 2.0 * sigma2 * ell / (1.0 + (2.0 * scimba.xp.pi * n * ell / L) ** 2)
    return scimba.xp.sqrt(lam) * xi


def grf_field(coeff: scimba.Array, x: scimba.Array, L: float = 1.0) -> scimba.Array:  # noqa: N803
    """``f(x) = sum_n coeff_n phi_n(x)``, the random field of these coefficients.

    One function for the whole family, the coefficients as data: what a
    batch of PDEs takes as ``ParametricField(grf_field, coeff)``. For another
    ``L``, share ONE ``functools.partial(grf_field, L=L)`` across the family.

    Args:
        coeff: The coefficients (:func:`grf_coefficients`).
        x: A scalar or 1-D array of points in [0, L].
        L: Length of the domain.

    Returns:
        ``f(x)``, shaped as ``x``.
    """
    x_arr = scimba.xp.asarray(x)
    x_flat = x_arr.ravel()
    n = scimba.xp.arange(coeff.shape[0])
    # phi_n(x) on [0, L]
    arg = 2.0 * scimba.xp.pi * n[:, None] * x_flat[None, :] / L
    phi = scimba.xp.sqrt(2.0) * scimba.xp.cos(arg)  # (M, N)
    phi = scimba.at(phi)[0].set(1.0)  # phi_0 = 1
    vals = scimba.xp.dot(coeff, phi)  # (N,)
    return vals.reshape(x_arr.shape)


def grf_antiderivative(
    coeff: scimba.Array,
    x: scimba.Array,
    L: float = 1.0,  # noqa: N803
) -> scimba.Array:
    """``F(x) = int_0^x f(s) ds``, ``F(0) = 0``, for the field of :func:`grf_field`.

    Args:
        coeff: The coefficients (:func:`grf_coefficients`).
        x: A scalar or 1-D array of points in [0, L].
        L: Length of the domain.

    Returns:
        ``F(x)``, shaped as ``x``.
    """
    x_arr = scimba.xp.asarray(x)
    x_flat = x_arr.ravel()
    # n = 0: linear term c_0 * x
    term0 = coeff[0] * x_flat
    # n >= 1
    n_pos = scimba.xp.arange(1, coeff.shape[0])
    coeff_pos = coeff[1:]
    arg = 2.0 * scimba.xp.pi * n_pos[:, None] * x_flat[None, :] / L
    sin_term = scimba.xp.sin(arg)
    # Factor L / (2 pi n) from integrating cos(2 pi n x / L)
    scale = (L * scimba.xp.sqrt(2.0) * coeff_pos[:, None]) / (
        2.0 * scimba.xp.pi * n_pos[:, None]
    )
    term_pos = scimba.xp.sum(scale * sin_term, axis=0)
    return (term0 + term_pos).reshape(x_arr.shape)


def make_grf_and_antiderivative(
    key: scimba.Array,
    ell: float = 0.2,
    sigma2: float = 1.0,
    M: int = 50,  # noqa: N803
    L: float = 1.0,  # noqa: N803
) -> tuple[
    Callable[[scimba.Array], scimba.Array], Callable[[scimba.Array], scimba.Array]
]:
    """Build a random field and its antiderivative as two closed-over functions.

        f(x) = GRF(x)                      (zero-mean, exponential covariance)
        F(x) = int_0^x f(s) ds,   F(0)=0

    The same field as :func:`grf_coefficients` + :func:`grf_field`: to batch a
    family of fields, the parametric pair is the cheaper one.

    Args:
        key: Random seed that determines the concrete realisation.
        ell: Correlation length of the exponential kernel.
        sigma2: Variance of the GRF.
        M: Number of KL eigen-functions to retain (about 50 in the paper).
        L: Length of the domain (the field is defined on [0, L]).

    Returns:
        ``(f, F)``, each mapping a scalar or 1-D array to the same shape.
    """
    coeff = grf_coefficients(key, ell, sigma2, M, L)

    def f(x):
        return grf_field(coeff, x, L)

    def antiderivative(x):
        return grf_antiderivative(coeff, x, L)

    return f, antiderivative


def _analyse(n: int):
    import matplotlib.pyplot as plt

    # Plot 5 GRFs and their antiderivatives
    key = scimba.random.key(42)
    keys = scimba.random.split(key, n)

    plt.figure(figsize=(12, 8))
    for i, k in enumerate(keys):
        f, F = make_grf_and_antiderivative(k, sigma2=1.0, ell=0.2)
        x = scimba.xp.linspace(0, 1, 1000)
        plt.subplot(2, 5, i + 1)
        plt.plot(x, f(x))
        plt.title(f"GRF {i + 1}")
        plt.subplot(2, 5, i + 6)
        plt.plot(x, F(x))
        plt.title(f"Antiderivative {i + 1}")
    plt.tight_layout()
    plt.show()

    # Statistics over 100 GRFs
    keys = scimba.random.split(key, 100)
    f_amplitudes = []
    F_amplitudes = []
    for k in keys:
        f, F = make_grf_and_antiderivative(k, sigma2=1.0, ell=0.2)
        x = scimba.xp.linspace(0, 1, 1000)
        f_vals = f(x)
        F_vals = F(x)
        f_amplitudes.append((f_vals.min(), f_vals.max(), scimba.xp.std(f_vals)))
        F_amplitudes.append((F_vals.min(), F_vals.max(), scimba.xp.std(F_vals)))

    f_amplitudes = scimba.xp.array(f_amplitudes)
    F_amplitudes = scimba.xp.array(F_amplitudes)

    print("\nStatistics over 100 GRFs:")
    print(
        f"f(x) - min: {f_amplitudes[:, 0].min():.3f}, "
        f"max: {f_amplitudes[:, 1].max():.3f}, "
        f"mean std: {f_amplitudes[:, 2].mean():.3f}"
    )
    print(
        f"F(x) - min: {F_amplitudes[:, 0].min():.3f}, "
        f"max: {F_amplitudes[:, 1].max():.3f}, "
        f"mean std: {F_amplitudes[:, 2].mean():.3f}"
    )
