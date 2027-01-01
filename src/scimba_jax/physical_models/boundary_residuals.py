"""Some boundary conditions."""

import scimba
from scimba_jax.domains.meshless_domains.base import SurfacicDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_residuals import (
    F_RHS_TYPE,
    NDARRAY_TYPE,
    # NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    BoundaryResidual,
    dynamic,
)
from scimba_jax.utils.functional_fields import (
    AbstractFunctionalField,
    FixedFunction,
    ParametricField,
)

VALUE_TYPE = float | int | NDARRAY_TYPE


class DirichletResidual(BoundaryResidual):
    """A Dirichlet boundary residual.

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        size: Number of solution components.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Prescribed boundary values, or ``None``.
        time_domain: The time domain of the problem, or ``None`` for steady.
    """

    def __init__(
        self,
        domain: dict[str, SurfacicDomain],
        size: int = 1,
        model_type: str = "x_mu",
        f_rhs: F_RHS_TYPE = None,
        time_domain: tuple[float, ...] | None = None,
    ):
        super().__init__(
            domain=domain,
            size=size,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the Dirichlet residual, rho itself.

        Args:
            *vars: The trial function on the boundary (with normals).

        Returns:
            The trial function itself, as the Dirichlet residual.
        """
        # Here assume that variables are functions of normals
        rho = vars[0]
        return rho


class NeumannResidual(BoundaryResidual):
    """A Neumann boundary residual.

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        size: Number of solution components.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Prescribed normal flux, or ``None``.
        time_domain: The time domain of the problem, or ``None`` for steady.
    """

    def __init__(
        self,
        domain: dict[str, SurfacicDomain],
        size: int = 1,
        model_type: str = "x_mu",
        f_rhs: F_RHS_TYPE = None,
        time_domain: tuple[float, ...] | None = None,
    ):
        super().__init__(
            domain=domain,
            size=size,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the Neumann residual, grad(rho) . n.

        Args:
            *vars: The trial function on the boundary (with normals).

        Returns:
            The normal derivative of the trial function.
        """
        # Here assume that variables are functions of normals
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        # rho_with_n = rho.with_normals()
        grad_x_rho = rho.gradient("x")
        n_model = ParamFieldFunction(
            rho.dims,
            lambda *args: args[rho.argnums["n"]],
            rho.f_type,
        )
        grad_n_rho = grad_x_rho.dot(n_model)
        return grad_n_rho


class RobinResidual(BoundaryResidual):
    """A Robin boundary residual.

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        size: Number of solution components.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Prescribed boundary data, or ``None``.
        A: Diffusivity acting on the gradient term; a constant, array, or
            ``x -> value``. ``None`` means no diffusion: the gradient term is
            absent (pass ``np.eye(dim)`` for the plain normal derivative).
        alpha: Coefficient of the gradient term; a constant or ``x -> value``.
            Defaults to ``0`` when ``None``.
        beta: Coefficient of the zeroth-order term; a constant or
            ``x -> value``. Defaults to ``1`` when ``None``.

    To batch models whose coefficients are different functions, pass them as
    functional fields of one class (as for ``f_rhs``).
    """

    A = dynamic()
    alpha = dynamic()
    beta = dynamic()

    def __init__(
        self,
        domain: dict[str, SurfacicDomain],
        size: int = 1,
        model_type: str = "x_mu",
        f_rhs: F_RHS_TYPE = None,
        A: VALUE_TYPE | F_RHS_TYPE = None,  # noqa: N803
        alpha: VALUE_TYPE | F_RHS_TYPE = None,
        beta: VALUE_TYPE | F_RHS_TYPE = None,
    ):
        super().__init__(
            domain=domain,
            size=size,
            model_type=model_type,
            f_rhs=f_rhs,
        )
        assert len(domain.values()) > 0
        self.A = self._set_a_alpha_beta(A, None)
        self.alpha = self._set_a_alpha_beta(alpha, 0.0)
        self.beta = self._set_a_alpha_beta(beta, 1.0)

    def _set_a_alpha_beta(
        self, argument: VALUE_TYPE | F_RHS_TYPE, default: VALUE_TYPE
    ) -> VALUE_TYPE | AbstractFunctionalField | FixedFunction:
        if argument is None:
            return default
        elif isinstance(argument, VALUE_TYPE) or isinstance(
            argument, (AbstractFunctionalField, ParametricField)
        ):
            return argument
        # One function is a FixedFunction, as for f_rhs; to batch different
        # functions, pass a functional field.
        return FixedFunction(argument)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the Robin residual, alpha * (A grad(rho)) . n + beta * rho.

        Args:
            *vars: The trial function on the boundary (with normals).

        Returns:
            The Robin residual.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        # Here assume that variables are functions of x, n, mu
        grad_x_rho = rho.gradient("x")
        n_model = ParamFieldFunction(
            rho.dims,
            lambda *args: args[rho.argnums["n"]],
            rho.f_type,
        )

        order0 = self.beta * rho
        if self.A is None:
            return order0
        order1 = self.alpha * (self.A @ grad_x_rho).dot(n_model)
        return order1 + order0


class PeriodicDirichletResidual(BoundaryResidual):
    """Enforces u(t, x) = u(t, x_mirror) for all boundary points as a soft penalty.

    The mirror of ``x`` is ``x_sum - x`` (``-x`` on ``[-1, 1]``).

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        x_sum: Sum of the mirror points' coordinates (``x_left + x_right``);
            the mirror of ``x`` is ``x_sum - x``.
        size: Number of solution components.
        model_type: The variable layout (default ``"t_x_mu"``).
        f_rhs: Prescribed boundary data, or ``None``.
        time_domain: The time domain of the problem, or ``None``.
    """

    x_sum: float = 0.0

    def __init__(
        self,
        domain: dict[str, SurfacicDomain],
        x_sum: float = 0.0,
        size: int = 1,
        model_type: str = "t_x_mu",
        f_rhs: F_RHS_TYPE = None,
        time_domain: tuple[float, ...] | None = None,
    ):
        super().__init__(
            domain=domain,
            size=size,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.x_sum = x_sum

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the periodicity residual, u(t, x) - u(t, x_mirror).

        Args:
            *vars: The trial function on the boundary.

        Returns:
            ``u(x) - u(x_mirror)``, the periodicity residual.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)
        x_s = self.x_sum
        x_idx = u.argnums["x"] - 1  # position in *args (space not counted)

        def u_mirror_fn(m, *args):
            x_new = scimba.xp.full_like(args[x_idx], x_s) - args[x_idx]
            new_args = args[:x_idx] + (x_new,) + args[x_idx + 1 :]
            return u(m, *new_args)

        u_mirror = ParamScalarFunction(u.dims, u_mirror_fn, f_type=u.f_type)
        return u - u_mirror
