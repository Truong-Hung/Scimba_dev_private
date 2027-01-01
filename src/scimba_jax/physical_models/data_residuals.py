"""A module for representing equations like u(data args) = data vals."""

from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE, DataResidual
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class CollocDataResidual(DataResidual):
    """A class for evaluation at data points.

    Args:
        size: The number of scalar equations of the residual.
        model_type: The symbols (t, x, n, v, mu) involved, e.g. ``"x_mu"``.
        data: Batched arrays ``(args..., values)`` with ``values = f(*args)``.
        batchable_args: Whether the args vary across a batch of residuals.
    """

    def __init__(
        self,
        size: int = 1,
        model_type: str = "x_mu",
        data: tuple[NDARRAY_TYPE, ...] = tuple(),
        batchable_args: bool = False,
    ):
        super().__init__(size, model_type, data=data, batchable_args=batchable_args)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the trial function itself, evaluated against the data.

        Args:
            *vars: the variables of the residual; the first one is the trial
                function returned by the method.

        Returns:
            the trial function itself.
        """
        return vars[0]


class CollocComponentsDataResidual(DataResidual):
    """Data on some components of the first variable: ``u_c(args) = values``.

    For measurements of a part of a vector unknown, e.g. the velocity
    ``(u, v, w)`` of a network ``x -> (u, v, w, p)`` (no pressure measured).

    Args:
        components: The components of the first variable that are measured,
            in the order of the columns of ``values``.
        model_type: The symbols (t, x, n, v, mu) involved, e.g. ``"x"``.
        data: Batched arrays ``(args..., values)``, ``values`` of shape
            ``(n, len(components))``.
        batchable_args: Whether the args vary across a batch of residuals.
    """

    def __init__(
        self,
        components: tuple[int, ...],
        model_type: str = "x_mu",
        data: tuple[NDARRAY_TYPE, ...] = tuple(),
        batchable_args: bool = False,
    ):
        self.components = tuple(int(c) for c in components)
        super().__init__(
            len(self.components), model_type, data=data, batchable_args=batchable_args
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """The measured components of the first variable.

        Args:
            *vars: the variables of the residual; the first one is measured.

        Returns:
            Its components ``components``, concatenated.
        """
        return ParamVecFunction.cat([vars[0].component(c) for c in self.components])
