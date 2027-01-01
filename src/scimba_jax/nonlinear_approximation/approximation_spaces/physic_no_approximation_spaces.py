"""A module defining approximation spaces for neural operators."""

from __future__ import annotations

import math
from typing import Any, Callable, cast

from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
    default_post_processing,
    dofsl_pre_processing,
    per_model,
    typed_variable,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

# Historical names: the dofsl split and the identity post-processing.
physic_no_pre_processing = dofsl_pre_processing
physic_no_post_processing = default_post_processing


class PhysicNOApproximationSpace(AbstractApproxSpace):
    """A class for approximation space wrapping a list of Neural Operators (NOs).

    Args:
        dims: the dimensions of the variables involved.
        list_models: the list of NOs.
        model_type: the type of the model, defaults to "x"
        pre_processing: the pre-processing for all NOs
        post_processing: the post-processing for all NOs
    """

    def __init__(
        self,
        dims: dict[str, int] = {},
        list_models: list[AbstractPhysicNO] = [],
        model_type: str = "x",
        pre_processing: Callable | list[Callable] = physic_no_pre_processing,
        post_processing: Callable | list[Callable] = physic_no_post_processing,
    ):
        types_models = [m.type_model for m in list_models]
        size_models = [m.model_size for m in list_models]

        super().__init__(
            dims,
            model_type,
            list_models,
            types_models,
            size_models,
            per_model(pre_processing, len(list_models), "pre_processings"),
            per_model(post_processing, len(list_models), "post_processings"),
        )

    def compute_ndof(self) -> int:
        """Get number of degrees of freedom, i.e. parameters of self.

        Returns:
            the nb of parameters of the NOs.
        """
        return sum(m.ndof() for m in self.models)

    def get_intermediate_values(self, *args: Any) -> tuple[NDARRAY_TYPE, ...]:
        """Compute encoded and propagated solution for input for each NO.

        Args:
            *args: the input values.

        Returns:
            the encoded and propagated input for each NO.
        """
        return tuple(
            cast(AbstractPhysicNO, var).propagator(
                cast(AbstractPhysicNO, var).encoder(*args)
            )
            for var in self.models
        )

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...], ...]:
        """Get the shapes of encoded inputs.

        Returns:
            the shapes of encoded input for each NO.
        """
        return tuple(cast(AbstractPhysicNO, var).beta_shape() for var in self.models)

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Get the variables of self.

        Returns:
            the variable associated with each NO.
        """
        beta_shapes = self.get_intermediate_values_shapes()
        dims = [self.dims | {"beta": math.prod(a_s)} for a_s in beta_shapes]
        model_type = self.model_type + "_beta"
        nb_betas = len(beta_shapes)

        def make_eval_fn(i):
            def eval_fn(space, *args):
                var = space.models[i]
                return var.decoder(args[-nb_betas + i], *args[:-nb_betas])

            return eval_fn

        variables: tuple[ParamFunction, ...] = tuple()
        for i, (type_var, size) in enumerate(zip(self.types_models, self.size_models)):
            eval_fn = make_eval_fn(i)
            var = ParamFunction(
                dims[i],
                eval_fn,
                f_type=model_type,
            )
            pre, post = self.pre_processings[i], self.post_processings[i]
            variables += (typed_variable(var, pre, post, type_var, size),)
        return variables
