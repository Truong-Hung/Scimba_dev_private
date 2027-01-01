"""Approximation space backed by a kernel collocation solve.

One variable per assembler; ``get_intermediate_values`` solves every collocation
system and stacks the coefficient arrays, as ``DGEllipticApproximationSpace``.
"""

from __future__ import annotations

from typing import Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    PARAMVEC_FUNC_TYPE,
    AbstractApproxSpace,
    default_post_processing,
    dofsl_pre_processing,
    dynamic,
    typed_variable,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

# Historical names: the dofsl split and the identity post-processing.
collocation_pre_processing = dofsl_pre_processing
collocation_post_processing = default_post_processing

#: Collocation points per batch of the per-point parameter Jacobian.
POINT_CHUNK = 256


class CollocationEllipticApproximationSpace(AbstractApproxSpace):
    """Approximation space whose DOFs come from a kernel collocation solve.

    Args:
        dims: Input dimensions, e.g. ``{"x": 2, "dofsl": 1}``.
        list_assemblers: One assembler (``EllipticCollocationScheme`` or
            ``EllipticMFSScheme``) per variable.
        model_type: The model type string (default ``"x_dofsl"``).
        pre_processing: Pre-processing applied before evaluation.
        post_processing: Post-processing applied after evaluation.
        matrix_free: Whether to use the matrix-free Newton solve.
        gauss_newton_adjoint: Backward-pass mode of each ``solve()`` (see
            ``newton_solve``). Ignored when ``matrix_free=True``.
        danskin: Backward-pass mode (see ``newton_solve``). Ignored when
            ``matrix_free=True``.
        newton_kwargs: Forward solve options: ``solver`` (e.g.
            ``LinearLeastSquares()`` for a linear PDE) or ``max_iter``, ``tol``,
            ``square_solver``; and ``matrix_regularization``.
    """

    assemblers = dynamic()  # pytree children (differentiable kernel params)

    def __init__(
        self,
        dims: dict[str, int] = {},
        list_assemblers: list = [],
        model_type: str = "x_dofsl",
        pre_processing: Callable = collocation_pre_processing,
        post_processing: Callable = collocation_post_processing,
        matrix_free: bool = False,
        gauss_newton_adjoint: bool = True,
        danskin: bool = False,
        newton_kwargs: dict = {},
    ):
        # Set assemblers BEFORE super().__init__ so compute_ndof() can read them.
        self.assemblers = list(list_assemblers)

        list_variables = [asm.variables for asm in self.assemblers]
        types_models = [m.variable_type for m in list_variables]
        size_models = [m.nb_variables for m in list_variables]
        pre_processings = [pre_processing for _ in list_variables]
        post_processings = [post_processing for _ in list_variables]

        # models=[] : assemblers are the pytree children (no double tracking).
        super().__init__(
            dims,
            model_type,
            [],
            types_models,
            size_models,
            pre_processings,
            post_processings,
        )

        self.matrix_free = matrix_free
        self.gauss_newton_adjoint = gauss_newton_adjoint
        self.danskin = danskin
        self.newton_kwargs = dict(newton_kwargs)

    def compute_ndof(self) -> int:
        """Total number of degrees of freedom over all assemblers.

        Returns:
            The summed number of DOFs.
        """
        return sum(asm.variables.ndof for asm in self.assemblers)

    def get_intermediate_values(self) -> tuple[NDARRAY_TYPE, ...]:
        """Solve every collocation system and stack the coefficient arrays.

        Returns:
            A 1-tuple containing the stacked ``dofsl`` array, differentiable
            through the Newton solver's implicit-function-theorem VJP.
        """
        if len(self.assemblers) == 0:
            return (scimba.xp.zeros((0,)),)

        dofsl_list = []
        for assembler in self.assemblers:
            solved = type(assembler).solve(
                assembler,
                matrix_free=self.matrix_free,
                gauss_newton_adjoint=self.gauss_newton_adjoint,
                danskin=self.danskin,
                **self.newton_kwargs,
            )
            dofsl_list.append(solved.variables.dofsl)

        return (scimba.xp.stack(dofsl_list, axis=0),)

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...]]:
        """Shapes of the stacked coefficient arrays.

        Returns:
            One shape tuple per assembler.
        """
        return tuple(asm.variables.dofsl.shape for asm in self.assemblers)

    def jac_intermediate_value_theta(
        self, i: int, partition: Callable | None = None, combine: Callable | None = None
    ) -> NDARRAY_TYPE:
        """``d dofs / d theta`` in closed form, the residual's Jacobian point by point.

        The solve is a (regularised) least squares, differentiated by the
        Gauss-Newton adjoint: ``d dofs/dtheta = -(J^T J + lambda I)^-1 J^T
        dR/dtheta``, ``-J^+ dR/dtheta`` when ``lambda = 0``, ``J = dR/ddofs``
        at the solution. ``dR/dtheta`` comes from the scheme's
        ``parameter_jacobian`` (one collocation point per reverse pass). Any
        other case (matrix-free solve, Danskin, the exact adjoint, a scheme
        without the hook) keeps the generic ``scimba.jacrev`` of the solve.

        Args:
            i: The index of the intermediate value (the stacked DOFs: 0).
            partition: ``space -> (active, frozen)``, matching the caller's
                own partition. ``None`` means :func:`auto_partition`.
            combine: ``(active, frozen) -> space``, the inverse of
                ``partition``. ``None`` matches ``partition=None``.

        Returns:
            The Jacobian, shape ``(intermediate_value_size, n_active)``.
        """
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_combine,
            auto_partition,
        )

        generic = super().jac_intermediate_value_theta
        if self.matrix_free or self.danskin:
            return generic(i, partition, combine)
        partition = auto_partition if partition is None else partition
        combine = auto_combine if combine is None else combine
        active, frozen = partition(self)
        theta, unravel = scimba.ravel(active)
        solutions = scimba.lax.stop_gradient(self.get_intermediate_values()[i])

        blocks = []
        for k, assembler in enumerate(self.assemblers):
            cls = type(assembler)
            hook = getattr(cls, "parameter_jacobian", None)
            dofs = solutions[k]

            def scheme_of(params, k=k):
                return combine(unravel(params), frozen).assemblers[k]

            rhs = None if hook is None else hook(scheme_of, theta, dofs, POINT_CHUNK)
            regularisation = float(
                self.newton_kwargs.get(
                    "matrix_regularization", assembler.matrix_regularization
                )
            )
            jacobian = cls._jacobian_scheme(assembler, dofs).reshape(
                -1, scimba.xp.size(dofs)
            )
            exact_fit = (
                jacobian.shape[0] == scimba.xp.size(dofs) and regularisation == 0.0
            )
            if rhs is None or not (self.gauss_newton_adjoint or exact_fit):
                return generic(i, partition, combine)
            if regularisation > 0.0:
                # As the solver's own adjoint: the QR of [J; sqrt(lambda) I],
                # never J^T J (the normal equations square the conditioning:
                # measured 4e-4 off at lambda = 1e-7).
                augmented = scimba.xp.concatenate(
                    [
                        jacobian,
                        scimba.xp.sqrt(regularisation)
                        * scimba.xp.eye(scimba.xp.size(dofs)),
                    ],
                    axis=0,
                )
                _, r = scimba.xp.linalg.qr(augmented, mode="reduced")
                y = scimba.scipy.linalg.solve_triangular(
                    r.T, jacobian.T @ rhs, lower=True
                )
                blocks.append(-scimba.scipy.linalg.solve_triangular(r, y, lower=False))
            else:
                blocks.append(-scimba.xp.linalg.lstsq(jacobian, rhs)[0])
        return scimba.xp.concatenate(blocks, axis=0)

    def create_variables(self) -> tuple[PARAMVEC_FUNC_TYPE, ...]:
        """Build the variable ParamFunctions (one per assembler).

        Returns:
            A tuple of ParamFunctions evaluating each kernel variable.
        """

        def make_eval_fn(i):
            def eval_fn(space, *args):
                # args = (x, [mu, ...], dofsl_stacked); dofsl_stacked[i] = coeffs
                var = space.assemblers[i].variables
                return var._evaluate_pure(var, args[-1][i, ...], *args[:-1])

            return eval_fn

        variables: tuple[ParamFunction, ...] = tuple()
        for i, (type_var, size) in enumerate(zip(self.types_models, self.size_models)):
            eval_fn = make_eval_fn(i)
            var = ParamFunction(self.dims, eval_fn, f_type=self.model_type)
            pre, post = self.pre_processings[i], self.post_processings[i]
            variables += (typed_variable(var, pre, post, type_var, size),)
        return variables
