"""Approximation spaces for DG hybrid solver."""

from __future__ import annotations

import copy
from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
    default_post_processing,
    dofsl_pre_processing,
    typed_variable,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

# Historical names: the dofsl split and the identity post-processing.
dg_pre_processing = dofsl_pre_processing
dg_post_processing = default_post_processing

#: Columns of ``dF/dtheta`` computed together (forward-mode tangents per batch):
#: bounds the memory of the parameter Jacobian of the residual.
JACOBIAN_CHUNK = 16

#: Up to this many DOFs, ``dF/du`` is formed dense and solved once for all the
#: parameter columns; beyond, each column is solved matrix-free.
DENSE_SOLVE_MAX = 6000


def _dofs_view(assembler: Any, flat: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Solver-layout DOFs as ``variables.dofsl`` holds them, flattened.

    A container solves on one flat vector and shows its patches stacked (or
    flat when their sizes differ), the rule of ``BlockStructuredVariables.dofsl``;
    a single scheme's layout is already the stored one.
    """
    split = getattr(assembler, "split", None)
    if split is None:
        return flat.reshape(-1)
    parts = split(flat)
    if len({part.shape for part in parts}) > 1:
        return scimba.xp.concatenate([part.reshape(-1) for part in parts])
    return scimba.xp.stack(parts, axis=0).reshape(-1)


class DGProjectionApproximationSpace(AbstractApproxSpace):
    """Approximation spaces for DG hybrid solver.

    Args:
        dims: A dictionary specifying the dimensions of input variables
            (e.g., {"x": 2, "t": 1, "mu": 0}), defaults to {}.
        list_models: A list of VariablesDG, defaults to [].
        model_type: The type of the model (e.g., "x_dofsl").
        pre_processing: Pre-processing function. Default to dg_pre_processing.
        post_processing: Post-processing function. Default to dg_post_processing.
        project_function: A callable function for projecting the solution.
            Defaults to None: the space holds its models' current ``dofsl``
            (a field given by its DOFs).
    """

    project_function: Callable

    def __init__(
        self,
        dims: dict[str, int] = {},
        list_models: list[VariablesDG] = [],
        model_type: str = "x_dofsl",
        pre_processing: Callable = dg_pre_processing,
        post_processing: Callable = dg_post_processing,
        project_function: Callable | None = None,
    ):
        types_models = [m.variable_type for m in list_models]
        size_models = [m.nb_variables for m in list_models]
        pre_processings = [pre_processing for m in list_models]
        post_processings = [post_processing for m in list_models]

        super().__init__(
            dims,
            model_type,
            list_models,
            types_models,
            size_models,
            pre_processings,
            post_processings,
        )

        self.project_function = project_function

    def compute_ndof(self) -> int:
        """Total number of degrees of freedom.

        Returns:
            The total number of degrees of freedom.
        """
        return sum(m.ndof for m in self.models)

    def get_intermediate_values(self) -> tuple[NDARRAY_TYPE, ...]:
        """Compute the intermediate values.

        Returns:
            The intermediate values.
        """
        if len(self.models) == 0:
            return (scimba.xp.zeros((0,)),)
        if self.project_function is None:
            return (scimba.xp.stack([var.dofsl for var in self.models], axis=0),)
        return (
            scimba.xp.stack(
                [var.projector(self.project_function) for var in self.models], axis=0
            ),
        )

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...]]:
        """Shapes of the intermediate values.

        Returns:
            The shapes of the intermediate values.
        """
        return tuple(var.dofsl.shape for var in self.models)

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Construct the variables as ParamFunction of the models.

        Returns:
            The variables of the models.
        """

        def make_eval_fn(i):
            def eval_fn(space, *args):
                var = space.models[i]
                return var.local_evaluate_pure(var, args[-1][i, ...], *args[:-1])

            return eval_fn

        variables: tuple[ParamFunction, ...] = tuple()
        for i, (type_var, size) in enumerate(zip(self.types_models, self.size_models)):
            eval_fn = make_eval_fn(i)
            var = ParamFunction(
                self.dims,
                eval_fn,
                f_type=self.model_type,
            )
            pre, post = self.pre_processings[i], self.post_processings[i]
            variables += (typed_variable(var, pre, post, type_var, size),)
        return variables


class DGEllipticApproximationSpace(AbstractApproxSpace):
    """Approximation space solved via Newton-Raphson on an elliptic DG problem.

    One DG variable per assembler; ``get_intermediate_values`` solves each problem
    and stacks the DOF arrays. Differentiable through the implicit solve.

    Args:
        dims: A dictionary specifying the dimensions of input variables
            (e.g., {"x": 2, "t": 1, "mu": 0}), defaults to {}.
        list_assemblers: A list of assemblers for the DG problem, default to [].
        model_type: The type of the model (e.g., "x_dofsl").
        pre_processing: Pre-processing function. Default to dg_pre_processing.
        post_processing: Post-processing function. Default to dg_post_processing.
        matrix_free: Whether to use matrix-free methods.
        newton_kwargs: A dictionary of keyword arguments for the Newton-Raphson solver.
        warm_start: Start every solve, forward and adjoint, where the previous
            optimisation step ended (``warm_state``), as the FWI does; the
            training loop carries it (``Projector.project_persistent_state``,
            or ``build_one_step_optim(persistent=True)``).
    """

    assemblers: list  # pytree children: PDE params c_θ are differentiable
    matrix_free: bool  # static
    newton_kwargs: dict  # static
    # {"dofsl_init", "adjoint_init"}, one start per assembler, or None.
    warm_state: dict | None

    def __init__(
        self,
        dims: dict[str, int] = {},
        list_assemblers: list = [],
        model_type: str = "x_dofsl",
        pre_processing: Callable = dg_pre_processing,
        post_processing: Callable = dg_post_processing,
        matrix_free: bool = False,
        newton_kwargs: dict = {},
        warm_start: bool = False,
    ):
        # Set assemblers BEFORE super().__init__ so compute_ndof() can access them.
        self.assemblers = list(list_assemblers)

        list_variables = [asm.variables for asm in self.assemblers]
        types_models = [v.variable_type for v in list_variables]
        size_models = [v.nb_variables for v in list_variables]
        pre_processings = [pre_processing for _ in list_variables]
        post_processings = [post_processing for _ in list_variables]

        # models=[] : assemblers are direct pytree children; no double-tracking.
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
        self.newton_kwargs = dict(newton_kwargs)
        self.warm_state = None
        if warm_start:
            # Copies: a start must not share its leaves with the assembler's.
            starts = tuple(scimba.xp.array(a._initial_dofs()) for a in self.assemblers)
            self.warm_state = {
                "dofsl_init": starts,
                "adjoint_init": tuple(scimba.xp.zeros_like(s) for s in starts),
            }

    def with_warm_state(
        self, state: dict, rebuild: bool = False
    ) -> DGEllipticApproximationSpace:
        """The space starting its solves from ``state``.

        Args:
            state: ``{"dofsl_init", "adjoint_init"}``, one start per assembler,
                in the solver's layout.
            rebuild: A step is being taken (nothing here depends on it).

        Returns:
            The new space.

        Raises:
            TypeError: If the space was built without ``warm_start``.
        """
        del rebuild
        if self.warm_state is None:
            raise TypeError(
                "this space was built with warm_start=False: it carries no warm "
                "state to move"
            )
        new = copy.copy(self)
        new.warm_state = state
        return new

    def _starts(self, k: int) -> tuple:
        """``(dofsl_init, adjoint_init)`` of assembler ``k``, or ``(None, None)``."""
        if self.warm_state is None:
            return None, None
        return self.warm_state["dofsl_init"][k], self.warm_state["adjoint_init"][k]

    def compute_ndof(self) -> int:
        """Total number of degrees of freedom.

        Returns:
            The total number of degrees of freedom.
        """
        return sum(asm.variables.ndof for asm in self.assemblers)

    def get_intermediate_values(self) -> tuple[NDARRAY_TYPE, ...]:
        """Compute the intermediate values.

        Returns:
            The intermediate values.
        """
        if len(self.assemblers) == 0:
            return (scimba.xp.zeros((0,)),)

        dofsl_list = []
        for k, assembler in enumerate(self.assemblers):
            dofsl_init, adjoint_init = self._starts(k)
            # Gradients flow through the solve's custom VJP, whose cotangents of
            # the two starts are (u, lambda) when warm-starting: the next state.
            dofs, _ = type(assembler).solve_pure(
                assembler,
                dofsl_init,
                matrix_free=self.matrix_free,
                adjoint_init=adjoint_init,
                **self.newton_kwargs,
            )
            assembler._store_dofs(dofs)
            dofsl_list.append(assembler.variables.dofsl)

        return (scimba.xp.stack(dofsl_list, axis=0),)

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...]]:
        """Shapes of the intermediate values.

        Returns:
            The shapes of the intermediate values.
        """
        return tuple(asm.variables.dofsl.shape for asm in self.assemblers)

    def jac_intermediate_value_theta(
        self, i: int, partition: Callable | None = None, combine: Callable | None = None
    ) -> NDARRAY_TYPE:
        """``d dofs / d theta`` by the implicit function theorem: ``-K^-1 dF/dtheta``.

        At the solution ``u`` of ``F(u, theta) = 0``, with ``K = dF/du``. The
        parameter Jacobian of the residual is taken at ``u`` fixed (the
        assembly alone, forward mode, ``JACOBIAN_CHUNK`` columns at a time),
        then solved once for all its columns: dense up to ``DENSE_SOLVE_MAX``
        DOFs, matrix-free beyond. Replaces the generic ``scimba.jacrev`` of the
        solve, which back-propagates one cotangent per DOF through the whole
        assembly.

        Args:
            i: The index of the intermediate value (the stacked DOFs: 0).
            partition: ``space -> (active, frozen)``, matching the caller's
                own partition. ``None`` means :func:`auto_partition`.
            combine: ``(active, frozen) -> space``, the inverse of
                ``partition``. ``None`` matches ``partition=None``.

        Returns:
            The Jacobian, shape ``(intermediate_value_size, n_active)``.
        """
        from scimba_jax.linear_approximation.galerkin.galerkin import (
            forward_parameter_jacobian,
        )
        from scimba_jax.linear_approximation.solvers.krylov import linear_solve
        from scimba_jax.linear_approximation.transfer.hierarchy import (
            assemble_level_operator,
            level_from_scheme,
        )
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_combine,
            auto_partition,
        )

        partition = auto_partition if partition is None else partition
        combine = auto_combine if combine is None else combine
        active, frozen = partition(self)
        theta, unravel = scimba.ravel(active)

        blocks = []
        for k, assembler in enumerate(self.assemblers):
            cls = type(assembler)
            assembly_fn = cls._make_assembly_fn()
            # In the solver's layout (flat for a container), at the solution.
            dofs, _ = cls.solve_pure(
                assembler,
                self._starts(k)[0],
                matrix_free=self.matrix_free,
                **self.newton_kwargs,
            )
            dofs = scimba.lax.stop_gradient(dofs)

            def scheme_of(params, k=k):
                return combine(unravel(params), frozen).assemblers[k]

            # The scheme's own (local) parameter Jacobian when it has one.
            hook = getattr(cls, "parameter_jacobian", None)
            jacobian = (
                None if hook is None else hook(scheme_of, theta, dofs, JACOBIAN_CHUNK)
            )
            if jacobian is None:
                jacobian = forward_parameter_jacobian(
                    lambda p, a=assembly_fn, d=dofs: a(scheme_of(p), d).reshape(-1),
                    theta,
                    JACOBIAN_CHUNK,
                )
            rhs = -jacobian  # (N, P)
            if rhs.shape[0] <= DENSE_SOLVE_MAX:
                level = level_from_scheme(assembler, dofs)
                stiffness = assemble_level_operator(level, chunk=JACOBIAN_CHUNK)
                columns = scimba.xp.linalg.solve(stiffness, rhs)
            else:
                columns = self._solve_columns(assembler, dofs, rhs, linear_solve)
            # Each column to the layout of the intermediate value.
            in_view = scimba.vmap(
                lambda column, a=assembler: _dofs_view(a, column),
                in_axes=1,
                out_axes=1,
            )(columns)
            blocks.append(in_view)
        return scimba.xp.concatenate(blocks, axis=0)

    def _solve_columns(
        self, assembler: Any, dofs: Any, rhs: Any, linear_solve: Callable
    ) -> NDARRAY_TYPE:
        """``K^-1 rhs`` column by column, matrix-free, the space's Krylov method."""
        jvp_fn = type(assembler)._make_jvp_base_fn()

        def matvec(v):
            return jvp_fn(assembler, dofs, v.reshape(dofs.shape)).reshape(-1)

        solver = self.newton_kwargs.get("cg_solver", "gmres")
        tol = self.newton_kwargs.get("tol", 1e-10)
        max_iter = self.newton_kwargs.get("max_iter_linear", 1000)

        def solve_column(b):
            return linear_solve(solver, matvec, b, tol, None, max_iter)[0]

        return scimba.lax.map(solve_column, rhs.T, batch_size=JACOBIAN_CHUNK).T

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Construct the variables as ParamFunction of the models.

        Returns:
            The variables of the models.
        """

        def make_eval_fn(i):
            def eval_fn(space, *args):
                # args = (x, dofsl_stacked)  with dofsl_stacked[i] = cell DOFs
                assembler, dofs = space.assemblers[i], args[-1][i, ...]
                # A scheme whose field reads more than its DOFs (a closed
                # scheme: u_h + G(alpha)) gives the space at these DOFs.
                at = getattr(assembler, "evaluation_variables", None)
                var = assembler.variables if at is None else at(dofs)
                return var.local_evaluate_pure(var, dofs, *args[:-1])

            return eval_fn

        variables: tuple[ParamFunction, ...] = tuple()
        for i, (type_var, size) in enumerate(zip(self.types_models, self.size_models)):
            eval_fn = make_eval_fn(i)
            var = ParamFunction(
                self.dims,
                eval_fn,
                f_type=self.model_type,
            )
            pre, post = self.pre_processings[i], self.post_processings[i]
            variables += (typed_variable(var, pre, post, type_var, size),)
        return variables


#: The name of the ``scimba_jax_dg`` branch (the space serves FEM and DG alike).
GalerkinEllipticApproximationSpace = DGEllipticApproximationSpace
