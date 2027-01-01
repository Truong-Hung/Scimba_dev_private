"""Shared Newton machinery for every Galerkin scheme (FEM and DG, mono/multi-space).

A subclass supplies ``_assembly_scheme_pure``, ``_jacobian_scheme``,
``_jacobian_vector_product`` and the hooks :meth:`_initial_dofs` and
:meth:`_store_dofs`. The DOFs are an opaque flat vector here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import warnings
from typing import Any, Callable, Iterator

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers import (
    AbstractNonlinearSolver,
    solve_batch_with_implicit_diff,
    solve_with_implicit_diff,
)
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov, make_solver
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import pre_computed_values
from scimba_jax.physical_models.pre_computation import with_dofs
from scimba_jax.physical_models.weak_boundary_conditions import (
    NonlocalBoundaryWeakForm,
)
from scimba_jax.utils.memo import memo
from scimba_jax.utils.padded_batch import is_concrete
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef

# ----------------------------------------------------------------------
# The model's pre-computation, shared by every Galerkin scheme
# ----------------------------------------------------------------------


def declares_nonsymmetric_jacobian(scheme: Any) -> bool:
    """Whether the scheme's model or flux declares a non-symmetric Jacobian.

    Reads ``jacobian_symmetric = False`` on the weak forms of the model and
    on the scheme's flux (``AbstractWeakForm``, ``AbstractFlux``): a static
    declaration, no probe, nothing at run time. Absent or ``None`` means "not
    declared", not "symmetric".

    Args:
        scheme: A Galerkin scheme.

    Returns:
        True when something declares it.
    """
    model = getattr(scheme, "pde", None)
    forms = list(getattr(model, "weak_forms", {}).values())
    parts = [*forms, getattr(scheme, "flux", None)]
    return any(getattr(part, "jacobian_symmetric", None) is False for part in parts)


def default_solver_for(
    scheme: Any, solver: Any, matrix_free: bool, options: dict
) -> Any:
    """:func:`make_solver`, with GMRES for a declared non-symmetric Jacobian.

    CG assumes a symmetric operator. When the scheme declares otherwise
    (:func:`declares_nonsymmetric_jacobian`), the default Newton-Krylov (no
    ``solver``, no ``cg_solver`` option) is built with ``cg_solver="gmres"``;
    a ``NewtonKrylov`` the caller built with CG gets a warning, since it may
    stall or converge slowly.

    Args:
        scheme: The scheme to solve.
        solver: The ``solver=`` argument, or None.
        matrix_free: Which default to build.
        options: The settings of the default solver.

    Returns:
        The solver.
    """
    if not (matrix_free and declares_nonsymmetric_jacobian(scheme)):
        return make_solver(solver, matrix_free, **options)
    if solver is None and "cg_solver" not in options:
        return NewtonKrylov(**{"cg_solver": "gmres", **options})
    solver = make_solver(solver, matrix_free, **options)
    if getattr(solver, "cg_solver", None) == "lax":
        warnings.warn(
            f"{type(scheme).__name__}: the Jacobian of this scheme is declared "
            "non-symmetric (advection, upwind flux, or a diffusion that depends "
            "on the unknown) and cg_solver='lax' is CG, which needs a symmetric "
            "operator: it may stall or be slow. Use cg_solver='gmres' or "
            "'bicgstab'.",
            stacklevel=3,
        )
    return solver


def overrides_hook(model: Any, hook: str) -> bool:
    """Whether the model defines its own ``hook`` (a pre-computation).

    Args:
        model: The physical model.
        hook: ``"pre_computation"`` or ``"pre_computation_without_diff"``.

    Returns:
        ``True`` if the model's class overrides the base class's ``hook``.
    """
    method = getattr(type(model), hook, None)
    return method is not None and method is not getattr(AbstractPhysicalWeakModel, hook)


# Set while a container (multi-patch) holds the values of its whole field: the
# patches it assembles read them and do not call the hook on their own DOFs.
_OWNED = scimba.context_var("scimba_pre_computation_owned", default=False)


def _hook_values(model: Any, field: Any) -> dict | None:
    """Frozen values (``stop_gradient``) merged with differentiated ones, or None."""
    frozen = overrides_hook(model, "pre_computation_without_diff")
    differentiated = overrides_hook(model, "pre_computation")
    if not (frozen or differentiated):
        return None
    values = {}
    if frozen:
        values |= scimba.lax.stop_gradient(model.pre_computation_without_diff(field))
    if differentiated:
        values |= model.pre_computation(field)
    return values


@contextlib.contextmanager
def owned_pre_computation(model: Any, field: Any) -> Iterator[None]:
    """The model's values on a whole field, for everything assembled inside.

    A multi-patch container opens it around its assembly: the hook runs once
    on the field of every patch, and the patch schemes it calls read these
    values instead of calling the hook on their own DOFs.

    Args:
        model: The (shared) model.
        field: The field the model sees.

    Yields:
        None: the block runs with the values readable by the forms.
    """
    values = _hook_values(model, field)
    token = _OWNED.set(True)
    try:
        with pre_computed_values(values):
            yield
    finally:
        _OWNED.reset(token)


def pre_computed(scheme_pytree: Any, dofsl: Any) -> dict | None:
    """The model's pre-computed values at these DOFs, or ``None`` if it has none.

    The model receives :meth:`Galerkin.field` at these DOFs.

    Args:
        scheme_pytree: The scheme, possibly traced.
        dofsl: The DOFs, flat or one array per space.

    Returns:
        The frozen values (``stop_gradient``) merged with the differentiated
        ones; ``None`` when there are none, or when a container already holds
        them (:func:`owned_pre_computation`).
    """
    if _OWNED.get() or not has_pre_computation(scheme_pytree):
        return None
    return _hook_values(scheme_pytree.pde, scheme_pytree.field(dofsl))


def pre_computation_context(scheme_pytree: Any, dofsl: Any) -> Any:
    """A context in which the forms read the model's values at these DOFs.

    Args:
        scheme_pytree: The scheme.
        dofsl: The DOFs, flat or one array per space.

    Returns:
        The context manager (a null one when the model pre-computes nothing).
    """
    values = pre_computed(scheme_pytree, dofsl)
    return contextlib.nullcontext() if values is None else pre_computed_values(values)


def placeholder_pre_computation_context(scheme_pytree: Any, dofsl: Any) -> Any:
    """Zeros shaped as the model's values, for what reads only their structure.

    The fast assembly's preparation traces the forms to build its plan: the
    values' shapes matter, not the values. Running the hook there runs it out
    of any ``jit``, one compilation per operation (measured on ITER's shape
    control: about 400 compilations, 5 s, for a topology search).

    Args:
        scheme_pytree: The scheme.
        dofsl: The DOFs, flat or one array per space.

    Returns:
        The context manager (a null one when the model pre-computes nothing).
    """
    if _OWNED.get() or not has_pre_computation(scheme_pytree):
        return contextlib.nullcontext()
    shapes = scimba.eval_shape(lambda d: pre_computed(scheme_pytree, d), dofsl)
    zeros = scimba.tree_util.tree_map(
        lambda s: scimba.xp.zeros(s.shape, s.dtype), shapes
    )
    return pre_computed_values(zeros)


def with_pre_computation(method: Any) -> Any:
    """Run ``method(scheme, dofsl, ...)`` with the model's pre-computed values.

    Decorates the entry points that evaluate the forms (residual, element
    matrices, local Jacobians): the values are computed inside, so a
    derivative of the decorated function goes through a differentiated
    pre-computation.

    Args:
        method: ``(scheme_pytree, dofsl_flat, *args, **kwargs) -> Any``.

    Returns:
        The wrapped method.
    """

    @functools.wraps(method)
    def wrapped(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, *args: Any, **kwargs: Any
    ):
        with pre_computation_context(scheme_pytree, dofsl):
            return method(scheme_pytree, dofsl, *args, **kwargs)

    return wrapped


def differentiates_pre_computation(scheme_pytree: Any) -> bool:
    """Whether the model's ``pre_computation`` (differentiated) is defined.

    Args:
        scheme_pytree: The scheme.

    Returns:
        ``True`` when the residual's derivative couples every cell to the DOFs
        the pre-computation reads.
    """
    return overrides_hook(scheme_pytree.pde, "pre_computation")


def has_pre_computation(scheme_pytree: Any) -> bool:
    """Whether the model pre-computes anything (frozen or differentiated).

    Args:
        scheme_pytree: The scheme.

    Returns:
        ``True`` when a form may read :meth:`AbstractWeakForm.pre_computed`.
    """
    model = scheme_pytree.pde
    return overrides_hook(model, "pre_computation_without_diff") or overrides_hook(
        model, "pre_computation"
    )


def refuse_blocks_with_global_derivative(scheme_pytree: Any, what: str) -> None:
    """Refuse an assembled operator when ``pre_computation`` is differentiated.

    Args:
        scheme_pytree: The scheme.
        what: The refused operation, for the message.

    Raises:
        NotImplementedError: When the model's ``pre_computation`` is
            differentiated.
    """
    if differentiates_pre_computation(scheme_pytree):
        raise NotImplementedError(
            f"{what}: the model's pre_computation is differentiated, and its "
            "derivative couples every cell to the DOFs it reads -- no element "
            "matrix holds it, so the Jacobian (and the adjoint) would be wrong. "
            "Use linearization='jvp', or pre_computation_without_diff."
        )


def resolve_block_chunk(
    scheme_pytree: Any,
    width: int,
    n_cells: int,
    column_bytes: int = 0,
    parallel: int = 1,
) -> int:
    """The batch size of a block assembly: columns per batch, capped in cells.

    ``BLOCK_COLUMNS`` sets the columns of a batch, ``BLOCK_BYTES`` (when the
    scheme has it) bounds their memory from ``column_bytes``, and both are
    shared by the ``parallel`` patches a container assembles in one ``vmap``.

    Args:
        scheme_pytree: The scheme, for its ``BLOCK_COLUMNS``/``BLOCK_CHUNK``/
            ``BLOCK_BYTES``.
        width: Local DOFs per cell, ``nb_basis * out_dim``.
        n_cells: Cells to assemble; a batch never exceeds it.
        column_bytes: Working memory of one column of one cell (0: unknown).
        parallel: Patches assembled side by side (a container's ``vmap``).

    Returns:
        Cells per batch.
    """
    columns = getattr(scheme_pytree, "BLOCK_COLUMNS", None)
    cap = scheme_pytree.BLOCK_CHUNK
    if columns is None or width <= 0:
        return cap
    parallel = max(1, int(parallel))
    cells = min(cap, int(columns) // (int(width) * parallel), n_cells)
    budget = getattr(scheme_pytree, "BLOCK_BYTES", None)
    if budget and column_bytes > 0:
        cells = min(cells, int(budget) // (int(column_bytes) * int(width) * parallel))
    return max(1, cells)


def compiled_blocks(scheme_pytree: Any, dofsl: Any, chunk: Any = None) -> Any:
    """``(blocks, residual)`` from the class's jitted block assembly, outside traces.

    An ``element_matrices`` called eagerly (an inner product, a dense check, a
    field set-up) ran its whole assembly op by op, one compiled program per
    operation; through :meth:`Galerkin._make_element_matrices_fn` it is one
    program, shared by schemes of one structure.

    Args:
        scheme_pytree: The scheme.
        dofsl: Where to linearise.
        chunk: The caller's batch size; only the default (None) is compiled.

    Returns:
        What ``element_matrices_and_residual`` returns, or None inside a trace,
        with an explicit ``chunk``, or for a class without the jitted assembly.
    """
    if chunk is not None or not is_concrete(scheme_pytree, dofsl):
        return None
    factory = getattr(type(scheme_pytree), "_make_element_matrices_fn", None)
    if factory is None or not hasattr(
        type(scheme_pytree), "element_matrices_and_residual"
    ):
        return None
    return factory()(scheme_pytree, dofsl)


def element_blocks(cls: type, scheme_pytree: Any, dofsl: Any, *chunk: Any) -> Any:
    """``cls.element_matrices_and_residual(...)[0]``, compiled once outside traces."""
    compiled = compiled_blocks(scheme_pytree, dofsl, *chunk)
    if compiled is not None:
        return compiled[0]
    return cls.element_matrices_and_residual(scheme_pytree, dofsl, *chunk)[0]


def as_param_function(
    basis: Any, space_dim: int, fn: Any, f_type: str = "x", size: int | None = None
):
    """Wrap one space's local evaluation in the ParamFunction class it deserves.

    ``"scalar"`` gives a :class:`ParamScalarFunction`, ``"field"`` a
    :class:`ParamFieldFunction`, any other a :class:`ParamVecFunction`.

    Args:
        basis: The space's trial (or test) basis, which carries ``basis_type``.
        space_dim: Dimension of the mesh the integration runs on.
        fn: The ``(scheme_pytree, x) -> values`` evaluation to wrap.
        f_type: Its arguments (``"x"``, or ``"x_mu"`` for collocation).
        size: Components of a vector function; ``basis.out_dim`` by default.

    Returns:
        A ParamScalar/Field/VecFunction, per the basis type.
    """
    dims = {"x": space_dim, "mu": 0}
    if basis.basis_type == "scalar":
        return ParamScalarFunction(dims=dims, fn=fn, f_type=f_type)
    if basis.basis_type == "field":
        return ParamFieldFunction(dims=dims, fn=fn, f_type=f_type)
    size = basis.out_dim if size is None else size
    return ParamVecFunction(size=size, dim=dims, fn=fn, f_type=f_type)


def jitted_solve(
    solver: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    jvp_fn: Any,
    linearize_fn: Any,
) -> Callable:
    """A jitted ``(scheme, dofs) -> (dofs, report)``, memoised on its callables.

    A pytree preconditioner is passed as an argument at call time; any other
    one is captured.

    Args:
        solver: A frozen (hashable) solver strategy.
        assembly_fn: ``(scheme, dofsl) -> residual``.
        jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
        jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
        linearize_fn: ``(scheme, dofsl) -> (residual, operator)``, or None.

    Returns:
        A jitted ``(scheme_pytree, dofsl_init) -> (dofsl, report)``.
    """
    preconditioner = getattr(solver, "preconditioner", None)
    if isinstance(preconditioner, ScimbaPytree) and dataclasses.is_dataclass(solver):
        template = dataclasses.replace(solver, preconditioner=None)
    else:
        template, preconditioner = solver, None
    run = _jitted_solve(template, assembly_fn, jacobian_fn, jvp_fn, linearize_fn)
    return lambda scheme_pytree, dofsl_init, adjoint_init=None: run(
        scheme_pytree, dofsl_init, preconditioner, adjoint_init
    )


def _prepare_preconditioner(solver: Any, scheme: Any) -> None:
    """``preconditioner.prepare(scheme)`` when it has one, before any trace."""
    prepare = getattr(getattr(solver, "preconditioner", None), "prepare", None)
    if callable(prepare):
        prepare(scheme)


@memo
def _jitted_solve(
    template: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    jvp_fn: Any,
    linearize_fn: Any,
) -> Callable:
    """The jitted solve behind :func:`jitted_solve`, keyed on the solver's structure."""

    def run(scheme_pytree, dofsl_init, preconditioner, adjoint_init):
        solver = (
            template
            if preconditioner is None
            else dataclasses.replace(template, preconditioner=preconditioner)
        )
        return solve_with_implicit_diff(
            solver,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            scheme_pytree,
            dofsl_init,
            adjoint_init,
        )

    if scimba.get_backend() != "jax":
        return scimba.jit(run)

    @functools.partial(scimba.jit, static_argnums=0)
    def run_flat(treedef, leaves, dofsl_init, adjoint_init):
        scheme_pytree, preconditioner = scimba.tree_util.tree_unflatten(treedef, leaves)
        return run(scheme_pytree, dofsl_init, preconditioner, adjoint_init)

    def call(scheme_pytree, dofsl_init, preconditioner, adjoint_init):
        leaves, treedef = scimba.tree_util.tree_flatten((scheme_pytree, preconditioner))
        return run_flat(treedef, leaves, dofsl_init, adjoint_init)

    return call


class Factorisation:
    """A dense LU of the assembled Jacobian, so that a re-solve is a back-solve.

    Held by the caller, who alone knows whether the operator is still current.
    Dense: for a few thousand unknowns at most.

    Args:
        lu: The packed LU factors.
        pivots: Its pivot array.
        dofsl: The point the Jacobian was taken at.
    """

    def __init__(
        self, lu: scimba.xp.ndarray, pivots: scimba.xp.ndarray, dofsl: scimba.xp.ndarray
    ):
        self.lu = lu
        self.pivots = pivots
        self.dofsl = dofsl

    def solve(
        self, rhs: scimba.xp.ndarray, transpose: bool = False
    ) -> scimba.xp.ndarray:
        """One back-substitution.

        Args:
            rhs: Right-hand side, flat.
            transpose: Solve with ``J^T`` (the adjoint) instead.

        Returns:
            The solution, flat.
        """
        return scimba.scipy.linalg.lu_solve(
            (self.lu, self.pivots), rhs, trans=1 if transpose else 0
        )


def check_same_refinement(variables_list: list) -> None:
    """Refuse spaces whose meshes are not the same refinement of the domain.

    One mesh per domain, one basis per variable: bases may differ, cells may not.

    Args:
        variables_list: One space per variable.

    Raises:
        ValueError: If two spaces do not share their cell structure.
    """
    reference = variables_list[0].mesh
    for index, variables in enumerate(variables_list[1:], start=1):
        mesh = variables.mesh
        if mesh is reference:
            continue
        same = type(mesh) is type(reference) and int(mesh.n_cells_total) == int(
            reference.n_cells_total
        )
        if same and hasattr(mesh, "cells"):
            same = bool(
                np.array_equal(np.asarray(mesh.cells), np.asarray(reference.cells))
            )
        elif same:
            same = tuple(mesh.n_cells) == tuple(reference.n_cells)
        if not same:
            raise ValueError(
                f"space {index} lives on a different refinement than space 0 "
                f"({mesh.n_cells_total} cells against {reference.n_cells_total}). "
                "A multi-space scheme takes ONE mesh for the domain and one basis "
                "per variable; put every space on the same mesh (the bases, "
                "orders and out_dims may differ)."
            )


def forward_parameter_jacobian(
    fn: Callable, theta: scimba.xp.ndarray, chunk: int
) -> scimba.xp.ndarray:
    """``d fn / d theta``, ``(n_out, n_theta)``, by JVPs ``chunk`` columns at a time.

    The fallback of a scheme's ``parameter_jacobian``: exact for any residual,
    every column a pass over the whole assembly.

    Args:
        fn: ``theta -> (n_out,)``.
        theta: The point, flat.
        chunk: Columns per batch (bounds the memory).

    Returns:
        The Jacobian.
    """
    eye = scimba.xp.eye(theta.shape[0], dtype=theta.dtype)

    def column(direction):
        return scimba.jvp(fn, (theta,), (direction,))[1]

    return scimba.lax.map(column, eye, batch_size=chunk).T


#: The local parameter Jacobian costs about one pass per local test coefficient,
#: the forward one a pass per parameter: local only when the parameters
#: outnumber the local coefficients this many times. Measured: 271 parameters
#: for 27 coefficients (3D Q2 FEM), local 18x faster; 1 parameter for 32 (a 2D
#: DG mapping), local 13 % slower over the whole run.
LOCAL_JACOBIAN_MIN_RATIO = 4


def local_parameter_jacobian(
    contribution: Callable,
    theta: scimba.xp.ndarray,
    n_coeffs: int,
    entities: scimba.xp.ndarray,
    chunk: int,
) -> scimba.xp.ndarray:
    """``d/dtheta`` of local rows that are ``d/dc`` of a contribution linear in ``c``.

    A cell's (or a face's) rows are ``d/dc contribution(theta, entity, c)``,
    ``c`` the local test coefficients. Linear in ``c``, the contribution at
    the unit vector ``e_j`` IS row ``j``: one reverse pass in ``theta`` per
    row, batched, and no derivative in ``c``. The ``jacrev`` of the rows
    themselves repeats a derivative in ``c`` for every row (measured 8x slower
    on a 3D Q2 cell); a forward derivative in ``c`` of the ``jacrev`` costs
    the same as this on JAX (0.92 against 0.91 s, eager) but is one transform
    level more on torch, where ``jacfwd`` is a reverse pass: 0.88 against
    0.78 s eager, and under torch.compile an index escaped its functorch level.

    Args:
        contribution: ``(theta, entity, c) -> (m,)``, linear in ``c``.
        theta: The parameters, flat.
        n_coeffs: The length of ``c``.
        entities: The entity indices.
        chunk: Entities per batch (bounds the memory).

    Returns:
        ``(n_entities, n_coeffs, m, n_theta)``.
    """
    units = scimba.xp.eye(n_coeffs, dtype=theta.dtype)

    def one(entity):
        def row(c):
            return scimba.jacrev(lambda params: contribution(params, entity, c))(theta)

        return scimba.vmap(row)(units)

    return scimba.lax.map(one, entities, batch_size=chunk)


def blocks_and_rows(fn: Callable, *thetas: scimba.xp.ndarray) -> tuple:
    """``jacrev(fn, argnums=all)`` and ``fn``'s value, from one ``scimba.vjp``.

    Args:
        fn: ``(*thetas) -> rows`` or ``-> (rows, ...)``.
        *thetas: The inputs, arbitrary shapes.

    Returns:
        ``(blocks, primal)``: ``blocks[i][j]`` has shape
        ``output_i.shape + thetas[j].shape``.
    """
    primal, pullback = scimba.vjp(fn, *thetas)
    outputs = primal if isinstance(primal, tuple) else (primal,)

    def block_of(index):
        out = outputs[index]
        eye = scimba.xp.eye(scimba.xp.size(out)).reshape(
            (scimba.xp.size(out),) + out.shape
        )

        def one(e):
            if isinstance(primal, tuple):
                cotangent = tuple(
                    e if k == index else scimba.xp.zeros_like(o)
                    for k, o in enumerate(outputs)
                )
                return pullback(cotangent)
            return pullback(e)

        per_input = scimba.vmap(one)(eye)
        return tuple(
            b.reshape(out.shape + theta.shape) for b, theta in zip(per_input, thetas)
        )

    return tuple(block_of(i) for i in range(len(outputs))), primal


def _chunked_map(fn: Any, xs: scimba.xp.ndarray, chunk: int) -> Any:
    """``vmap(fn)(xs)`` evaluated ``chunk`` elements at a time."""
    n = int(xs.shape[0])
    if chunk <= 0 or chunk >= n:
        return scimba.vmap(fn)(xs)
    n_pad = -n % chunk
    padded = scimba.xp.concatenate([xs, scimba.xp.repeat(xs[-1:], n_pad, axis=0)])
    out = scimba.lax.map(scimba.vmap(fn), padded.reshape(-1, chunk, *xs.shape[1:]))
    return scimba.tree_util.tree_map(
        lambda a: a.reshape(n + n_pad, *a.shape[2:])[:n], out
    )


class Galerkin(ScimbaPytree):
    """Base class carrying the Newton solve shared by all Galerkin schemes.

    Args:
        pde: The physical model, with its interior and boundary weak forms.

    Raises:
        TypeError: If a bare weak form is passed instead of a model.
        NotImplementedError: If the scheme does not assemble a nonlocal condition.
    """

    #: Whether :meth:`_make_assembly_fn` wraps the residual in ``scimba.jit``.
    _JIT_ASSEMBLY: bool = False

    #: Whether this scheme assembles a ``NonlocalBoundaryWeakForm``; else refused.
    SUPPORTS_NONLOCAL_BOUNDARY: bool = False

    #: How the default :meth:`_jacobian_scheme` differentiates the residual.
    _DENSE_JACOBIAN: str = "jacfwd"

    # A model owned by a container is held in a `StaticRef`, out of the pytree.

    @property
    def pde(self) -> Any:
        """The physical model (unboxed if a container owns it).

        Returns:
            The model.
        """
        held = self.__dict__.get("_pde")
        return held.value if isinstance(held, StaticRef) else held

    @pde.setter
    def pde(self, value: Any) -> None:
        self._pde = StaticRef(value) if self.pde_owned_by_parent else value

    @property
    def pde_owned_by_parent(self) -> bool:
        """Whether a container owns this scheme's model.

        Returns:
            True when the model is held out of the pytree.
        """
        return isinstance(self.__dict__.get("_pde"), StaticRef)

    @pde_owned_by_parent.setter
    def pde_owned_by_parent(self, owned: bool) -> None:
        model = self.pde
        self._pde = StaticRef(model) if owned else model

    def __init__(self, pde: Any):
        if not hasattr(pde, "weak_forms"):
            raise TypeError(
                f"{type(self).__name__} takes a physical model, not a bare "
                f"{type(pde).__name__}. The boundary conditions live in the "
                "model now, so wrap the weak form:\n"
                "    AbstractPhysicalWeakModel.from_weak_form(weak_form, "
                "dirichlet=g)\n"
                "and drop the boundary condition from the solve() call."
            )
        self.pde = pde
        if not type(self).SUPPORTS_NONLOCAL_BOUNDARY:
            for _name, _bc in getattr(pde, "boundary_conditions", {}).items():
                if isinstance(_bc, NonlocalBoundaryWeakForm):
                    raise NotImplementedError(
                        f"{type(self).__name__} does not assemble the nonlocal "
                        f"boundary term of {type(_bc).__name__} on {_name!r}; "
                        "EllipticFEscheme does."
                    )

        # Boundary conditions that left `dim` out take the model's.
        for _bc in getattr(pde, "boundary_conditions", {}).values():
            if getattr(_bc, "dim", 0) is None:
                _bc.dim = pde.dim

    # ------------------------------------------------------------------
    # Hooks: what differs between the schemes
    # ------------------------------------------------------------------
    def _initial_dofs(self) -> scimba.xp.ndarray:
        """Default starting vector for Newton, when the caller passes none."""
        raise NotImplementedError

    def _store_dofs(self, dofsl_sol: scimba.xp.ndarray) -> None:
        """Write the converged DOFs back into the scheme's variables."""
        raise NotImplementedError

    def field(self, dofsl: Any) -> Any:
        """The solution at these DOFs, as the model's pre-computation sees it.

        The variables holding the DOFs (the Dirichlet data lifted in FEM); a
        list for a multi-space scheme. It answers ``local_evaluate``,
        ``evaluate`` and ``critical_points``.

        Args:
            dofsl: The DOFs, flat (the solver's layout) or one array per space.

        Returns:
            The field.
        """
        dofs = dofsl if isinstance(dofsl, list) else self._split_dofs(dofsl)
        dofs = self._pre_computation_dofs(list(dofs))
        fields = [with_dofs(v, d) for v, d in zip(self.variables_list, dofs)]
        return fields[0] if self.n_spaces == 1 else fields

    def _pre_computation_dofs(self, dofsl_list: list) -> list:
        """The DOFs the model's pre-computation sees: these, by default."""
        return dofsl_list

    @staticmethod
    def _jacobian_vector_product(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, v: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``J v`` at ``dofsl``: the ``jvp`` of the class's residual."""
        cls = type(scheme_pytree)
        return scimba.jvp(
            lambda d: cls._assembly_scheme_pure(scheme_pytree, d),
            (dofsl,),
            (v.reshape(dofsl.shape),),
        )[1]

    @staticmethod
    def _jacobian_scheme(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The dense ``(n, n)`` Jacobian of the residual, by ``_DENSE_JACOBIAN``."""
        cls = type(scheme_pytree)
        n = scimba.xp.size(dofsl)
        derive = getattr(scimba, cls._DENSE_JACOBIAN)
        return derive(
            lambda d: cls._assembly_scheme_pure(scheme_pytree, d.reshape(dofsl.shape))
        )(dofsl.reshape(-1)).reshape(n, n)

    # ------------------------------------------------------------------
    # Function factories, cached per class for a stable identity under jit
    # ------------------------------------------------------------------

    @classmethod
    @memo
    def _make_assembly_fn(cls) -> Callable:
        """Build the residual function."""

        def assembly_fn(sp, dofsl):
            return cls._assembly_scheme_pure(sp, dofsl)

        return scimba.jit(assembly_fn) if cls._JIT_ASSEMBLY else assembly_fn

    @classmethod
    def galerkin_level_scheme(cls, coarse_scheme: Any) -> Any:
        """The scheme a Galerkin-coarsened level carries: itself, by default.

        Args:
            coarse_scheme: The coarse scheme as built.

        Returns:
            ``coarse_scheme``; a subclass whose projected blocks already hold
            what the scheme would re-impose returns a released copy.
        """
        return coarse_scheme

    @classmethod
    @memo
    def _make_jacobian_fn(cls) -> Callable:
        """Build the assembled-Jacobian function."""

        @scimba.jit
        def jacobian_fn(sp, dofsl):
            return cls._jacobian_scheme(sp, dofsl)

        return jacobian_fn

    @classmethod
    @memo
    def _make_jvp_base_fn(cls) -> Callable:
        """Build the matrix-free Jacobian-vector product."""

        def jvp_base_fn(sp, dofsl, v):
            return cls._jacobian_vector_product(sp, dofsl, v)

        return jvp_base_fn

    @classmethod
    @memo
    def _make_element_matrices_fn(cls) -> Callable:
        """Build the jitted block assembly, for schemes that have one."""
        if not hasattr(cls, "element_matrices"):
            raise AttributeError(
                f"{cls.__name__} has no element_matrices: it cannot be "
                "linearised in blocks."
            )
        both = getattr(cls, "element_matrices_and_residual", None)

        def assemble(sp, dofsl):
            if both is not None:
                return both(sp, dofsl)
            return cls.element_matrices(sp, dofsl)

        jitted = scimba.jit(assemble)

        def element_matrices_fn(sp, dofsl):
            # Inside a trace, no nested jit: it would turn numpy indices to tracers.
            leaves = scimba.tree_util.tree_leaves((sp, dofsl))
            if any(scimba.is_tracing(leaf) for leaf in leaves):
                return assemble(sp, dofsl)
            return jitted(sp, dofsl)

        return element_matrices_fn

    @classmethod
    @memo
    def _make_linearisation_blocks_fn(cls) -> Callable:
        """The jitted blocks a block linearisation stores (factorised if possible)."""
        lin = getattr(cls, "linearisation_blocks_and_residual", None)
        if lin is None:
            return cls._make_element_matrices_fn()
        jitted = scimba.jit(lambda sp, dofsl: lin(sp, dofsl))

        def linearisation_blocks_fn(sp, dofsl):
            # Inside a trace, no nested jit: it would turn numpy indices to tracers.
            if not scimba.outside_traces() and any(
                scimba.is_tracing(leaf)
                for leaf in scimba.tree_util.tree_leaves((sp, dofsl))
            ):
                return lin(sp, dofsl)
            return jitted(sp, dofsl)

        return linearisation_blocks_fn

    @classmethod
    @memo
    def _make_linearize_fn(cls) -> Callable:
        """Build the linearisation."""

        def linearize_fn(sp, dofsl):
            return cls._linearize_scheme(sp, dofsl)

        return linearize_fn

    @staticmethod
    def _linearize_scheme(scheme_pytree: Any, dofsl: scimba.xp.ndarray):
        """The residual and the Jacobian-vector product, from one linearization."""
        cls = type(scheme_pytree)
        return scimba.linearize(
            lambda d: cls._assembly_scheme_pure(scheme_pytree, d), dofsl
        )

    # ------------------------------------------------------------------
    # Direct path: assemble once, factorise once, then back-substitute
    # ------------------------------------------------------------------
    @classmethod
    @memo
    def _make_factorise_fn(cls) -> Callable:
        """Build the jitted ``(scheme, dofsl) -> (lu, pivots)``."""

        @scimba.jit
        def factorise_fn(sp, dofsl):
            n_dofs = scimba.xp.size(dofsl)
            return scimba.scipy.linalg.lu_factor(
                cls._jacobian_scheme(sp, dofsl).reshape(n_dofs, n_dofs)
            )

        return factorise_fn

    @staticmethod
    def factorise(
        scheme_pytree: Any, dofsl_init: scimba.xp.ndarray | None = None
    ) -> "Factorisation":
        """Assemble the Jacobian and factorise it, once.

        Hand the result to the back-solve of :meth:`_make_back_solve_fn`.

        Args:
            scheme_pytree: The scheme.
            dofsl_init: Where to linearise; defaults to :meth:`_initial_dofs`.

        Returns:
            A :class:`Factorisation`.
        """
        if dofsl_init is None:
            dofsl_init = scheme_pytree._initial_dofs()
        lu, pivots = type(scheme_pytree)._make_factorise_fn()(scheme_pytree, dofsl_init)
        return Factorisation(lu, pivots, dofsl_init)

    @classmethod
    @memo
    def _make_back_solve_fn(cls) -> Callable:
        """Build the jitted residual-and-back-substitute step, memoised per class."""
        assembly_fn = cls._make_assembly_fn()

        @scimba.jit
        def back_solve(sp, dofsl, lu, pivots):
            residual = assembly_fn(sp, dofsl).reshape(-1)
            correction = scimba.scipy.linalg.lu_solve((lu, pivots), -residual)
            return (dofsl.reshape(-1) + correction).reshape(dofsl.shape)

        return back_solve

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------
    @staticmethod
    def solve_pure(
        scheme_pytree: "Galerkin",
        dofsl_init: scimba.xp.ndarray | None = None,
        matrix_free: bool = True,
        solver: AbstractNonlinearSolver | None = None,
        adjoint_init: scimba.xp.ndarray | None = None,
        **newton_kwargs: Any,
    ) -> tuple[scimba.xp.ndarray, Any]:
        """The solve without storing: ``(dofs, report)``, what a vmap can take.

        Under ``vmap``, build the mesh and variables outside; only the model inside.

        Args:
            scheme_pytree: The scheme to solve.
            dofsl_init: Starting DOFs; defaults to :meth:`_initial_dofs`.
            matrix_free: See :meth:`solve`.
            solver: See :meth:`solve`.
            adjoint_init: Start of the backward adjoint solve, or None (zero).
            **newton_kwargs: See :meth:`solve`.

        Returns:
            ``(dofsl_sol, report)``.

        Raises:
            TypeError: If ``dofsl_init`` is callable, if kwargs come with
                ``solver``, or if the gradient reaches a traced value captured by
                a closure of the model (use a ``ParametricField``).
            ValueError: If the preconditioner is linearised away from ``dofsl_init``.
            Exception: Any other error of the solve, re-raised unchanged.
        """
        if callable(dofsl_init):
            raise TypeError(
                "solve() no longer takes a boundary condition: it comes from the "
                "model the scheme was built with. Register it there instead --\n"
                "    model.add_boundary_condition('dirichlet', "
                "DirichletConstraint(g))\n"
                "and call solve(scheme, ...) without it. (A callable was passed "
                "where the initial DOFs are expected, which is what the old "
                "signature put in that position.)"
            )

        if dofsl_init is None:
            dofsl_init = scheme_pytree._initial_dofs()

        cls = type(scheme_pytree)
        assembly_fn = cls._make_assembly_fn()

        solver = default_solver_for(scheme_pytree, solver, matrix_free, newton_kwargs)

        check = getattr(solver, "linearisation_point_ok", None)
        if check is not None and not check(dofsl_init):
            raise ValueError(
                "the solver would take its operator from the preconditioner, "
                "which is linearised at another point than dofsl_init: a stale "
                "operator solves another system. Pass the preconditioner's "
                "point as dofsl_init, or operator_source='own'."
            )
        jacobian_fn = cls._make_jacobian_fn() if solver.needs_jacobian else None
        jvp_fn = cls._make_jvp_base_fn() if solver.needs_jvp else None
        linearize_fn = cls._make_linearize_fn() if solver.needs_linearize else None
        _prepare_preconditioner(solver, scheme_pytree)

        try:
            dofsl_sol, report = jitted_solve(
                solver, assembly_fn, jacobian_fn, jvp_fn, linearize_fn
            )(scheme_pytree, dofsl_init, adjoint_init)
        except Exception as exc:
            if type(exc).__name__ != "CustomVJPException":
                raise
            raise TypeError(
                "The gradient through solve_pure reached a traced value that the "
                "model captures in a closure (for instance "
                "`lambda x: a * source(x)` with `a` being differentiated): the "
                "custom VJP of the solve only differentiates what is a leaf of "
                "the scheme. Give the value to the model through a ParametricField "
                "(`ParametricField(func, params)`, `func(params, x)`), whose "
                "parameters are leaves of the pytree."
            ) from exc
        return dofsl_sol, report

    @staticmethod
    def solve_pure_batch(
        build: Callable,
        shared: Any,
        items: Any,
        dofsl_init: scimba.xp.ndarray | None = None,
        solver: AbstractNonlinearSolver | None = None,
        adjoint_init: scimba.xp.ndarray | None = None,
        matrix_free: bool = True,
        grouped: bool = False,
        stats_init: scimba.xp.ndarray | None = None,
        **newton_kwargs: Any,
    ) -> tuple[scimba.xp.ndarray, Any]:
        """A batch of solves sharing data: vmap of :meth:`solve_pure`, faster.

        ``build(shared, item)`` makes one item's scheme; one pullback through
        ``shared`` for the whole batch. Not jitted: call it inside a ``scimba.jit``.

        Args:
            build: ``(shared, item) -> scheme``, same class and DOF shape for all.
            shared: What every item reads, differentiable.
            items: What differs, stacked on a leading axis, differentiable.
            dofsl_init: ``(B, ...)`` starting DOFs; defaults to :meth:`_initial_dofs`.
            solver: See :meth:`solve`.
            adjoint_init: ``(B, ...)`` starts of the adjoint solves, or None.
            matrix_free: See :meth:`solve`.
            grouped: ``items`` is ``(group_data, member_data)``, ``(G, ...)`` and
                ``(G, B, ...)``; the preconditioner is stacked over the groups.
            stats_init: ``(B, ..., N_SOLVE_STATS)`` zeros whose cotangent is
                what each forward and adjoint solve did (``solvers.base.
                SOLVE_STATS``), or None.
            **newton_kwargs: See :meth:`solve` (refused alongside ``solver``).

        Returns:
            ``(dofsl_sol, report)`` with the leading batch axis (or axes).

        Raises:
            ValueError: If the solver takes its operator from the preconditioner.
        """
        if grouped:
            first = (
                scimba.tree_util.tree_map(lambda leaf: leaf[0], items[0]),
                scimba.tree_util.tree_map(lambda leaf: leaf[0, 0], items[1]),
            )
            batch = scimba.tree_util.tree_leaves(items[1])[0].shape[:2]
        else:
            first = scimba.tree_util.tree_map(lambda leaf: leaf[0], items)
            batch = scimba.tree_util.tree_leaves(items)[0].shape[:1]
        probe = build(shared, first)
        cls = type(probe)
        # A concrete first scheme prepares its assembly plan here, once, so
        # the batched program finds the tables cached instead of preparing
        # them inside its trace, op by op (131 small compilations on the ROM
        # thermal block when nothing else had prepared a scheme, NOTES).
        prepare = getattr(probe, "prepare", None)
        if prepare is not None and not any(
            scimba.is_tracing(leaf)
            for leaf in scimba.tree_util.tree_leaves(probe)
            if isinstance(leaf, scimba.Array)
        ):
            prepare()
        if dofsl_init is None:
            start = probe._initial_dofs()
            dofsl_init = scimba.xp.broadcast_to(start, batch + start.shape)

        solver = default_solver_for(probe, solver, matrix_free, newton_kwargs)
        if getattr(solver, "operator_source", "own") == "preconditioner":
            raise ValueError(
                "operator_source='preconditioner' reads ONE linearisation point; "
                "a batch has one per item. Use operator_source='own'."
            )

        assembly_fn = cls._make_assembly_fn()
        jacobian_fn = cls._make_jacobian_fn() if solver.needs_jacobian else None
        jvp_fn = cls._make_jvp_base_fn() if solver.needs_jvp else None
        linearize_fn = cls._make_linearize_fn() if solver.needs_linearize else None
        _prepare_preconditioner(solver, probe)
        return solve_batch_with_implicit_diff(
            solver,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            build,
            shared,
            items,
            dofsl_init,
            adjoint_init,
            grouped,
            stats_init,
        )

    @staticmethod
    def solve(
        scheme_pytree: "Galerkin",
        dofsl_init: scimba.xp.ndarray | None = None,
        matrix_free: bool = True,
        verbose: bool = False,
        return_report: bool = False,
        solver: AbstractNonlinearSolver | None = None,
        **newton_kwargs: Any,
    ) -> "Galerkin":
        """Solve the scheme by Newton-Raphson and store the result.

        Args:
            scheme_pytree: The scheme to solve.
            dofsl_init: Starting DOFs; defaults to :meth:`_initial_dofs`.
            matrix_free: Newton-Krylov (JVP only) if True, else the dense Jacobian.
            verbose: If True, print iterations, residual and Krylov count.
            return_report: If True, also return the :class:`SolveReport`.
            solver: The nonlinear strategy; exclusive with ``**newton_kwargs``.
            **newton_kwargs: Settings of the default solver; ``max_iter`` is a cap.

        Returns:
            ``scheme_pytree``, with its variables holding the solution; or
            ``(scheme_pytree, report)`` if ``return_report`` is set.

        The checks and their errors are :meth:`solve_pure`'s.
        """
        dofsl_sol, report = type(scheme_pytree).solve_pure(
            scheme_pytree,
            dofsl_init,
            matrix_free=matrix_free,
            solver=solver,
            **newton_kwargs,
        )
        if solver is None:
            solver = default_solver_for(scheme_pytree, None, matrix_free, newton_kwargs)

        if verbose and solver.needs_jvp:
            cg_solver = getattr(solver, "cg_solver", "lax")
            if cg_solver in ("lax", "bicgstab"):
                scimba.debug.print("  Krylov iters: {n}", n=report.n_linear)
            else:
                scimba.debug.print("  Krylov iters: N/A ({s} solver)", s=cg_solver)

        if verbose:
            scimba.debug.print(
                "  Newton: {n} iters, residual {r:.3e}, converged {c}",
                n=report.n_iter,
                r=report.residual,
                c=report.converged,
            )

        scheme_pytree._store_dofs(dofsl_sol)
        return (scheme_pytree, report) if return_report else scheme_pytree
