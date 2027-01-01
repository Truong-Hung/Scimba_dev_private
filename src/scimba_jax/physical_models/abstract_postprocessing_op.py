"""Post-processing operators for linear approximation spaces.

The approximation reads ``u = Op(sum_i dof_i phi_i(x))``; ``Op`` receives the
expansion as a ``ParamFunction``, as a weak form receives its trial function.
"""

from __future__ import annotations

import abc
import copy
from types import SimpleNamespace
from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    arg,
)
from scimba_jax.physical_models.abstract_field_model import AbstractFieldModel
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE
from scimba_jax.physical_models.abstract_weak_form import known_field
from scimba_jax.utils.scimba_pytree import StaticRef


class AbstractPostProcessingOp(AbstractFieldModel):
    """An operator applied to the expansion, ``u = Op(sum_i dof_i phi_i)``.

    Subclasses implement :meth:`formula`; fields are collected as a weak form's.
    The expansion reaches :meth:`formula` with the type of its space (a
    ``ParamScalarFunction`` for a scalar basis, a field or vector function
    otherwise); the result is read with the declared output type and size,
    those of the space by default.

    Args:
        dim: Physical dimension, optional.
        linear: Whether ``Op`` is affine in ``u`` (one Newton iteration).
        kills_constants: Whether ``Op(u + c) == Op(u)``; the projector then
            requires the cell mean of ``u`` to vanish.
        output_dim: Size of ``Op(u)``; the space's ``out_dim`` by default.
        output_type: ``"scalar"``, ``"field"`` or ``"vec"``, the type of
            ``Op(u)``; the space's basis type by default.

    Raises:
        ValueError: On an unknown ``output_type``.
    """

    #: Size of ``Op(u)`` when declared (``None``: the space's).
    output_dim: int | None = None
    #: Type of ``Op(u)`` when declared (``None``: the space's).
    output_type: str | None = None
    #: Whether ``Op(u)`` at a point reads ``u`` beyond that point (a cell
    #: projection): the jet engine, which reads the point only, then refuses.
    pointwise: bool = True

    #: Names of fields of the scheme's weak form the operator reads (the
    #: PDE's parameters, ``mu``): :meth:`weak_form_fields`.
    pde_fields: tuple = ()

    #: Injected transiently: the accessor, the cell projection and the
    #: scheme's weak form of :meth:`_eval_formula`.
    _current_cell_projection: Callable | None = None
    _current_weak_form: tuple | None = None
    _scimba_transient_fields = (
        "_current_pde_accessor",
        "_current_cell_projection",
        "_current_weak_form",
    )

    def __init__(
        self,
        dim: int | None = None,
        linear: bool = False,
        kills_constants: bool = False,
        output_dim: int | None = None,
        output_type: str | None = None,
    ):
        super().__init__(dim=dim)
        self.linear = bool(linear)
        self.kills_constants = bool(kills_constants)
        # Stored only when declared: an operator keeping its space's output
        # keeps its treedef.
        if output_dim is not None:
            self.output_dim = int(output_dim)
        if output_type is not None:
            if output_type not in ("scalar", "field", "vec"):
                raise ValueError(
                    f"output_type={output_type!r}: expected 'scalar', 'field' or 'vec'."
                )
            self.output_type = str(output_type)

    @abc.abstractmethod
    def formula(self, u: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """The operator, as an expression on the expansion.

        Args:
            u: The expansion ``sum_i dof_i phi_i``, as a ``ParamFunction``.

        Returns:
            The post-processed function.
        """

    def changes_output(self) -> bool:
        """Whether an output type or size is declared.

        Returns:
            True if ``output_dim`` or ``output_type`` was given.
        """
        return self.output_dim is not None or self.output_type is not None

    def output_space(self, basis: Any) -> Any:
        """What ``Op(u)`` is, for the wrapping of :func:`as_param_function`.

        Args:
            basis: The space's trial basis (``basis_type``, ``out_dim``).

        Returns:
            ``basis`` itself when nothing is declared, else an object with the
            declared ``basis_type`` and ``out_dim``.

        Raises:
            ValueError: If a size other than the space's is declared without
                a type, on a scalar space.
        """
        if not self.changes_output():
            return basis
        size = basis.out_dim if self.output_dim is None else self.output_dim
        kind = basis.basis_type if self.output_type is None else self.output_type
        if kind == "scalar" and size != 1:
            raise ValueError(
                f"{type(self).__name__} declares output_dim={size} on a "
                f"'{basis.basis_type}' space: declare output_type ('field' or "
                "'vec') as well."
            )
        return SimpleNamespace(basis_type=kind, out_dim=int(size))

    def weak_form_fields(self) -> dict:
        """The :attr:`pde_fields` of the scheme's weak form, as its ParamFunctions.

        The weak form's own ``get_fields``, read through the scheme's accessor:
        the same functions, of signature ``(pytree, x, u)`` on the scheme,
        that the form's terms receive (one source: no copy in the operator).

        Returns:
            ``{name: ParamFunction}`` for each name of :attr:`pde_fields`.

        Raises:
            RuntimeError: If no weak form was given (the operator is evaluated
                outside the CG-FEM assembly: the variables' evaluation and
                projector carry no PDE).
            KeyError: If the weak form has no such field.
        """
        if self._current_weak_form is None:
            raise RuntimeError(
                f"{type(self).__name__} reads {self.pde_fields} from the "
                "scheme's weak form, which only the CG-FEM assembly gives: "
                "Op(u_h) cannot be evaluated or projected by the variables alone."
            )
        form, accessor = self._current_weak_form
        fields = form.get_fields(pde_accessor=accessor)
        missing = [name for name in self.pde_fields if name not in fields]
        if missing:
            raise KeyError(
                f"the weak form {type(form).__name__} has no field {missing} "
                f"(its fields: {sorted(fields)}); a coefficient read by an "
                "operator must be a field of the form (a callable or a space)."
            )
        return {name: fields[name] for name in self.pde_fields}

    def _eval_formula(
        self,
        u: PARAM_FUNC_TYPE,
        pde_accessor: Callable | None = None,
        cell_projection: Callable | None = None,
        weak_form: tuple | None = None,
    ) -> PARAM_FUNC_TYPE:
        """Evaluate :meth:`formula`, injecting the accessor its fields need.

        Args:
            u: The expansion, as a ``ParamFunction``.
            pde_accessor: ``outer_pytree -> op``.
            cell_projection: ``ParamFunction -> ParamFunction``, the L2
                projection on the space in the current cell; given by the
                assembly and the evaluation when the operator is not
                :attr:`pointwise`.
            weak_form: ``(form, accessor)``, the scheme's weak form (live, in
                the trace) and ``outer_pytree -> form``; injected only when
                the operator declares :attr:`pde_fields`.

        Returns:
            ``Op(u)``.
        """
        injected = {}
        if cell_projection is not None:
            injected["_current_cell_projection"] = cell_projection
        if weak_form is not None and self.pde_fields:
            injected["_current_weak_form"] = weak_form
        if not injected:
            return self._with_accessor(lambda op: op.formula(u), pde_accessor)

        def run(op):
            op = copy.copy(op)
            for name, value in injected.items():
                object.__setattr__(op, name, value)
            return op.formula(u)

        return self._with_accessor(run, pde_accessor)


def apply_post_processing(
    op: AbstractPostProcessingOp,
    basis: Any,
    space_dim: int,
    expansion: Callable,
    pde_accessor: Callable,
    cell_projection: Callable | None = None,
    weak_form: tuple | None = None,
) -> tuple[Callable, PARAM_FUNC_TYPE]:
    """``Op(u)`` as a ``(pytree, x) -> values`` evaluation, and ``u`` itself.

    The single entry of the assembly (FEM, DG, jets) and of the evaluation:
    the expansion is typed by its space, the result is what :meth:`formula`
    returns, read as an array.

    Args:
        op: The operator.
        basis: The space's trial basis.
        space_dim: Dimension of the mesh.
        expansion: ``(pytree, x) -> sum_i dof_i phi_i(x)``.
        pde_accessor: ``outer_pytree -> op``.
        cell_projection: See :meth:`AbstractPostProcessingOp._eval_formula`.
        weak_form: See :meth:`AbstractPostProcessingOp._eval_formula`.

    Returns:
        ``(fn, u)``: the evaluation of ``Op(u)``, and the typed expansion.
    """
    # Lazy: galerkin imports the physical models.
    from scimba_jax.linear_approximation.galerkin.galerkin import as_param_function

    u = as_param_function(basis, space_dim, expansion)
    op_fn = op._eval_formula(u, pde_accessor, cell_projection, weak_form)
    return (lambda pytree, x: scimba.xp.atleast_1d(op_fn(pytree, x))), u


def wrap_post_processed(
    op: AbstractPostProcessingOp,
    basis: Any,
    space_dim: int,
    fn: Callable,
    frozen: Callable,
    raw: PARAM_FUNC_TYPE,
) -> PARAM_FUNC_TYPE:
    """``Op(u)`` as the ParamFunction a weak form receives.

    Typed by :meth:`AbstractPostProcessingOp.output_space`; ``.raw`` is the
    expansion ``u`` before the operator (a boundary term or a closure written
    on ``u_h``).

    Args:
        op: The operator.
        basis: The space's trial basis.
        space_dim: Dimension of the mesh.
        fn: ``(pytree, x) -> Op(u)(x)``.
        frozen: The same with the DOFs' gradient stopped.
        raw: The expansion, as a ParamFunction.

    Returns:
        The typed ``Op(u)``, with ``freeze("dofsl")`` and ``.raw``.
    """
    from scimba_jax.linear_approximation.galerkin.galerkin import as_param_function

    result = as_param_function(op.output_space(basis), space_dim, fn)
    result._register_frozen_variant("dofsl", frozen)
    result.raw = raw
    return result


class FeatureOp(AbstractPostProcessingOp):
    """``Op(u) = u + M(G(u, x))`` (``identity=True``) or ``M(G(u, x))``.

    ``G`` builds features of the expansion in the ``ParamFunction`` algebra
    (``u``, ``u.gradient("x")``, ``x``, a residual); ``M`` is applied at the
    point to the feature vector: an ``ApproximationSpace`` (a field of the
    operator, behind the ``trainable`` door, differentiated through the solve)
    or a plain callable ``z -> value`` (fixed). Without ``M`` the operator is
    ``G`` itself (``u + G`` with the identity).

    Typical uses: a change of representation (``psi -> B = curl psi``,
    ``identity=False`` and ``output_dim``/``output_type`` declared), an
    enrichment ``u_h + N(x)``, a closure ``u_h + tau R(u_h)``.

    The weak form is the equation of the UNKNOWN, tested by the unknown's
    basis: its terms are written with ``Op(u_h)`` and must return the test
    function's size (``B . curl v`` for a scalar ``psi``; the assembly refuses
    a form returning ``B``'s size). The expansion before the operator is
    ``u.raw`` in the form (a boundary term on ``u_h``). FEM Dirichlet data are
    imposed on the expansion (``Op^-1(g)``), DG data on ``Op(u_h)``.

    With ``orthogonal=True`` the correction loses its L2 projection on the
    space, cell by cell (``c - P_K c``): it only adds what the space cannot
    hold, which makes an enrichment identifiable. The projection reads the
    correction over the whole cell, so the jet engine is not used and the
    mesh must not need unit-cell coordinates.

    With ``pde_fields=("kappa", ...)`` the features also receive those fields
    of the scheme's weak form, ``features(u, x, kappa=...)``, as the
    ParamFunctions the form's terms read (the PDE's parameters: a batch of
    schemes stacked by ``create_batch`` and vmapped gives each member its
    own). CG-FEM assembly only: the DG schemes refuse such an operator, and
    the variables' own evaluation and projector (no PDE there) raise.

    Args:
        features: ``(u, x) -> ParamFunction``, ``u`` the expansion and ``x``
            the point as a ``ParamVecFunction``; ``(u, x, **pde_fields)``
            with ``pde_fields``.
        model: ``M``, an ``AbstractApproxSpace`` or a callable of the features;
            ``None`` for ``G`` alone.
        identity: Add the expansion: ``Op(u) = u + correction``.
        orthogonal: Remove from the correction its cell-wise L2 projection on
            the space (requires ``identity``-compatible sizes).
        dim: Physical dimension.
        linear: Whether ``Op`` is affine in ``u``.
        kills_constants: Whether ``Op(u + c) == Op(u)``.
        output_dim: Size of ``Op(u)``, if not the space's.
        output_type: Type of ``Op(u)``, if not the space's.
        pde_fields: Names of fields of the scheme's weak form passed to
            ``features`` by keyword.

    Raises:
        ValueError: If ``identity`` or ``orthogonal`` comes with a declared
            output.
    """

    def __init__(
        self,
        features: Callable,
        model: Any = None,
        identity: bool = True,
        orthogonal: bool = False,
        dim: int | None = None,
        linear: bool = False,
        kills_constants: bool = False,
        output_dim: int | None = None,
        output_type: str | None = None,
        pde_fields: tuple = (),
    ):
        super().__init__(
            dim=dim,
            linear=linear,
            kills_constants=kills_constants,
            output_dim=output_dim,
            output_type=output_type,
        )
        if identity and (output_dim is not None or output_type is not None):
            raise ValueError(
                "identity=True adds the expansion to the correction: the output "
                "is the space's, declare no output_dim/output_type."
            )
        if orthogonal and (output_dim is not None or output_type is not None):
            raise ValueError(
                "orthogonal=True projects the correction on the space: it must "
                "have the space's type and size."
            )
        self.identity = bool(identity)
        self.orthogonal = bool(orthogonal)
        self.pointwise = not self.orthogonal
        # Stored only when declared: the default keeps its treedef.
        if pde_fields:
            if isinstance(pde_fields, str):
                pde_fields = (pde_fields,)
            self.pde_fields = tuple(str(name) for name in pde_fields)
        self._features = features
        # A space is a field (collected, differentiated); a callable is code.
        if isinstance(model, AbstractApproxSpace):
            self.model = model
            self._model_fn = None
        else:
            self._model_fn = model

    def correction(self, u: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``M(G(u, x))``, or ``G(u, x)`` without a model.

        Args:
            u: The expansion.

        Returns:
            The correction, as a ParamFunction.
        """
        if self.pde_fields:
            features = self._features(u, arg(u, "x"), **self.weak_form_fields())
        else:
            features = self._features(u, arg(u, "x"))
        if "model" in vars(self):
            return self.get_fields()["model"] << features
        if self._model_fn is not None:
            return self._model_fn << features
        return features

    def formula(self, u: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``u + c`` or ``c``, ``c`` the correction (orthogonalised if asked).

        Args:
            u: The expansion.

        Returns:
            ``Op(u)``.

        Raises:
            RuntimeError: If ``orthogonal`` and no cell projection was given.
        """
        c = self.correction(u)
        if self.orthogonal:
            project = self._current_cell_projection
            if project is None:
                raise RuntimeError(
                    "FeatureOp(orthogonal=True) needs the cell projection: it "
                    "is given by the assembly and the variables' evaluation."
                )
            c = c - project(c)
        return u + c if self.identity else c


class ClosureOp(AbstractPostProcessingOp):
    """``Op(u) = u + g``, ``g = sum_k gamma_k psi_k`` a known field on a space ``W``.

    The representation of a global closure (``ClosedScheme`` writes
    ``gamma = mask * G(alpha)`` before each assembly); alone, an enrichment by
    a fixed field. ``W`` is an FE space on the solved space's mesh (a higher
    degree), read in the current cell by :func:`known_field`. ``W`` is held
    out of the pytree; ``gamma`` is a child (a new ``gamma`` recompiles
    nothing).

    Args:
        space: ``W``, a ``VariablesFE`` on the same mesh.
        gamma: The DOFs of ``g``, shaped like ``space.dofsl``; zeros by default.

    Raises:
        ValueError: If ``gamma`` is not shaped like ``space.dofsl``.
    """

    def __init__(self, space: Any, gamma: Any = None):
        super().__init__(dim=int(space.mesh.dim), linear=True)
        self._space = StaticRef(space)
        if gamma is None:
            gamma = scimba.xp.zeros(space.dofsl.shape, space.dofsl.dtype)
        gamma = scimba.xp.asarray(gamma)
        if tuple(gamma.shape) != tuple(space.dofsl.shape):
            raise ValueError(
                f"gamma has shape {tuple(gamma.shape)}, the DOFs of W "
                f"{tuple(space.dofsl.shape)}."
            )
        self.gamma = gamma

    @property
    def space(self) -> Any:
        """``W``, the space of ``g``."""
        return self._space.value

    def closure_field(self) -> PARAM_FUNC_TYPE:
        """``g``, as the ParamFunction read in the current cell.

        Returns:
            ``sum_k gamma_k psi_k``.
        """
        return known_field(self.space, self.gamma, self.dim)

    def formula(self, u: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``u + g``.

        Args:
            u: The expansion.

        Returns:
            ``Op(u)``.
        """
        return u + self.closure_field()
