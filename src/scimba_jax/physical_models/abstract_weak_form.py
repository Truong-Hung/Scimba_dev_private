"""Module defining classes for elliptic PDEs and their weak forms."""

import contextlib
import copy
from typing import Any, Callable, Iterator, NamedTuple

import scimba
from scimba_jax.physical_models.abstract_field_model import AbstractFieldModel
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class CellContext(NamedTuple):
    """The volume cell a weak form is being evaluated in, set by the assembly.

    Args:
        cell_idx: The cell index (traced under the assembly's ``vmap``).
        x_hat: Unit-cell coordinate of the quadrature point, or ``None``.
        mesh: The mesh the cell belongs to; its ``cell_regions`` name the regions.
    """

    cell_idx: Any
    x_hat: Any
    mesh: Any = None


# A context variable so that a wrapped inner form sees it too (see NOTES.md).
_CELL_CONTEXT = scimba.context_var("scimba_cell_context", default=None)


@contextlib.contextmanager
def _cell_context(context: CellContext | None) -> Iterator[None]:
    """Make ``context`` current, unless it is ``None`` (keeps the current one)."""
    token = None if context is None else _CELL_CONTEXT.set(context)
    try:
        yield
    finally:
        if token is not None:
            _CELL_CONTEXT.reset(token)


# The model's pre_computation_without_diff values for the assembly in progress.
_PRE_COMPUTED = scimba.context_var("scimba_pre_computed", default=None)


@contextlib.contextmanager
def pre_computed_values(values: dict | None) -> Iterator[None]:
    """Make ``values`` the pre-computed values of the forms, unless ``None``.

    Args:
        values: The model's ``pre_computation_without_diff`` output, or ``None``.

    Yields:
        None: the block runs with the values readable by
        :meth:`AbstractWeakForm.pre_computed`.
    """
    token = None if values is None else _PRE_COMPUTED.set(values)
    try:
        yield
    finally:
        if token is not None:
            _PRE_COMPUTED.reset(token)


class TablePoint(NamedTuple):
    """The basis tables at the quadrature point a fast assembly is reading.

    Read by :meth:`AbstractWeakForm.known_field` for a field on the same space.

    Args:
        basis_structure: ``tree_structure`` of the scheme's trial basis.
        table: Reference values and gradients of the basis at this point,
            ``(1 + dim, nb_basis)``.
        maps: The cell's gradient map at this point, ``(dim, dim)``, or
            ``None`` when it is the reference one.
    """

    basis_structure: Any
    table: Any
    maps: Any = None


_TABLE_POINT = scimba.context_var("scimba_table_point", default=None)
#: The physical point of the current tables when the assembly's probes are the
#: plain-autodiff ones (``jet_probe.relaxed_probes``), else None.
_TABLE_X_Q = scimba.context_var("scimba_table_x_q", default=None)


@contextlib.contextmanager
def table_point(points: tuple | None, x_q: Any = None) -> Iterator[None]:
    """Make ``points`` the tables :meth:`AbstractWeakForm.known_field` reads.

    Args:
        points: One :class:`TablePoint` per space of the assembly, at the point
            being evaluated, or ``None``.
        x_q: The point itself when the assembly's probes are the plain ones
            (``jet_probe.affine_probe``): a known field read off the tables is
            then one too. None: the custom-rule probe.

    Yields:
        None: the block runs with the points current.
    """
    token = _TABLE_POINT.set(points)
    token_x = _TABLE_X_Q.set(x_q)
    try:
        yield
    finally:
        _TABLE_X_Q.reset(token_x)
        _TABLE_POINT.reset(token)


#: ``{id(dofsl): (value, slope, x_q)}``: known fields' jets at the point being
#: evaluated, computed by a sum-factorised assembly for all points at once.
_KNOWN_JETS = scimba.context_var("scimba_known_jets", default=None)
#: A list the known fields read are appended to (``record_known_fields``).
_KNOWN_RECORD = scimba.context_var("scimba_known_record", default=None)


@contextlib.contextmanager
def known_jets(jets: dict | None) -> Iterator[None]:
    """Make ``jets`` what :meth:`AbstractWeakForm.known_field` reads.

    Args:
        jets: ``{id(dofsl): (value, slope, x_q)}`` at the current point.

    Yields:
        None: the block runs with the jets current.
    """
    token = _KNOWN_JETS.set(jets)
    try:
        yield
    finally:
        _KNOWN_JETS.reset(token)


@contextlib.contextmanager
def record_known_fields() -> Iterator[list]:
    """Record the ``(variables, dofsl)`` every ``known_field`` call reads.

    Yields:
        list: the pairs, filled while the block runs.
    """
    record: list = []
    token = _KNOWN_RECORD.set(record)
    try:
        yield record
    finally:
        _KNOWN_RECORD.reset(token)


_KNOWN_FIELDS_AS_ZEROS = scimba.context_var("_KNOWN_FIELDS_AS_ZEROS", default=False)


@contextlib.contextmanager
def known_fields_as_zeros() -> Iterator[None]:
    """Make :meth:`AbstractWeakForm.known_field` return zero fields, cheaply.

    For an abstract trace that only asks how a form treats its unknown.

    Yields:
        None: the block runs with known fields read as zeros.
    """
    token = _KNOWN_FIELDS_AS_ZEROS.set(True)
    try:
        yield
    finally:
        _KNOWN_FIELDS_AS_ZEROS.reset(token)


class GlobalSpace:
    """The global DOF vector of a multi-patch space, as a known field's space.

    A weak form reads a known field given in a container's global numbering
    with ``known_field(container.known_space, g)``. The container's patch
    assembly makes each patch's DOFs ``E_p g`` current
    (:func:`patch_fields`), so the field is read in the cell like one on a
    single space. A static value: equal when the numbering is.

    Args:
        n_global: Number of global nodes.
        out_dim: Components per node.
        basis_type: ``"scalar"``, ``"field"`` or ``"vec"``, as the patch bases.
        key: Anything hashable that tells two numberings of equal size apart.
    """

    def __init__(self, n_global: int, out_dim: int, basis_type: str, key: Any = None):
        self.n_global = int(n_global)
        self.out_dim = int(out_dim)
        self.basis_type = basis_type
        self.key = key

    @property
    def trial_basis(self) -> "GlobalSpace":
        """What :func:`as_param_function` reads (``basis_type``, ``out_dim``)."""
        return self

    def _eq_key(self) -> tuple:
        return (self.n_global, self.out_dim, self.basis_type, self.key)

    def __eq__(self, other: object) -> bool:  # noqa: D105
        if not isinstance(other, GlobalSpace):
            return NotImplemented
        return self._eq_key() == other._eq_key()

    def __hash__(self) -> int:  # noqa: D105
        return hash(self._eq_key())


class PatchFields(NamedTuple):
    """The patch a container is assembling, for known fields on its global space.

    Args:
        space: The :class:`GlobalSpace` it answers for; ``None`` for any (a
            fast-assembly probe on one patch).
        variables: The patch's space.
        localise: ``g -> E_p g``, the patch's DOFs of a global vector
            (memoised per array, so a sum-factorised assembly finds the same
            object again).
    """

    space: Any
    variables: Any
    localise: Callable


_PATCH_FIELDS = scimba.context_var("scimba_patch_fields", default=None)


@contextlib.contextmanager
def patch_fields(space: Any, variables: Any, localise: Callable) -> Iterator[None]:
    """Make a patch current for known fields given on ``space`` (global DOFs).

    Args:
        space: The :class:`GlobalSpace`, or ``None`` for any.
        variables: The patch's space.
        localise: ``g -> E_p g``.

    Yields:
        None: the block runs with the patch current.
    """
    memo: dict = {}

    def cached(dofsl: Any) -> Any:
        hit = memo.get(id(dofsl))
        if hit is None:
            # the array is kept: its id is not reused while the entry lives
            hit = memo[id(dofsl)] = (dofsl, localise(dofsl))
        return hit[1]

    token = _PATCH_FIELDS.set(PatchFields(space, variables, cached))
    try:
        yield
    finally:
        _PATCH_FIELDS.reset(token)


def _on_current_patch(space: GlobalSpace, dofsl: Any) -> tuple | None:
    """``(patch variables, E_p dofsl)``; None outside a patch assembly."""
    current = _PATCH_FIELDS.get()
    if current is None:
        return None
    if current.space is not None and current.space != space:
        raise RuntimeError(
            "known_field: a field on another container's global space is read "
            "inside this container's patch assembly"
        )
    return current.variables, current.localise(dofsl)


def current_cell_context() -> CellContext | None:
    """The cell being assembled, or ``None`` outside a volume assembly.

    Returns:
        The current :class:`CellContext`, or ``None``.
    """
    record = _CONTEXT_RECORD.get()
    if record is not None:
        record.append(True)
    return _CELL_CONTEXT.get()


_CONTEXT_RECORD = scimba.context_var("_CONTEXT_RECORD", default=None)


@contextlib.contextmanager
def record_cell_context_reads() -> Iterator[list]:
    """Record whether anything reads :func:`current_cell_context` in the block.

    A form that reads neither the cell, nor its region, nor a known field is
    the same function of the point on every patch (the stable plans' probe
    of a container, ``sum_factorisation._shared_kept``).

    Yields:
        list: one entry per read, filled while the block runs.
    """
    record: list = []
    token = _CONTEXT_RECORD.set(record)
    try:
        yield record
    finally:
        _CONTEXT_RECORD.reset(token)


def evaluate_in_cell(context: CellContext | None, fn: Callable, *args: Any) -> Any:
    """``fn(*args)`` with ``context`` as the current cell (one side of a face).

    Args:
        context: The cell of the side, or ``None`` (keeps the current one).
        fn: What to evaluate.
        *args: Its arguments.

    Returns:
        ``fn(*args)``.
    """
    with _cell_context(context):
        return fn(*args)


def check_form_against_test(form_value: PARAM_FUNC_TYPE, u: Any, v: Any) -> Any:
    """``form_value`` refusing a size other than the test function's.

    A form written on ``Op(u_h)`` whose output follows ``Op(u_h)`` instead of
    the test function (``B * v`` with ``B = curl psi`` and ``v`` scalar)
    would be read component by component; the check runs on the shapes, at
    trace time, and only when a trial function is post-processed.

    Args:
        form_value: What ``bilinear_form(u, v)`` returned.
        u: The trial function(s) given to the form.
        v: The test function(s) given to the form.

    Returns:
        ``form_value``, or a copy that checks its output size.
    """
    trials = u if isinstance(u, tuple) else (u,)
    if not any(hasattr(t, "raw") for t in trials) or not callable(form_value):
        return form_value
    tests = v if isinstance(v, tuple) else (v,)
    expected = sum(int(getattr(t, "size", 1)) for t in tests)
    sizes = [int(getattr(t, "size", 1)) for t in trials]
    inner = form_value.fn

    def checked(*args):
        out = inner(*args)
        size = int(scimba.xp.size(out))
        if size != expected:
            raise ValueError(
                f"the bilinear form returns {size} values per point, the test "
                f"function has {expected}; the post-processed trial function "
                f"Op(u_h) has {sizes}. A form on Op(u_h) is the equation of "
                "the unknown, tested by its basis: write its terms so that "
                "they return the test function's size (e.g. B . curl v, not "
                "B * v), and read the raw expansion as u.raw."
            )
        return out

    out = copy.copy(form_value)
    out.fn = checked
    return out


def region_lookup(values: dict[str, Any], default: Any, caller: str) -> Any:
    """The value of the current cell's region.

    Args:
        values: ``{region name: value}``.
        default: The value in the cells of no listed region.
        caller: Who asks, for the error messages.

    Returns:
        The value at the current cell, same shape as the values.

    Raises:
        RuntimeError: Outside an assembly that knows its cell.
        KeyError: If a name is not a region of the mesh.
    """
    context = current_cell_context()
    if context is None or context.mesh is None:
        raise RuntimeError(
            f"{caller} is only defined inside an assembly that knows the cell of "
            "each quadrature point (a volume term, or a DG face side); this term "
            "is evaluated somewhere else (a boundary condition, a point "
            "evaluation...)"
        )
    mesh_names, label = context.mesh.cell_regions()
    unknown = sorted(set(values) - set(mesh_names))
    if unknown:
        raise KeyError(
            f"{caller}: no region {unknown} on the mesh; its regions are "
            f"{list(mesh_names)} (see mesh.label_cells)"
        )
    table = scimba.xp.stack(
        [scimba.xp.asarray(default)]
        + [scimba.xp.asarray(values.get(name, default)) for name in mesh_names]
    )
    return table[scimba.xp.asarray(label)[context.cell_idx]]


def _read_off_tables(
    variables: Any, dofsl: Any, cell_idx: Any, point: TablePoint, x_q: Any = None
) -> Any:
    """A known field as a jet probe read off the fast assembly's tables, or None."""
    import scimba
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _nodal_contract,
    )
    from scimba_jax.linear_approximation.galerkin.jet_probe import (
        probe_param_function,
    )

    basis = getattr(variables, "trial_basis", None)
    if basis is None or not _nodal_contract(variables):
        return None
    if scimba.tree_util.tree_structure(basis) != point.basis_structure:
        return None
    theta = dofsl[variables.connectivity[cell_idx]]  # (nb, n_comp)
    value = point.table[0] @ theta
    grads = point.table[1:] @ theta  # (dim, n_comp)
    if point.maps is not None:
        grads = point.maps @ grads
    return probe_param_function(basis, grads.shape[0], value, grads.T, x_q=x_q)


class RegionValue(ScimbaPytree):
    """A coefficient given per region, as a weak-form field.

    Called as ``A(x)``; the value is that of the region of the cell being
    assembled (``x`` is unused). The values are pytree children.

    Args:
        values: ``{region name: value}``, all of one shape.
        default: The value in the cells of no listed region.
    """

    def __init__(self, values: dict[str, Any], default: Any = 0.0):
        self.values = {name: scimba.xp.asarray(v) for name, v in values.items()}
        self.default = scimba.xp.asarray(default)

    def __call__(self, x: Any) -> Any:  # noqa: D102
        return region_lookup(self.values, self.default, "RegionValue")

    def value_shape(self) -> tuple[int, ...]:
        """Shape of the value, known without a cell.

        Returns:
            The shape of ``default``.
        """
        return tuple(self.default.shape)


class KnownSource(ScimbaPytree):
    """A field attribute of a weak form given as a known FE field: DOFs of a space.

    Set as a form's field (``form.f = KnownSource(space, dofsl)``): its
    ``get_fields`` reads it with :func:`known_field` during the assembly,
    off the basis tables the scheme stores at its quadrature points (a
    container's :class:`GlobalSpace`: on each patch ``E_p dofsl``). A source
    that lives on the scheme's own space is then never evaluated at points
    (no location, no callable): the Poisson source of a density
    reconstructed on the same splines.

    Args:
        space: The FE space of ``dofsl`` (static), e.g.
            ``container.known_space``.
        dofsl: The DOFs (a child: new values, no new compilation).
    """

    space: Any = None  #: a plain object: aux_data, compared by value
    dofsl: Any = None

    def __init__(self, space: Any, dofsl: Any):
        self.space = space
        self.dofsl = dofsl


def known_field(variables: Any, dofsl: Any, dim: int) -> PARAM_FUNC_TYPE:
    """Wrap an already-known DOF array of ``variables`` as a function of ``x``.

    Read in the current cell; without a cell context it falls back to point
    location, ``O(n_cells)`` per point. On a container's
    :class:`GlobalSpace`, ``dofsl`` is the global vector and the field is
    read on the patch being assembled (``E_p dofsl``, :func:`patch_fields`).

    Shared by :meth:`AbstractWeakForm.known_field` and the closure operator
    (``ClosureOp``), which reads a known field without a form.

    Args:
        variables: The FE space ``dofsl`` lives on.
        dofsl: A concrete, already-solved DOF array of that space.
        dim: Dimension of the mesh the field is read on.

    Returns:
        A ParamScalar/Field/VecFunction evaluating the field at ``x``.

    Raises:
        RuntimeError: If ``variables`` is a container's ``GlobalSpace`` and
            the field is read outside any patch assembly (no current
            ``E_p g``), unless ``_KNOWN_FIELDS_AS_ZEROS`` is set.
    """
    from scimba_jax.linear_approximation.galerkin.galerkin import (
        as_param_function,
    )
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    if isinstance(variables, GlobalSpace):
        on_patch = _on_current_patch(variables, dofsl)
        if on_patch is None:
            if not _KNOWN_FIELDS_AS_ZEROS.get():
                raise RuntimeError(
                    "known_field on a container's global DOFs is read on "
                    "its patches: evaluate the form through the container "
                    "(its residual or blocks), which makes each patch's "
                    "E_p g current"
                )
            size = variables.out_dim
            return as_param_function(
                variables,
                dim,
                lambda _scheme_pytree, x: scimba.xp.zeros(size, x.dtype),
            )
        variables, dofsl = on_patch

    if _KNOWN_FIELDS_AS_ZEROS.get():
        size = dofsl.shape[-1]
        return as_param_function(
            variables.trial_basis,
            dim,
            lambda _scheme_pytree, x: scimba.xp.zeros(size, x.dtype),
        )

    record = _KNOWN_RECORD.get()
    if record is not None:
        record.append((variables, dofsl))
    jets = _KNOWN_JETS.get()
    if jets is not None and id(dofsl) in jets:
        # read off a sum-factorised assembly's jets (tensor_assembly.py)
        from scimba_jax.linear_approximation.galerkin.jet_probe import (
            probe_param_function,
        )

        value, slope, x_q = jets[id(dofsl)]
        return probe_param_function(variables.trial_basis, dim, value, slope, x_q=x_q)

    cell_context = current_cell_context()

    points = _TABLE_POINT.get()
    if cell_context is not None and points is not None:
        x_q = _TABLE_X_Q.get()
        for point in points:
            read = _read_off_tables(variables, dofsl, cell_context.cell_idx, point, x_q)
            if read is not None:
                return read

    # The space's own expansion: a vector element (RT, Nedelec) applies its
    # orientation signs, which the nodal one of VariablesFE would drop.
    space = (
        type(variables) if hasattr(variables, "local_expansion_pure") else VariablesFE
    )
    if cell_context is not None:
        cell_idx, x_hat = cell_context.cell_idx, cell_context.x_hat

        def fn(_scheme_pytree, x):
            return space.local_expansion_pure(variables, dofsl, cell_idx, x, x_hat)

    else:

        def fn(_scheme_pytree, x):
            return space._classical_local_evaluate_pure(variables, dofsl, x)

    return as_param_function(variables.trial_basis, dim, fn)


class AbstractWeakForm(AbstractFieldModel):
    """Base class for variational PDE forms used by CG-FEM and DG.

    Subclasses implement ``bilinear_form(u, v)`` and ``linear_form(v)`` with
    ``ParamFunction`` expressions; the scheme chooses quadrature and traversal.

    A time scheme pairs ``d_t u`` with ``v`` through ``mass_form(u, v)`` when
    the form defines one (a weighted measure: ``R u v`` in toroidal
    coordinates), and through the L2 pairing ``u v`` when it is None.
    """

    #: ``(u, v) -> ParamFunction``, the pairing of ``d_t u`` with ``v``, or None.
    mass_form = None

    #: ``False`` when the form's Jacobian is known not to be symmetric
    #: (advection, a diffusion that depends on the unknown): the default
    #: Newton-Krylov then uses GMRES instead of CG. ``None``: not declared.
    jacobian_symmetric = None

    # Fields the form reads but does not solve for

    def known_field(self, variables: Any, dofsl: Any) -> PARAM_FUNC_TYPE:
        """Wrap an already-known DOF array of ``variables`` as a function of ``x``.

        See :func:`known_field`.

        Args:
            variables: The FE space ``dofsl`` lives on.
            dofsl: A concrete, already-solved DOF array of that space.

        Returns:
            A ParamScalar/Field/VecFunction evaluating the field at ``x``.
        """
        return known_field(variables, dofsl, self.dim)

    def pre_computed(self, name: str) -> Any:
        """A value the model pre-computed from the whole solution (e.g. ``max psi``).

        Args:
            name: A key of the dict the model returned.

        Returns:
            The value.

        Raises:
            RuntimeError: Outside an assembly that pre-computed.
        """
        values = _PRE_COMPUTED.get()
        if values is None:
            raise RuntimeError(
                f"{type(self).__name__}.pre_computed({name!r}): no pre-computed "
                "values here. The model must define pre_computation_without_diff, "
                "and the scheme must call it (EllipticFEscheme does)."
            )
        return values[name]

    def per_region(self, values: dict[str, Any], default: Any = 0.0) -> Any:
        """A value per region, read at the cell being assembled.

        ``nu = self.per_region({"iron": 1 / 1000, "magnet": 1 / 1.01}, 1.0)``.

        Args:
            values: ``{region name: value}``; the names are those of
                ``mesh.label_cells``.
            default: The value in the cells of no listed region.

        Returns:
            The value at the current cell, same shape as the values.
        """
        return region_lookup(values, default, "per_region")

    def in_region(self, name: str) -> Any:
        """1 in the cells of region ``name``, 0 elsewhere.

        Args:
            name: The region name, as given to ``mesh.label_cells``.

        Returns:
            ``1.0`` or ``0.0`` at the current cell.
        """
        return region_lookup({name: 1.0}, 0.0, "in_region")

    # Internal wrappers called by the assemblers; they inject the pde_accessor.

    def _eval_bilinear_form(
        self,
        u: PARAM_FUNC_TYPE,
        v: PARAM_FUNC_TYPE,
        pde_accessor: Callable | None = None,
        cell_context: tuple | None = None,
    ) -> PARAM_FUNC_TYPE:
        """Wrapper around bilinear_form that injects pde_accessor."""
        with _cell_context(cell_context):
            return check_form_against_test(
                self._with_accessor(
                    lambda form: form.bilinear_form(u, v), pde_accessor
                ),
                u,
                v,
            )

    def _eval_linear_form(
        self,
        v: PARAM_FUNC_TYPE,
        pde_accessor: Callable | None = None,
        cell_context: tuple | None = None,
    ) -> PARAM_FUNC_TYPE:
        """Wrapper around linear_form that injects pde_accessor."""
        with _cell_context(cell_context):
            return self._with_accessor(lambda form: form.linear_form(v), pde_accessor)
