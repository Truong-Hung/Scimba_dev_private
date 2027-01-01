"""General (local) basis functions, shared interface for FEM/DG elements."""

from abc import abstractmethod
from typing import Any, Callable, Union

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic


class GeneralBasis(ScimbaPytree):
    """Abstract base class for general basis functions.

    Args:
        nb_basis: Number of shape functions per cell.
        out_dim: Output dimension of one shape function.
        mesh: The mesh the basis lives on, or ``None`` for a pure
            reference-element basis.
        basis_type: Output layout, one of ``"vec"``, ``"scalar"``,
            ``"field"``.
        dof_layout: How the local DOFs split between shared entities and
            the cell interior; ``None`` when the count is inferable.

    Raises:
        ValueError: If ``dof_layout`` describes a different DOF count than
            ``nb_basis`` for the mesh dimension.
    """

    nb_basis: int = 1
    out_dim: int = 1
    #: Always a child (a mesh may have no array leaf).
    mesh: Mesh = dynamic()
    basis_type: str = "vec"
    dof_layout = None

    def __init__(
        self,
        nb_basis: int = 1,
        out_dim: int = 1,
        mesh: Mesh = None,
        basis_type: str = "vec",
        dof_layout: Any = None,
    ):
        self.nb_basis = nb_basis
        self.out_dim = out_dim
        self.mesh = mesh
        self.basis_type = basis_type
        # Needed only when the count cannot identify the layout (RT_k, k >= 1).
        self.dof_layout = dof_layout
        if dof_layout is not None and mesh is not None:
            expected = dof_layout.nb_local_dofs(mesh.dim)
            if expected != nb_basis:
                raise ValueError(
                    f"dof_layout describes {expected} DOFs per cell in "
                    f"dimension {mesh.dim}, but nb_basis is {nb_basis}."
                )
        assert self.basis_type in ["vec", "scalar", "field"]
        if self.basis_type == "scalar":
            assert self.out_dim == 1
        elif self.basis_type == "field":
            # A field has the dimension of the points: ambient on a surface mesh.
            assert self.out_dim == (
                getattr(self.mesh, "ambient_dim", None) or self.mesh.dim
            )
        else:
            assert self.out_dim > 1

    @abstractmethod
    def __call__(
        self, i: int, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:  # *kwargs
        """Evaluate the basis function at the given input x."""
        pass

    @abstractmethod
    def derivative(
        self, i: int, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:  # *kwargs
        """Compute the derivative of the basis function at the given input x.

        Args:
            i: Cell index.
            inputs: Input data.

        Returns:
            Derivative of the basis function values.
        """
        pass


def basis_values(
    basis: Any,
    cell_idx: int,
    x: scimba.xp.ndarray,
    x_hat: scimba.xp.ndarray | None,
    geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
):
    """Shape functions at one point, ``(1, nb_basis, out_dim)``.

    Without ``x_hat`` the basis inverts the cell map itself; with it, the
    reference element is evaluated at that preimage (still a function of ``x``).

    Args:
        basis: The basis to evaluate.
        cell_idx: Cell index; may be traced.
        x: One physical point, ``(dim,)``.
        x_hat: Unit-cell point ``x`` was mapped from, or None.
        geom: ``(centre, jacobian)`` from the volume storage, or ``None`` to
            recompute (required at points the storage does not hold).

    Returns:
        ``(1, nb_basis, out_dim)``.
    """
    if x_hat is None:
        return basis(cell_idx, x[scimba.xp.newaxis, :])
    return basis.at_unit_cell_point(cell_idx, x_hat, geom)(x)[scimba.xp.newaxis, ...]


class AnalyticBasis(GeneralBasis):
    """Abstract base class for analytic basis functions.

    Args:
        nb_basis: Number of shape functions per cell.
        out_dim: Output dimension of one shape function.
        mesh: The mesh the basis lives on, or ``None``.
        local_basis: Maps a physical point to shape function values.
        basis_type: Output layout, one of ``"vec"``, ``"scalar"``,
            ``"field"``.
        dof_layout: How the local DOFs split between shared entities and
            the cell interior; ``None`` when the count is inferable.
        local_basis_by_logical: Logical-coordinate evaluator, or ``None``.
        spline_regularity: Spline regularity, spline spaces only.
        spline_order: Spline order, spline spaces only.
        spline_kind: Spline kind, spline spaces only.
        reference_taylor_order: ``None`` (default), 1 or 2. On the unit-cell
            path, replace the reference element by its Taylor expansion of
            this order about the unit Gauss point (cell-independent tables).
            Higher derivatives come out as exact zeros.
        hermite_order: Order ``n`` of a Hermite-Bezier space (vertex DOFs are
            the derivatives up to order ``n``), Hermite-Bezier spaces only.
        hermite_frame: Along which axes those derivatives are taken:
            ``"physical"`` or ``"parametric"`` (the patch's logical axes),
            Hermite-Bezier spaces only.
        spline_normalisation: ``"b"`` (default when ``None``) or ``"d"``: the
            normalisation of the reduced factors of a spline de Rham space.
            Read by the transfer, which prolongs the D family by its own
            insertion matrices.

    Raises:
        ValueError: If ``reference_taylor_order`` is neither None, 1 nor 2.
    """

    local_basis: Callable

    def __init__(
        self,
        nb_basis: int = 1,
        out_dim: int = 1,
        mesh: Mesh = None,
        local_basis: Callable | None = None,
        basis_type: str = "vec",
        dof_layout: Any = None,
        local_basis_by_logical: Callable | None = None,
        spline_regularity: Any = None,
        spline_order: int | None = None,
        spline_kind: str | None = None,
        reference_taylor_order: int | None = None,
        hermite_order: int | None = None,
        hermite_frame: str | None = None,
        spline_normalisation: str | None = None,
    ):
        super().__init__(nb_basis, out_dim, mesh, basis_type, dof_layout)
        self.local_basis = local_basis
        self.local_basis_by_logical = local_basis_by_logical
        if reference_taylor_order is not None and reference_taylor_order not in (1, 2):
            raise ValueError(
                f"reference_taylor_order={reference_taylor_order!r}: expected None "
                "(evaluate the reference polynomial), 1 (value and gradient "
                "exact at the quadrature point) or 2 (Hessian too)."
            )
        self.reference_taylor_order = reference_taylor_order
        # Declared: the DOF count (set by the continuity) and, for de Rham
        # spaces, p and the kind cannot be recovered from nb_basis.
        self.spline_regularity = spline_regularity
        self.spline_order = spline_order
        self.spline_kind = spline_kind
        self.spline_normalisation = spline_normalisation
        # Declared for the same reason: (2n+2)^dim functions per cell, and the
        # DOFs are derivatives, which only the Hermite-Bezier maps and transfer
        # know how to glue, constrain and prolong.
        self.hermite_order = hermite_order
        self.hermite_frame = hermite_frame

    def at_unit_cell_point(
        self,
        i: int,
        x_hat: scimba.xp.ndarray,
        geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
    ) -> Callable:
        """The basis as a function of the physical point, near a known preimage.

        The mesh expands ``F^-1`` about ``x_hat``; ``local_basis_by_logical``
        evaluates the reference element there.

        Args:
            i: Cell index.
            x_hat: Unit-cell point the evaluation is centred on, ``(dim,)``.
            geom: Precomputed geometry, if any.

        Returns:
            ``x -> (nb_basis, out_dim)``, for a single physical point ``x``.

        Raises:
            NotImplementedError: If this basis has no logical evaluation
                (required on a mesh without a closed-form inverse).
        """
        if self.local_basis_by_logical is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no `local_basis_by_logical`, which "
                "is required to assemble on a mesh whose cell map has no "
                "closed-form inverse. Pass one alongside `local_basis` (see "
                "`local_lagrange_basis_by_logical`)."
            )

        if self.reference_taylor_order is None:

            def basis_of_physical_point(x):
                y = self.mesh.local_inverse_expansion(i, x_hat, x, geom)
                return self.local_basis_by_logical(y, i, self.mesh)

            return basis_of_physical_point

        # Taylor option: tables at `x_hat` (cell-independent), dy = J^-1 (x - c).
        order = self.reference_taylor_order

        def reference(y):
            return self.local_basis_by_logical(y, i, self.mesh)

        value = reference(x_hat)  # (nb_basis, out_dim)
        gradient = scimba.jacfwd(reference)(x_hat)  # (nb_basis, out_dim, dim)
        hessian = scimba.jacfwd(scimba.jacfwd(reference))(x_hat) if order >= 2 else None

        def taylor_of_physical_point(x):
            dy = self.mesh.local_inverse_expansion(i, x_hat, x, geom) - x_hat
            out = value + scimba.xp.einsum("kod,d->ko", gradient, dy)
            if hessian is not None:
                out = out + 0.5 * scimba.xp.einsum("kode,d,e->ko", hessian, dy, dy)
            return out

        return taylor_of_physical_point

    def __call__(self, i: int, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Evaluate the analytic basis function at the given input x."""

        def compute_basis_one_output(y):
            return self.local_basis(y, i, self.mesh)

        return scimba.vmap(compute_basis_one_output, in_axes=0)(inputs)

    def derivative(self, i: int, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Compute the derivative of the analytic basis function at the given input x.

        Args:
            i: Cell index.
            inputs: Input data; shape: (n_quad, dim).

        Returns:
            Derivative of the basis function values.
        """

        def basis(y):
            return self.local_basis(y, i, self.mesh)

        return scimba.vmap(scimba.jacobian(basis), in_axes=0)(inputs)


def _at_unit_cell_point(
    basis: Any,
    module: Any,
    i: int,
    x_hat: scimba.xp.ndarray,
    geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
):
    """The parametric basis near a known preimage."""
    if basis.local_basis_by_logical is None:
        raise NotImplementedError(
            f"{type(basis).__name__} has no `local_basis_by_logical`, which is "
            "required to assemble on a mesh whose cell map has no closed-form "
            "inverse (an unstructured mesh, a block-structured patch). Pass one "
            "alongside `local_basis`, with the same `(u, y, i, mesh)` signature "
            "but `y` in the unit cell."
        )

    def basis_of_physical_point(x):
        y = basis.mesh.local_inverse_expansion(i, x_hat, x, geom)
        return basis.local_basis_by_logical(module(x), y, i, basis.mesh)

    return basis_of_physical_point


class PatchwiseParametricBasis(GeneralBasis):
    """Patchwise parametric basis functions.

    Args:
        nb_basis: Number of shape functions per cell.
        out_dim: Output dimension of one shape function.
        mesh: The mesh the basis lives on, or ``None``.
        patchwise_parametric_function: The parametric factor, a plain
            callable or a ``ScimbaPytree`` evaluated at the physical point.
        local_basis: Maps the parametric factor and a physical point to
            shape function values.
        basis_type: Output layout, one of ``"vec"``, ``"scalar"``,
            ``"field"``.
        use_local_coords: If True, the parametric function receives cell-local
            coordinates ``(y - centroid) * n_cells`` (in about ``[-0.5, 0.5]``).
        local_basis_by_logical: Logical-coordinate evaluator, or ``None``.
    """

    patchwise_parametric_function: Union[Callable, ScimbaPytree]
    local_basis: Callable
    use_local_coords: bool

    def __init__(
        self,
        nb_basis: int = 1,
        out_dim: int = 1,
        mesh: Mesh = None,
        patchwise_parametric_function: Union[Callable, ScimbaPytree] = None,
        local_basis: Callable = None,
        basis_type: str = "vec",
        use_local_coords: bool = False,
        local_basis_by_logical: Callable = None,
    ):
        super().__init__(nb_basis, out_dim, mesh, basis_type)
        self.patchwise_parametric_function = patchwise_parametric_function
        self.local_basis = local_basis
        self.local_basis_by_logical = local_basis_by_logical
        self.use_local_coords = use_local_coords

    def at_unit_cell_point(
        self,
        i: int,
        x_hat: scimba.xp.ndarray,
        geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
    ) -> Callable:
        """See :func:`_at_unit_cell_point`.

        Args:
            i: Cell index.
            x_hat: Unit-cell point the evaluation is centred on, ``(dim,)``.
            geom: Precomputed geometry, if any.

        Returns:
            A function of the physical point, ``x -> (nb_basis, out_dim)``.
        """

        def module(x):
            y_nn = self._to_local(x, i) if self.use_local_coords else x
            return self.patchwise_parametric_function(y_nn)

        return _at_unit_cell_point(self, module, i, x_hat, geom)

    def _to_local(self, y: scimba.xp.ndarray, cell_idx: int) -> scimba.xp.ndarray:
        """Normalise ``y`` to cell-local coordinates in about ``[-0.5, 0.5]^d``."""
        center = self.mesh.cell_centroid(cell_idx)
        h = 1.0 / scimba.xp.array(self.mesh.n_cells, dtype=y.dtype)
        return (y - center) / h

    def __call__(
        self, i: int, inputs: scimba.xp.ndarray, **kwargs: Any
    ) -> scimba.xp.ndarray:
        """Evaluate the patchwise parametric basis function at the given input x."""

        def compute_basis_one_output(y):
            y_nn = self._to_local(y, i) if self.use_local_coords else y
            u = self.patchwise_parametric_function(y_nn)
            return self.local_basis(u, y, i, self.mesh)

        return scimba.vmap(compute_basis_one_output, in_axes=0)(inputs)

    def derivative(
        self, i: int, inputs: scimba.xp.ndarray, **kwargs: Any
    ) -> scimba.xp.ndarray:
        """Compute the derivative of the patchwise parametric basis function.

        Args:
            i: Cell index.
            inputs: Input data; shape: (n_quad, dim).
            **kwargs: Unused; kept for signature compatibility.

        Returns:
            Derivative of the basis function values.
        """

        def basis(y):
            y_nn = self._to_local(y, i) if self.use_local_coords else y
            u = self.patchwise_parametric_function(y_nn)
            return self.local_basis(u, y, i, self.mesh)

        return scimba.vmap(scimba.jacobian(basis), in_axes=0)(inputs)


class CellwiseParametricBasis(GeneralBasis):
    """Abstract base class for cellwise parametric basis functions.

    Args:
        nb_basis: Number of shape functions per cell.
        out_dim: Output dimension of one shape function.
        mesh: The mesh the basis lives on, or ``None``.
        cellwise_parametric_functions: A stacked ``ScimbaPytree`` holding one
            parametric function per cell.
        local_basis: Maps the parametric factor and a physical point to
            shape function values.
        basis_type: Output layout, one of ``"vec"``, ``"scalar"``,
            ``"field"``.
        local_basis_by_logical: Logical-coordinate evaluator, or ``None``.
    """

    cellwise_parametric_functions: ScimbaPytree
    local_basis: Callable

    def __init__(
        self,
        nb_basis: int = 1,
        out_dim: int = 1,
        mesh: Mesh = None,
        cellwise_parametric_functions: ScimbaPytree | None = None,
        local_basis: Callable | None = None,
        basis_type: str = "vec",
        local_basis_by_logical: Callable | None = None,
    ):
        super().__init__(nb_basis, out_dim, mesh, basis_type)
        self.local_basis = local_basis
        self.local_basis_by_logical = local_basis_by_logical
        self.cellwise_parametric_functions = cellwise_parametric_functions

    def _cell_module(self, i: int) -> Callable:
        """The ``i``-th cell's parametric function; ``i`` may be traced."""
        return scimba.tree_util.tree_map(
            lambda leaf: leaf[i], self.cellwise_parametric_functions
        )

    def at_unit_cell_point(
        self,
        i: int,
        x_hat: scimba.xp.ndarray,
        geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
    ) -> Callable:
        """See :func:`_at_unit_cell_point`.

        Args:
            i: Cell index.
            x_hat: Unit-cell point the evaluation is centred on, ``(dim,)``.
            geom: Precomputed geometry, if any.

        Returns:
            A function of the physical point, ``x -> (nb_basis, out_dim)``.
        """
        return _at_unit_cell_point(self, self._cell_module(i), i, x_hat, geom)

    def __call__(self, i: int, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Evaluate the cellwise parametric basis function at the given input x."""
        cell_module = self._cell_module(i)

        def compute_basis_one_output(y):
            u = cell_module(y)
            return self.local_basis(u, y, i, self.mesh)

        return scimba.vmap(compute_basis_one_output, in_axes=0)(inputs)

    def derivative(self, i: int, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Compute the derivative of the cellwise parametric basis function.

        Args:
            i: Cell index.
            inputs: Input data; shape: (n_quad, dim).

        Returns:
            Derivative of the basis function values.
        """
        cell_module = self._cell_module(i)

        def basis(y):
            u = cell_module(y)
            return self.local_basis(u, y, i, self.mesh)

        return scimba.vmap(scimba.jacobian(basis), in_axes=0)(inputs)
