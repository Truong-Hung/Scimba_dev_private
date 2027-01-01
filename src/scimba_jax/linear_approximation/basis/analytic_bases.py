"""Analytic local finite element bases on the reference cell."""

import functools
import itertools
import math
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.splines.bernstein import bernstein
from scimba_jax.splines.extraction import uniform_bezier_rows, uniform_dspline_rows
from scimba_jax.splines.knots import (
    uniform_first_index,
    uniform_knots,
    uniform_n_functions,
)
from scimba_jax.utils.scimba_pytree import ValueEquality
from scimba_jax.utils.tensor_product import outer_table

# The uniform knot vectors of the block-structured spline spaces, under their
# historical names (``scimba_jax.splines.knots`` holds them).
bspline_knots = uniform_knots
bspline_n_functions = uniform_n_functions
bspline_first_index = uniform_first_index

if TYPE_CHECKING:  # imported locally elsewhere: dof_map imports this module
    from scimba_jax.linear_approximation.basis.dof_map import DofLayout


class LocalBasis(ValueEquality):
    """A local basis function with its parameters, equal by value.

    ``LocalBasis(local_lagrange_basis, order=1, out_dim=1)`` evaluates as
    ``local_lagrange_basis(coords, i, mesh, order=1, out_dim=1)``. Pass it as
    ``AnalyticBasis(local_basis=...)`` in place of a ``lambda``: the basis sits
    in the ``aux_data``, where a ``lambda`` built anew compares by identity, so
    two schemes built identically did not share their compiled programs (JAX
    retraced, torch recompiled for ~25 s). Two ``LocalBasis`` are equal when they
    wrap the same function with equal parameters.

    Args:
        function: A module-level basis function ``(coords, i, mesh, **params)``.
        **params: Its keyword parameters: plain, hashable Python values.
    """

    def __init__(self, function: Callable, **params: Any):
        self.function = function
        self.params = params

    def __call__(self, coords: Any, i: Any, mesh: Mesh) -> Any:
        """Evaluate the wrapped function with the stored parameters.

        Args:
            coords: Physical (or logical) coordinates of a single point.
            i: Index of the cell.
            mesh: The mesh.

        Returns:
            What the wrapped function returns.
        """
        return self.function(coords, i, mesh, **self.params)

    # One family of cells (meshes/cell_family.py): the wrapped function opts
    # in through its `cell_family` attribute (a class of static methods).

    def cell_family_key(self, mesh: Mesh) -> tuple | None:
        """The key of the per-cell kernel on ``mesh``, or None.

        Args:
            mesh: The structured mesh.

        Returns:
            The family's key, or None when the function has no family.
        """
        family = getattr(self.function, "cell_family", None)
        return None if family is None else family.key(mesh, **self.params)

    def cell_parameters(self, mesh: Mesh) -> np.ndarray:
        """Per cell of ``mesh``, the family's data (numpy).

        Args:
            mesh: The structured mesh.

        Returns:
            ``(n_cells, ...)``.
        """
        return self.function.cell_family.parameters(mesh, **self.params)

    def __repr__(self) -> str:
        """``LocalBasis(function_name, param=value, ...)``."""
        params = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"LocalBasis({self.function.__name__}, {params})"


@functools.lru_cache(maxsize=32)
def _factorials(order: int) -> np.ndarray:
    """``[0!, 1!, ..., order!]`` as a constant row (numpy, no tracer)."""
    return np.array([[math.factorial(p) for p in range(order + 1)]], dtype=float)


def local_taylor_basis(
    coords: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """Tensor-product Taylor basis functions for d-dimensional domains.

    Q_k: ``phi_p(x) = prod_l ((x_l - xc_l) / h_l)^{p_l} / p_l!``, ``h`` the
    cell extent, in ``itertools.product(range(order+1), repeat=dim)`` order.

    Args:
        coords: Physical coordinates of a single point, shape (dim,).
        i: Index of the cell.
        mesh: The Mesh object.
        order: Polynomial degree k. Produces (k+1)^dim basis functions.
        out_dim: Output dimension (number of PDE unknowns).

    Returns:
        Array of shape ((order+1)^dim, out_dim).
    """
    center = mesh.cell_centroid(i)  # (dim,)
    return _taylor_table(
        coords,
        center,
        mesh.cell_extent(i),
        order=int(order),
        dim=int(mesh.dim),
        out_dim=int(out_dim),
    )


@functools.partial(scimba.jit, static_argnames=("order", "dim", "out_dim"))
def _taylor_table(
    coords: scimba.xp.ndarray,
    center: scimba.xp.ndarray,
    extent: scimba.xp.ndarray,
    order: int,
    dim: int,
    out_dim: int,
) -> scimba.xp.ndarray:
    """The functions of :func:`local_taylor_basis` from the cell's centre and size."""
    # Scaled monomials ((x - xc) / h)^p, with h from Mesh.cell_extent.
    offset = (coords - center) / extent

    # 1D factors once per direction; powers by repeated multiplication.
    powers = [scimba.xp.ones_like(offset)]
    for _ in range(order):
        powers.append(powers[-1] * offset)
    factors = scimba.xp.stack(powers, axis=-1) / _factorials(order)  # (dim, order+1)
    # Successive outer products, C order (as lagrange.multi_indices).
    return outer_table(factors, out_dim)


def local_taylor_basis_by_logical(
    y: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """The Taylor basis at a unit-cell point, pushed forward through the cell map.

    The basis is written in physical coordinates, so ``y`` goes forward
    through the cell map and :func:`local_taylor_basis` is evaluated there.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index (the expansion is centred on this cell).
        mesh: The mesh.
        order: Polynomial degree k.
        out_dim: Number of PDE unknowns.

    Returns:
        Array of shape ``((k+1)^dim, out_dim)``.
    """
    x_local = mesh._unit_hypercube_to_cell(i, y[scimba.xp.newaxis, :])
    coords = mesh.mapping.local_mapping(x_local)[0]
    return local_taylor_basis(coords, i, mesh, order=order, out_dim=out_dim)


# The Lagrange core lives in ``scimba_jax.lagrange``; the names below are the
# historical ones (``tensor_factors`` and tests read them).
LAGRANGE_1D_FORMS = lagrange.FORMS
_lagrange_table = lagrange.tensor_table
default_lagrange_form = lagrange.default_form


def bspline_per_direction(
    value: int | tuple[int, ...], dim: int, name: str
) -> tuple[int, ...]:
    """An ``int`` (same in every direction) or a per-direction tuple, as a tuple.

    Anisotropic degrees are needed by the de Rham spaces.

    Args:
        value: A single degree/regularity, or one per direction.
        dim: Spatial dimension.
        name: What is being normalised, for the error message.

    Returns:
        A tuple of length ``dim``.

    Raises:
        ValueError: If a sequence is given whose length is not ``dim``.
    """
    if isinstance(value, (int, np.integer)):
        return (int(value),) * dim
    out = tuple(int(v) for v in value)
    if len(out) != dim:
        raise ValueError(
            f"{name} has {len(out)} entries for a {dim}D mesh: pass one int "
            f"(the same in every direction) or exactly {dim} of them."
        )
    return out


def local_bspline_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    regularity: int,
    out_dim: int,
) -> scimba.xp.ndarray:
    """Tensor-product B-spline shape functions of degree p and continuity r.

    ``(p+1)^dim`` functions per cell whatever ``r``; the global numbering is
    :class:`BSplineDofMap`'s. ``r = 0`` spans Lagrange Q_p. Degrees and
    regularities may be given per direction; a direction of degree 0 takes
    regularity ``-1`` (one constant per cell along it).

    Args:
        coords: Physical coordinates of a single point, shape ``(dim,)``.
        i: Cell index; may be traced.
        mesh: The mesh (structured: one knot vector per direction).
        order: Polynomial degree p, one int or one per direction.
        regularity: Continuity r at interior knots, ``0 <= r <= p - 1``, one
            int or one per direction; ``-1`` where the degree is 0.
        out_dim: Number of PDE unknowns.

    Returns:
        Array of shape ``(prod(p_d + 1), out_dim)``.
    """
    x_ref, _ = _unit_point(coords, i, mesh)
    return _bspline_from_reference(x_ref, i, mesh, order, regularity, out_dim)


def local_bspline_basis_by_logical(
    y: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    regularity: int,
    out_dim: int,
) -> scimba.xp.ndarray:
    """The same, at a unit-cell point. See :func:`local_lagrange_basis_by_logical`.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced.
        mesh: The mesh. Structured only.
        order: Polynomial degree p.
        regularity: Continuity r at interior knots.
        out_dim: Number of PDE unknowns.

    Returns:
        Array of shape ``((p+1)^dim, out_dim)``.
    """
    return _bspline_from_reference(y, i, mesh, order, regularity, out_dim)


class BSplineCells:
    """The cells of :func:`local_bspline_basis_by_logical` as one family.

    A cell's data are its 1D extraction operators ``(dim, p+1, p+1)``
    (Bernstein to B-spline, one per direction): every cell of every patch
    of one degree is then evaluated by :meth:`evaluate_cell`, whatever the
    patch's cell counts and regularity (meshes/cell_family.py).
    """

    @staticmethod
    def key(mesh: Mesh, order: Any, regularity: Any, out_dim: int) -> tuple | None:
        """``(BSplineCells, dim, p, out_dim)``, or None for anisotropic degrees."""
        orders = set(bspline_per_direction(order, mesh.dim, "order"))
        if len(orders) != 1:
            return None
        return (BSplineCells, int(mesh.dim), orders.pop(), int(out_dim))

    @staticmethod
    def parameters(mesh: Mesh, order: Any, regularity: Any, out_dim: int) -> np.ndarray:
        """``(n_cells, dim, p+1, p+1)``: each cell's extraction operators."""
        del out_dim
        orders = bspline_per_direction(order, mesh.dim, "order")
        regularities = bspline_per_direction(regularity, mesh.dim, "regularity")
        n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
        spans = np.unravel_index(np.arange(int(np.prod(n_cells))), n_cells)
        from scimba_jax.linear_approximation.basis.spline_patch import mesh_axis_rows

        def rows(d, n, p, r):
            out = mesh_axis_rows(mesh, d, p, r, False, False)
            if out is None:
                return np.asarray(uniform_bezier_rows(n, p, r))
            return out

        return np.stack(
            [
                rows(d, n, p, r)[s]
                for d, (n, p, r, s) in enumerate(
                    zip(n_cells, orders, regularities, spans)
                )
            ],
            axis=1,
        )

    @staticmethod
    def evaluate_cell(key: tuple, params: Any, y: Any) -> Any:
        """The cell's functions at a unit-cell point, ``((p+1)^dim, out_dim)``."""
        _, dim, p, out_dim = key
        return outer_table(
            [params[d] @ bernstein(y[d], p) for d in range(dim)], out_dim
        )


local_bspline_basis_by_logical.cell_family = BSplineCells


def _bspline_scalar_from_reference(
    x_ref: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    orders: tuple[int, ...],
    regularities: tuple[int, ...],
    allow_discontinuous: bool = False,
    d_axes: tuple[bool, ...] | None = None,
    reduced: tuple[bool, ...] | None = None,
) -> scimba.xp.ndarray:
    """Tensor-product spline factors, contracted, ``(prod(p_d+1),)``."""
    from scimba_jax import splines
    from scimba_jax.linear_approximation.basis.spline_patch import (
        effective_regularity,
        mesh_axis_rows,
    )
    from scimba_jax.mapping.reparametrised import mesh_break_leaves

    # Python ints under torch.compile too (dynamo traces numpy into tensors)
    n_cells = getattr(mesh, "n_cells_static", None)
    if n_cells is None:
        n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))

    # Span along each direction; the flat cell index is C-ordered.
    span = scimba.xp.asarray(scimba.xp.unravel_index(i, n_cells))
    leaves = mesh_break_leaves(mesh)

    factors = []
    for d in range(mesh.dim):
        is_reduced = bool(reduced is not None and reduced[d])
        if leaves is not None:
            # the caps are static (the knot pattern), the breaks are leaves
            regularity = effective_regularity(mesh, d, regularities[d], is_reduced)
            factors.append(
                splines.cell_rows(
                    leaves[d],
                    span[d],
                    x_ref[d],
                    orders[d],
                    regularity,
                    is_reduced,
                    bool(d_axes is not None and d_axes[d]),
                )
            )
            continue
        values = bernstein(x_ref[d], orders[d])  # (p_d + 1,)
        rows = mesh_axis_rows(
            mesh,
            d,
            orders[d],
            regularities[d],
            bool(reduced is not None and reduced[d]),
            bool(d_axes is not None and d_axes[d]),
        )
        if rows is not None:
            pass
        elif d_axes is not None and d_axes[d]:
            rows = uniform_dspline_rows(n_cells[d], orders[d], regularities[d])
        else:
            rows = uniform_bezier_rows(
                n_cells[d], orders[d], regularities[d], allow_discontinuous
            )
        extraction = scimba.xp.asarray(rows)  # (n_cells_d, p_d+1, p_d+1)
        factors.append(extraction[span[d]] @ values)  # (p_d + 1,)
    return outer_table(factors)


def _bspline_from_reference(
    x_ref: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    out_dim: int,
) -> scimba.xp.ndarray:
    """Shared tail: Bernstein at the reference point, then the span's extraction."""
    orders = bspline_per_direction(order, mesh.dim, "order")
    regularities = bspline_per_direction(regularity, mesh.dim, "regularity")
    # a degree-0 direction (regularity -1) is the only broken H1 factor
    flat = [p == 0 for p in orders]
    if any(flat):
        if any((p == 0) != (r == -1) for p, r in zip(orders, regularities)):
            raise ValueError(
                f"orders {orders}, regularities {regularities}: regularity -1 "
                "goes with degree 0 (one constant per cell) and only there."
            )
        phi = _bspline_scalar_from_reference(
            x_ref, i, mesh, orders, regularities, allow_discontinuous=True
        )
        return outer_table([phi], out_dim)
    phi = _bspline_scalar_from_reference(x_ref, i, mesh, orders, regularities)
    return outer_table([phi], out_dim)


def _check_normalisation(normalisation: str) -> None:
    if normalisation not in ("b", "d"):
        raise ValueError(f"normalisation must be 'b' or 'd', got {normalisation!r}.")


def _reduced_axes(order: Any, orders: tuple[int, ...], dim: int) -> tuple[bool, ...]:
    """Axes where a component's degree is one below the H1 degree."""
    full = bspline_per_direction(order, dim, "order")
    return tuple(o < f for o, f in zip(orders, full))


def bspline_derham_spaces(
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    dim: int,
    kind: str,
):
    """Per-component degrees and regularities of the spline H(div) / H(curl) space.

    H(div): component ``c`` keeps degree and regularity in direction ``c``
    and loses one elsewhere; H(curl): the opposite.

    Args:
        order: Degree ``p``, one int or one per direction.
        regularity: Continuity ``r``, one int or one per direction.
        dim: Spatial dimension.
        kind: ``"hdiv"`` or ``"hcurl"``.

    Returns:
        A tuple of ``dim`` pairs ``(orders, regularities)``, one per component,
        each a tuple of length ``dim``.

    Raises:
        ValueError: On an unknown ``kind``, or if a degree would go below zero.
    """
    if kind not in ("hdiv", "hcurl"):
        raise ValueError(f"kind must be 'hdiv' or 'hcurl', got {kind!r}.")
    orders = bspline_per_direction(order, dim, "order")
    regularities = bspline_per_direction(regularity, dim, "regularity")
    if min(orders) < 1:
        raise ValueError(
            f"order {orders} has a zero degree: a de Rham component reduces the "
            "degree by one in some direction, so every direction needs p >= 1."
        )

    spaces = []
    for component in range(dim):
        o, r = list(orders), list(regularities)
        for d in range(dim):
            reduced = (d == component) if kind == "hcurl" else (d != component)
            if reduced:
                o[d] -= 1
                r[d] -= 1
        spaces.append((tuple(o), tuple(r)))
    return tuple(spaces)


def bspline_derham_nb_basis(
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    dim: int,
    kind: str,
) -> int:
    """How many shape functions one cell of that vector space carries.

    ``2p(p+1)`` in 2D at isotropic degree ``p`` (as RT_{p-1}).

    Args:
        order: Degree ``p``, one int or one per direction.
        regularity: Continuity ``r``, one int or one per direction.
        dim: Spatial dimension.
        kind: ``"hdiv"`` or ``"hcurl"``.

    Returns:
        Total number of shape functions per cell.
    """
    spaces = bspline_derham_spaces(order, regularity, dim, kind)
    return sum(int(np.prod([o + 1 for o in comp_orders])) for comp_orders, _ in spaces)


def _bspline_derham_from_reference(
    x_ref: scimba.xp.ndarray,
    x_logical: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    kind: str,
    normalisation: str = "b",
) -> scimba.xp.ndarray:
    """The vector shape functions, Piola-transformed, ``(nb_basis, dim)``."""
    spaces = bspline_derham_spaces(order, regularity, mesh.dim, kind)
    _check_normalisation(normalisation)

    blocks = []
    for component, (orders, regularities) in enumerate(spaces):
        phi = _bspline_scalar_from_reference(
            x_ref,
            i,
            mesh,
            orders,
            regularities,
            allow_discontinuous=True,
            d_axes=_reduced_axes(order, orders, mesh.dim)
            if normalisation == "d"
            else None,
            reduced=_reduced_axes(order, orders, mesh.dim),
        )  # (n_component,)
        block = scimba.xp.zeros((phi.shape[0], mesh.dim), dtype=phi.dtype)
        blocks.append(scimba.at(block)[:, component].set(phi))
    phi_hat = scimba.xp.concatenate(blocks, axis=0)  # (nb_basis, dim)

    def logical_to_physical(z):
        return mesh.mapping.local_mapping(z[scimba.xp.newaxis, :])[0]

    return _piola(phi_hat, scimba.jacfwd(logical_to_physical)(x_logical), kind)


def local_bspline_derham_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    out_dim: int,
    kind: str,
    normalisation: str = "b",
) -> scimba.xp.ndarray:
    """Spline H(div) or H(curl) shape functions, at a physical point.

    The spline counterpart of :func:`local_rt_basis` and
    :func:`local_nedelec_basis`.

    Args:
        coords: Physical coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced.
        mesh: Structured mesh (a knot vector presupposes a tensor grid).
        order: Degree ``p``, one int or one per direction.
        regularity: Continuity ``r``, one int or one per direction.
        out_dim: Must equal ``mesh.dim``: these are vector-valued.
        kind: ``"hdiv"`` or ``"hcurl"``.
        normalisation: ``"b"`` (B-splines, default) or ``"d"``: D-splines in
            the reduced directions, so that the derivative of an H1 spline is
            a ``+-1`` incidence matrix.

    Returns:
        ``(bspline_derham_nb_basis(...), dim)``.

    Raises:
        ValueError: If ``out_dim`` is not ``mesh.dim``.
    """
    if out_dim != mesh.dim:
        raise ValueError(
            f"out_dim ({out_dim}) must equal mesh.dim ({mesh.dim}): spline "
            f"{kind} shape functions are vector-valued."
        )
    x_ref, x_logical = _unit_point(coords, i, mesh)
    return _bspline_derham_from_reference(
        x_ref, x_logical, i, mesh, order, regularity, kind, normalisation
    )


def local_bspline_derham_basis_by_logical(
    y: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    out_dim: int,
    kind: str,
    normalisation: str = "b",
) -> scimba.xp.ndarray:
    """The same, at a unit-cell point. See :func:`local_lagrange_basis_by_logical`.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced.
        mesh: The mesh. Structured only.
        order: Degree ``p``, one int or one per direction.
        regularity: Continuity ``r``, one int or one per direction.
        out_dim: Must equal ``mesh.dim``.
        kind: ``"hdiv"`` or ``"hcurl"``.
        normalisation: ``"b"`` (B-splines, default) or ``"d"``: D-splines in
            the reduced directions, so that the derivative of an H1 spline is
            a ``+-1`` incidence matrix.

    Returns:
        ``(bspline_derham_nb_basis(...), dim)``.

    Raises:
        ValueError: If ``out_dim`` is not ``mesh.dim``.
    """
    if out_dim != mesh.dim:
        raise ValueError(
            f"out_dim ({out_dim}) must equal mesh.dim ({mesh.dim}): spline "
            f"{kind} shape functions are vector-valued."
        )
    x_logical = mesh._unit_hypercube_to_cell(i, y[scimba.xp.newaxis, :])[0]
    return _bspline_derham_from_reference(
        y, x_logical, i, mesh, order, regularity, kind, normalisation
    )


def bspline_l2_degrees(
    order: int | tuple[int, ...], regularity: int | tuple[int, ...], dim: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Degrees and regularities of the spline L2 member: one lower everywhere.

    Args:
        order: Degree ``p`` of the H1 member, one int or one per direction.
        regularity: Continuity ``r`` of the H1 member.
        dim: Spatial dimension.

    Returns:
        ``(orders, regularities)``, ``(p_d - 1, r_d - 1)`` per direction.

    Raises:
        ValueError: If a degree is below one.
    """
    orders = bspline_per_direction(order, dim, "order")
    regularities = bspline_per_direction(regularity, dim, "regularity")
    if min(orders) < 1:
        raise ValueError(
            f"order {orders}: the L2 member needs p >= 1 in every direction."
        )
    return (
        tuple(o - 1 for o in orders),
        tuple(r - 1 for r in regularities),
    )


class BSplineDerhamCells:
    """The cells of the spline H(curl), H(div) and L2 members as one family.

    The vector counterpart of :class:`BSplineCells` (meshes/cell_family.py):
    a cell's data are, per component and per axis, the 1D extraction rows of
    its factor (Bernstein to B- or D-spline, continuity caps and break values
    included), zero-padded to ``(p_max + 1, p_max + 1)``:
    ``(n_comp, dim, p_max + 1, p_max + 1)`` per cell. The STRUCTURE (kind,
    degrees per component and axis, reduced axes, normalisation) is the key;
    the break values only enter the rows, so every cell of every patch of one
    member goes through one kernel, whatever the patches' cell counts and
    breaks.

    The rows are those of the UNIT cell: a reduced (density) factor carries
    the cell width ``h`` in the spline parameter, where the logical rows of
    ``basis/spline_patch.py`` carry ``phi' = n h``; with the unit-cell
    Jacobian ``J`` of the family's geometry the Piola maps
    (:meth:`piola`) then give the same physical functions (``J_logical =
    J diag(n)``, the factors ``n`` cancel).
    """

    #: Piola map of each member, applied by the caller (``cell_family.cell_basis``).
    PIOLA = {"hcurl": "covariant", "hdiv": "contravariant", "l2": "density"}

    @staticmethod
    def piola(key: tuple) -> str:
        """The Piola map of the family's member: covariant, contravariant or density."""
        return BSplineDerhamCells.PIOLA[key[1]]

    @staticmethod
    def components(
        dim: int, order: Any, regularity: Any, kind: str, normalisation: str
    ) -> tuple:
        """Per component ``(orders, regularities, reduced, d_axes)``, one per axis."""
        if kind == "l2":
            orders, regs = bspline_l2_degrees(order, regularity, dim)
            every = (True,) * dim
            return ((orders, regs, every, every if normalisation == "d" else None),)
        out = []
        for orders, regs in bspline_derham_spaces(order, regularity, dim, kind):
            reduced = _reduced_axes(order, orders, dim)
            out.append(
                (orders, regs, reduced, reduced if normalisation == "d" else None)
            )
        return tuple(out)

    @classmethod
    def key(
        cls,
        mesh: Mesh,
        order: Any,
        regularity: Any,
        out_dim: int,
        kind: str = "l2",
        normalisation: str = "b",
    ) -> tuple:
        """``(BSplineDerhamCells, kind, dim, layout, out_dim)``.

        ``layout`` holds, per component, the degree, reduced flag and
        D-normalisation of every axis: the static structure of the kernel.
        """
        dim = int(mesh.dim)
        comps = cls.components(dim, order, regularity, kind, normalisation)
        layout = tuple(
            tuple(
                (int(o), bool(r), bool(dn is not None and dn[d]))
                for d, (o, r) in enumerate(zip(orders, reduced))
            )
            for orders, _, reduced, dn in comps
        )
        return (BSplineDerhamCells, kind, dim, layout, int(out_dim))

    @classmethod
    def parameters(
        cls,
        mesh: Mesh,
        order: Any,
        regularity: Any,
        out_dim: int,
        kind: str = "l2",
        normalisation: str = "b",
    ) -> np.ndarray:
        """``(n_cells, n_comp, dim, P, P)`` unit-cell rows, ``P = p_max + 1``."""
        from scimba_jax.linear_approximation.basis.spline_patch import mesh_axis_rows

        del out_dim
        dim = int(mesh.dim)
        comps = cls.components(dim, order, regularity, kind, normalisation)
        size = 1 + max(int(o) for orders, _, _, _ in comps for o in orders)
        n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
        spans = np.unravel_index(np.arange(int(np.prod(n_cells))), n_cells)
        out = np.zeros((len(spans[0]), len(comps), dim, size, size))
        for c, (orders, regs, reduced, d_axes) in enumerate(comps):
            for d in range(dim):
                p, r = int(orders[d]), int(regs[d])
                d_norm = bool(d_axes is not None and d_axes[d])
                rows = mesh_axis_rows(mesh, d, p, r, bool(reduced[d]), d_norm)
                if rows is None and d_norm:
                    rows = uniform_dspline_rows(n_cells[d], p, r)
                elif rows is None:
                    rows = uniform_bezier_rows(n_cells[d], p, r, True)
                rows = np.asarray(rows)
                if reduced[d]:
                    # logical density (phi' = n h) -> unit-cell density (h)
                    rows = rows / n_cells[d]
                out[:, c, d, : p + 1, : p + 1] = rows[spans[d]]
        return out

    @staticmethod
    def evaluate_cell(key: tuple, params: Any, y: Any) -> Any:
        """The cell's unit-cell functions (before the Piola map), ``(nb, out_dim)``.

        A vector member: component ``c`` of its functions is the tensor
        product of its factors, the other components zero. L2: the scalar
        functions repeated over ``out_dim``.
        """
        xp = scimba.xp
        _, kind, dim, layout, out_dim = key
        blocks = []
        for c, axes in enumerate(layout):
            phi = None
            for d, (p, _, _) in enumerate(axes):
                factor = params[c, d, : p + 1, : p + 1] @ bernstein(y[d], p)
                phi = (
                    factor
                    if phi is None
                    else (phi[:, xp.newaxis] * factor[xp.newaxis, :]).reshape(-1)
                )
            if kind == "l2":
                return xp.repeat(phi[:, xp.newaxis], out_dim, axis=-1)
            block = xp.zeros((phi.shape[0], dim), dtype=phi.dtype)
            blocks.append(scimba.at(block)[:, c].set(phi))
        return xp.concatenate(blocks, axis=0)


class BSplineL2Cells(BSplineDerhamCells):
    """:class:`BSplineDerhamCells` of the L2 member (its basis has no ``kind``)."""

    @classmethod
    def key(cls, mesh: Mesh, order: Any, regularity: Any, out_dim: int, **kwargs):
        """The L2 key (see :meth:`BSplineDerhamCells.key`)."""
        return BSplineDerhamCells.key(
            mesh, order, regularity, out_dim, kind="l2", **kwargs
        )

    @classmethod
    def parameters(
        cls, mesh: Mesh, order: Any, regularity: Any, out_dim: int, **kwargs
    ) -> np.ndarray:
        """The L2 rows (see :meth:`BSplineDerhamCells.parameters`)."""
        return BSplineDerhamCells.parameters(
            mesh, order, regularity, out_dim, kind="l2", **kwargs
        )


local_bspline_derham_basis_by_logical.cell_family = BSplineDerhamCells


def bspline_l2_nb_basis(order: int | tuple[int, ...], dim: int) -> int:
    """Shape functions per cell of the spline L2 member, ``prod(p_d)``."""
    return int(np.prod(bspline_per_direction(order, dim, "order")))


def local_bspline_l2_basis_by_logical(
    y: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    out_dim: int,
    normalisation: str = "b",
) -> scimba.xp.ndarray:
    """Spline L2 member at a unit-cell point: degree ``p - 1``, ``phi_hat / |det J|``.

    The last space of the spline de Rham sequence (the "L2 Piola" density map
    of :func:`local_l2_piola_basis_by_logical`, on splines of degree
    ``p - 1`` and regularity ``r - 1``). The divergence (2D scalar curl) of the
    H(div) (H(curl)) member lies in it exactly on a curved cell; with
    ``normalisation="d"`` the matrix is the ``+-1`` incidence.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index; may be traced.
        mesh: The mesh. Structured only.
        order: Degree ``p`` of the H1 member.
        regularity: Continuity ``r`` of the H1 member.
        out_dim: Number of PDE unknowns (1).
        normalisation: ``"b"`` or ``"d"`` (D-splines in every direction).

    Returns:
        ``(prod(p_d), out_dim)``.
    """
    _check_normalisation(normalisation)
    orders, regularities = bspline_l2_degrees(order, regularity, mesh.dim)
    phi = _bspline_scalar_from_reference(
        y,
        i,
        mesh,
        orders,
        regularities,
        allow_discontinuous=True,
        d_axes=(True,) * mesh.dim if normalisation == "d" else None,
        reduced=(True,) * mesh.dim,
    )
    phi = scimba.xp.repeat(phi[:, scimba.xp.newaxis], out_dim, axis=-1)
    # det of the logical -> physical map, as the H(div) member (the factors
    # are densities in the logical coordinates, not in the unit cell)
    x_logical = mesh._unit_hypercube_to_cell(i, y[scimba.xp.newaxis, :])[0]

    def logical_to_physical(z):
        return mesh.mapping.local_mapping(z[scimba.xp.newaxis, :])[0]

    jac = scimba.jacfwd(logical_to_physical)(x_logical)
    return phi / scimba.xp.abs(scimba.xp.linalg.det(jac))


def local_bspline_l2_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int | tuple[int, ...],
    regularity: int | tuple[int, ...],
    out_dim: int,
    normalisation: str = "b",
) -> scimba.xp.ndarray:
    """:func:`local_bspline_l2_basis_by_logical` at a physical point.

    Args:
        coords: Physical coordinates of one point, ``(dim,)``.
        i: Cell index.
        mesh: The mesh.
        order: Degree ``p`` of the H1 member.
        regularity: Continuity ``r`` of the H1 member.
        out_dim: Number of PDE unknowns (1).
        normalisation: ``"b"`` or ``"d"``.

    Returns:
        ``(prod(p_d), out_dim)``.
    """
    x_ref, _ = _unit_point(coords, i, mesh)
    return local_bspline_l2_basis_by_logical(
        x_ref, i, mesh, order, regularity, out_dim, normalisation
    )


local_bspline_l2_basis_by_logical.cell_family = BSplineL2Cells


def local_lagrange_basis_by_logical(
    y: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    out_dim: int,
    eval_form: str | None = None,
) -> scimba.xp.ndarray:
    """The Lagrange basis at a unit-cell point, with no inverse map.

    Equal to :func:`local_lagrange_basis` when ``y = F^-1(coords)``.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index (unused; kept for the ``local_basis`` signature).
        mesh: The mesh, for ``dim``.
        order: Polynomial degree k.
        out_dim: Number of PDE unknowns.
        eval_form: Which of the three 1D forms to use; see
            :func:`local_lagrange_basis`.

    Returns:
        Array of shape ``((k+1)^dim, out_dim)``.
    """
    return lagrange.tensor_table(
        y,
        order=int(order),
        dim=int(mesh.dim),
        out_dim=int(out_dim),
        form=lagrange.checked_form(eval_form),
    )


class LagrangeCells:
    """The cells of :func:`local_lagrange_basis_by_logical` as one family.

    The nodal functions on the unit cell are the same in every cell: no
    per-cell data (an empty array per cell), every cell of every patch of
    one degree evaluated by :meth:`evaluate_cell` (meshes/cell_family.py).
    """

    @staticmethod
    def key(mesh: Mesh, order: int, out_dim: int, eval_form: Any = None) -> tuple:
        """``(LagrangeCells, dim, k, out_dim, form)``."""
        form = lagrange.checked_form(eval_form)
        return (LagrangeCells, int(mesh.dim), int(order), int(out_dim), form)

    @staticmethod
    def parameters(
        mesh: Mesh, order: int, out_dim: int, eval_form: Any = None
    ) -> np.ndarray:
        """``(n_cells, 0)``: nothing per cell."""
        return np.zeros((int(np.prod(np.atleast_1d(mesh.n_cells))), 0))

    @staticmethod
    def evaluate_cell(key: tuple, params: Any, y: Any) -> Any:
        """The cell's functions at a unit-cell point, ``((k+1)^dim, out_dim)``."""
        _, dim, order, out_dim, form = key
        return lagrange.tensor_table(
            y, order=order, dim=dim, out_dim=out_dim, form=form
        )


local_lagrange_basis_by_logical.cell_family = LagrangeCells


def local_lagrange_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    out_dim: int,
    eval_form: str | None = None,
) -> scimba.xp.ndarray:
    """Tensor-product Lagrange basis functions on d-dimensional hypercube cells.

    Q_k with ``(k+1)^d`` equispaced nodes, in
    ``itertools.product(range(k+1), repeat=dim)`` order.

    Args:
        coords: Physical coordinates of a single point, shape (dim,).
        i: Index of the cell.
        mesh: The Mesh object.
        order: Polynomial order k.
        out_dim: Output dimension (number of PDE unknowns).
        eval_form: How the 1D factors are evaluated: ``"axpy"`` (unrolled
            multiply-adds) or ``"dot"`` (``dot_general``). Same values;
            default from :func:`scimba_jax.lagrange.default_form`.

    Returns:
        Array of shape ``((k+1)^dim, out_dim)``, repeated per unknown.
    """
    x_ref, _ = _unit_point(coords, i, mesh)
    return local_lagrange_basis_by_logical(x_ref, i, mesh, order, out_dim, eval_form)


@functools.lru_cache(maxsize=None)
def _lagrange_closures(order: int, out_dim: int, eval_form: str | None) -> tuple:
    """``(local, by_logical)`` plain functions, one pair per key (stable identity)."""
    kw = dict(order=order, out_dim=out_dim)
    if eval_form is not None:
        kw["eval_form"] = eval_form
    return (
        lambda y, i, m: local_lagrange_basis(y, i, m, **kw),
        lambda y, i, m: local_lagrange_basis_by_logical(y, i, m, **kw),
    )


def lagrange_basis(
    mesh: Mesh,
    order: int,
    out_dim: int = 1,
    basis_type: str = "scalar",
    by_logical: bool = True,
    eval_form: str | None = None,
    value_equal: bool = False,
) -> Any:
    """The tensor Lagrange ``Q_order`` basis on a mesh, as an ``AnalyticBasis``.

    The plain construction from :func:`local_lagrange_basis` and its
    ``_by_logical`` twin.

    Args:
        mesh: A structured or unstructured mesh of hypercube cells.
        order: Polynomial degree ``k``.
        out_dim: Number of PDE unknowns.
        basis_type: ``"scalar"``, ``"vec"`` or ``"field"`` (``AnalyticBasis``).
        by_logical: Also give ``local_basis_by_logical`` (no inverse map at
            the quadrature points).
        eval_form: One of :data:`scimba_jax.lagrange.FORMS`; per device when
            None.
        value_equal: Wrap the functions in :class:`LocalBasis` (equal by
            value, a cell family, a sum-factorisation plan). False gives one
            shared plain function per ``(order, out_dim, eval_form)``, which
            the fast paths treat as an opaque ``lambda``.

    Returns:
        An ``AnalyticBasis`` with ``(k+1)^dim`` local functions.
    """
    from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis

    order, out_dim = int(order), int(out_dim)
    form = None if eval_form is None else lagrange.checked_form(eval_form)
    if value_equal:
        params = dict(order=order, out_dim=out_dim)
        if form is not None:
            params["eval_form"] = form
        local = LocalBasis(local_lagrange_basis, **params)
        logical = LocalBasis(local_lagrange_basis_by_logical, **params)
    else:
        local, logical = _lagrange_closures(order, out_dim, form)
    return AnalyticBasis(
        nb_basis=(order + 1) ** int(mesh.dim),
        out_dim=out_dim,
        mesh=mesh,
        basis_type=basis_type,
        local_basis=local,
        local_basis_by_logical=logical if by_logical else None,
    )


def lagrange_space(
    mesh: Mesh,
    order: int,
    out_dim: int = 1,
    basis_type: str = "scalar",
    nb_variables: int | None = None,
    by_logical: bool = True,
    eval_form: str | None = None,
    value_equal: bool = False,
    **variables_kwargs: Any,
) -> Any:
    """A nodal ``Q_order`` space: :func:`lagrange_basis` in a ``VariablesFE``.

    Built as ``spline_multipatch.spline_derham_space`` builds a spline member.

    Args:
        mesh: A structured or unstructured mesh of hypercube cells.
        order: Polynomial degree ``k``.
        out_dim: Number of PDE unknowns.
        basis_type: ``"scalar"``, ``"vec"`` or ``"field"``.
        nb_variables: ``VariablesFE.nb_variables``; ``out_dim`` when None.
        by_logical: See :func:`lagrange_basis`.
        eval_form: See :func:`lagrange_basis`.
        value_equal: See :func:`lagrange_basis`.
        **variables_kwargs: Passed to ``VariablesFE`` (``dof_map``,
            ``post_processing``, ``mass``, ...).

    Returns:
        A ``VariablesFE``.
    """
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    basis = lagrange_basis(
        mesh, order, out_dim, basis_type, by_logical, eval_form, value_equal
    )
    nb_variables = int(out_dim) if nb_variables is None else int(nb_variables)
    return VariablesFE(basis=basis, nb_variables=nb_variables, **variables_kwargs)


def _shifted_legendre(degree: int) -> np.ndarray:
    """Monomial coefficients of ``P_degree(2t - 1)`` on ``[0, 1]``."""
    return (
        np.polynomial.Legendre.basis(degree, domain=[0.0, 1.0])
        .convert(kind=np.polynomial.Polynomial)
        .coef
    )


def _vector_span_degrees(order: int, dim: int, kind: str) -> list[tuple[int, ...]]:
    """Number of monomials per direction of each component's tensor block."""
    own, other = (order + 2, order + 1) if kind == "rt" else (order + 1, order + 2)
    return [tuple(own if d == c else other for d in range(dim)) for c in range(dim)]


def _vector_span(order: int, dim: int, kind: str) -> list[tuple[int, ...]]:
    """Spanning set as ``(component, exponent_0, ..., exponent_{dim-1})``."""
    span = []
    for c, counts in enumerate(_vector_span_degrees(order, dim, kind)):
        span += [(c, *e) for e in itertools.product(*(range(n) for n in counts))]
    return span


def _integral(exponent: int, weight: np.ndarray) -> float:
    """``int_0^1 t^exponent w(t) dt`` for w given in monomial coefficients."""
    return sum(c / (exponent + m + 1) for m, c in enumerate(weight))


def _moment_row(
    span: list, component: int, fixed: dict, degrees: dict, scale: float = 1.0
) -> np.ndarray:
    """One DOF applied to every spanning monomial."""
    row = np.zeros(len(span))
    weights = {d: _shifted_legendre(j) for d, j in degrees.items()}
    for col, (comp, *exponents) in enumerate(span):
        if comp != component:
            continue
        value = scale
        for d, coord in fixed.items():
            value = value * coord ** exponents[d]
        for d in sorted(weights):
            value = value * _integral(exponents[d], weights[d])
        row[col] = value
    return row


def rt_moments(order: int, dim: int) -> Iterator[tuple[int, dict, dict, float]]:
    """RT_k DOFs: outward face fluxes, then interior moments.

    Each DOF is ``scale`` times the moment of one component of the reference
    field, over the entity where the ``fixed`` coordinates hold, against the
    shifted Legendre polynomials of the ``degrees``.

    Args:
        order: Polynomial degree k.
        dim: 2 or 3.

    Yields:
        tuple[int, dict, dict, float]: ``(component, {axis: coordinate}, {axis:
            degree}, scale)`` per DOF.
    """
    for axis in range(dim):
        tangential = [d for d in range(dim) if d != axis]
        for coord, normal in ((0.0, -1.0), (1.0, 1.0)):
            for j in itertools.product(range(order + 1), repeat=dim - 1):
                yield axis, {axis: coord}, dict(zip(tangential, j)), normal
    for c in range(dim):
        counts = [order if d == c else order + 1 for d in range(dim)]
        for j in itertools.product(*(range(n) for n in counts)):
            yield c, {}, dict(enumerate(j)), 1.0


def nedelec_moments(order: int, dim: int) -> Iterator[tuple[int, dict, dict, float]]:
    """Nedelec_k DOFs on the hexahedron: edges, faces, interior.

    Args:
        order: Polynomial degree k.
        dim: 3 (in 2D the element is the rotated RT one).

    Yields:
        tuple[int, dict, dict, float]: As :func:`rt_moments`.
    """
    for a in range(dim):
        b, c = (d for d in range(dim) if d != a)
        for s_b, s_c in itertools.product((0.0, 1.0), repeat=2):
            for j in range(order + 1):
                yield a, {b: s_b, c: s_c}, {a: j}, 1.0
    for axis in range(dim):
        t1, t2 = (d for d in range(dim) if d != axis)
        for coord in (0.0, 1.0):
            for comp in (t1, t2):
                counts = (order + 1, order) if comp == t1 else (order, order + 1)
                for i, j in itertools.product(range(counts[0]), range(counts[1])):
                    yield comp, {axis: coord}, {t1: i, t2: j}, 1.0
    for comp in range(dim):
        counts = [order + 1 if d == comp else order for d in range(dim)]
        for j in itertools.product(*(range(n) for n in counts)):
            yield comp, {}, dict(enumerate(j)), 1.0


@functools.lru_cache(maxsize=16)
def _vector_coefficients(order: int, dim: int, kind: str) -> tuple[tuple, np.ndarray]:
    """Shape functions of RT_k or Nedelec_k on the reference hypercube, by duality."""
    span = _vector_span(order, dim, kind)
    moments = rt_moments if kind == "rt" else nedelec_moments
    dof_matrix = np.stack([_moment_row(span, *m) for m in moments(order, dim)])
    # sigma_m(phi_i) = delta_mi gives C V^T = I: C is the inverse transposed.
    return tuple(span), np.linalg.inv(dof_matrix).T


def rt_dof_layout(order: int, dim: int = 2) -> "DofLayout":
    """The DOF split of RT_k on a quadrilateral or a hexahedron.

    ``(k+1)^(dim-1)`` per face, ``dim k (k+1)^(dim-1)`` inside.

    Args:
        order: Polynomial degree k.
        dim: 2 (quadrilateral) or 3 (hexahedron).

    Returns:
        The layout to hand to the basis, whose total is ``dim (k+2) (k+1)^(dim-1)``.
    """
    from scimba_jax.linear_approximation.basis.dof_map import DofLayout

    per_face = (order + 1) ** (dim - 1)
    return DofLayout(per_face=per_face, per_cell=dim * order * per_face)


def nedelec_dof_layout(order: int, dim: int = 2) -> "DofLayout":
    """The DOF split of Nédélec_k (first kind).

    In 2D the same as RT_k (edges are faces, the elements a quarter turn
    apart). On the hexahedron: ``k+1`` per edge, ``2k(k+1)`` per face,
    ``3k^2(k+1)`` inside, total ``3(k+1)(k+2)^2``.

    Args:
        order: Polynomial degree k.
        dim: 2 or 3.

    Returns:
        The layout to hand to the basis.
    """
    if dim == 2:
        return rt_dof_layout(order)
    from scimba_jax.linear_approximation.basis.dof_map import DofLayout

    return DofLayout(
        per_edge=order + 1,
        per_face=2 * order * (order + 1),
        per_cell=3 * order * order * (order + 1),
    )


@functools.partial(scimba.jit, static_argnames=("order", "kind"))
def _reference_vector_shape_functions(
    x_ref: scimba.xp.ndarray, order: int, kind: str = "rt"
) -> scimba.xp.ndarray:
    """RT_k (or 3D Nedelec_k) shape functions at ``x_ref``, shape ``(n, dim)``."""
    dim = x_ref.shape[0]
    span, coefficients = _vector_coefficients(order, dim, kind)

    # Powers by repeated multiplication (the shared rule of the bases).
    powers = [[scimba.xp.ones_like(x_ref[d])] for d in range(dim)]
    for d in range(dim):
        for _ in range(order + 1):
            powers[d].append(powers[d][-1] * x_ref[d])
    powers = [scimba.xp.stack(p) for p in powers]  # dim x (k+2,)

    components, start = [], 0
    for counts in _vector_span_degrees(order, dim, kind):
        block = outer_table([powers[d][: counts[d]] for d in range(dim)])
        stop = start + block.shape[0]
        components.append(scimba.xp.asarray(coefficients[:, start:stop]) @ block)
        start = stop
    return scimba.xp.stack(components, axis=-1)


def _reference_nedelec_shape_functions(
    x_ref: scimba.xp.ndarray, order: int
) -> scimba.xp.ndarray:
    """Nedelec_k shape functions at ``x_ref``, shape ``(n, dim)``."""
    if x_ref.shape[0] == 3:
        return _reference_vector_shape_functions(x_ref, order, kind="nedelec")
    rt_hat = _reference_vector_shape_functions(x_ref, order)
    return scimba.xp.stack([-rt_hat[:, 1], rt_hat[:, 0]], axis=-1)


def local_rt_basis(
    coords: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """Raviart-Thomas RT_k shape functions on a quadrilateral or hexahedral cell.

    One scalar DOF per face moment (faces ``(-x, +x, -y, +y[, -z, +z])``, each
    normalised on the cell's outward normal), then the interior moments;
    contravariant Piola ``(1/|det J|) J phi_hat`` with ``J`` differentiated
    (``|det J|``: unit outward flux on a reflected cell too).

    Args:
        coords: Physical coordinates of a single point, shape (dim,).
        i: Index of the cell.
        mesh: The Mesh object, 2D or 3D.
        order: Polynomial degree k of the element.
        out_dim: Output dimension; must equal ``mesh.dim`` (a field basis).

    Returns:
        Array of shape ``(dim (k+2) (k+1)^(dim-1), out_dim)``:
        ``(k+1)^(dim-1)`` per face, the rest interior to the cell.
    """
    x_ref, _ = _unit_point(coords, i, mesh)
    return local_rt_basis_by_logical(x_ref, i, mesh, order, out_dim)


def local_nedelec_basis(
    coords: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """Nédélec (edge, first kind) shape functions on a quadrilateral or hexahedron.

    2D: RT rotated by a quarter turn (``R(a, b) = (-b, a)``), glued by the same
    :class:`FaceDofMap`. 3D: edge, face and interior moments (see
    ``nedelec_moments``), glued by :class:`EdgeDofMap`. Mapped by the
    covariant Piola ``J^{-T} phi_hat``.

    Args:
        coords: Physical coordinates of a single point, shape (dim,).
        i: Index of the cell.
        mesh: The Mesh object, 2D or 3D.
        order: Polynomial degree k of the element.
        out_dim: Output dimension; must equal ``mesh.dim`` (a field basis).

    Returns:
        2D: ``(2(k+1)(k+2), 2)``, ``k+1`` per edge ``(-x, +x, -y, +y)``, then the
        interior ones. 3D: ``(3(k+1)(k+2)^2, 3)``, edges, faces, interior.
    """
    x_ref, _ = _unit_point(coords, i, mesh)
    return local_nedelec_basis_by_logical(x_ref, i, mesh, order, out_dim)


def _unit_point(coords: scimba.xp.ndarray, i: Any, mesh: Mesh) -> tuple:
    """``(x_ref, x_logical)`` of one physical point in cell ``i``."""
    x_logical = mesh.mapping.local_inverse_mapping(coords[scimba.xp.newaxis, :])[0]
    return mesh._cell_to_unit_hypercube(i, x_logical), x_logical


def _piola(phi_hat: scimba.xp.ndarray, jac: scimba.xp.ndarray, kind: str) -> Any:
    """Contravariant (``"hdiv"``) or covariant Piola map, square or surface ``J``."""
    square = jac.shape[0] == jac.shape[1]
    if kind == "hdiv":
        # |det J|: unit flux out of the PHYSICAL cell, also on a reflected one
        # (NOTES, 2026-10-12); a surface cell divides by its area density.
        if square:
            return (phi_hat @ jac.T) / scimba.xp.abs(scimba.xp.linalg.det(jac))
        return (phi_hat @ jac.T) / scimba.xp.sqrt(scimba.xp.linalg.det(jac.T @ jac))
    if square:
        return phi_hat @ scimba.xp.linalg.inv(jac)
    # A surface cell: J (J^T J)^-1 v_hat, tangent to the surface (J^-T v_hat if square).
    return phi_hat @ scimba.xp.linalg.solve(jac.T @ jac, jac.T)


def _cell_jacobian(y: scimba.xp.ndarray, i: int, mesh: Mesh) -> scimba.xp.ndarray:
    """Jacobian of unit cell -> physical, at a unit-cell point. Forward only."""

    def reference_to_physical(x_hat):
        x_local = mesh._unit_hypercube_to_cell(i, x_hat[scimba.xp.newaxis, :])
        return mesh.mapping.local_mapping(x_local)[0]

    return scimba.jacfwd(reference_to_physical)(y)


def local_l2_piola_basis_by_logical(
    y: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """``DQ_k`` mapped as a density, ``phi_hat / |det J|``, at a unit-cell point.

    The ``L^2`` space of the de Rham complex on curved cells (the "L2 Piola"
    map, option 1 of Shipton, Gibson and Cotter 2018): the divergence of the
    contravariant Piola map is ``div_hat v_hat / |det J|``, so ``div RT_k`` lies
    in this space exactly, where ``DQ_k`` composed with the cell map holds it
    only on affine cells. An option: the composed ``DQ_k`` stays the default.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index.
        mesh: The mesh (plane: square cell Jacobian).
        order: Polynomial degree k.
        out_dim: Number of PDE unknowns.

    Returns:
        Array of shape ``((k+1)^dim, out_dim)``.
    """
    phi = local_lagrange_basis_by_logical(y, i, mesh, order, out_dim)
    return phi / scimba.xp.abs(scimba.xp.linalg.det(_cell_jacobian(y, i, mesh)))


def local_l2_piola_basis(
    coords: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """:func:`local_l2_piola_basis_by_logical` at a physical point.

    Args:
        coords: Physical coordinates of a single point, shape (dim,).
        i: Index of the cell.
        mesh: The mesh.
        order: Polynomial degree k.
        out_dim: Number of PDE unknowns.

    Returns:
        Array of shape ``((k+1)^dim, out_dim)``.
    """
    x_ref, _ = _unit_point(coords, i, mesh)
    return local_l2_piola_basis_by_logical(x_ref, i, mesh, order, out_dim)


def local_rt_basis_by_logical(
    y: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """Raviart-Thomas at a unit-cell point, with no inverse map.

    Same as :func:`local_rt_basis` when ``y`` is the reference point.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index.
        mesh: The mesh.
        order: Polynomial degree k.
        out_dim: The dimension of the points (ambient on a surface).

    Returns:
        ``(nb_dofs, out_dim)``.
    """
    _check_vector_element(mesh, out_dim, "local_rt_basis_by_logical")
    phi_hat = _reference_vector_shape_functions(y, order)  # (nb_dofs, dim)
    return _piola(phi_hat, _cell_jacobian(y, i, mesh), "hdiv")


def local_nedelec_basis_by_logical(
    y: scimba.xp.ndarray, i: int, mesh: Mesh, order: int, out_dim: int
) -> scimba.xp.ndarray:
    """Nédélec at a unit-cell point, with no inverse map (covariant Piola).

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Cell index.
        mesh: The mesh.
        order: Polynomial degree k.
        out_dim: Must equal ``mesh.dim``.

    Returns:
        ``(nb_dofs, dim)``.
    """
    _check_vector_element(mesh, out_dim, "local_nedelec_basis_by_logical")
    n_hat = _reference_nedelec_shape_functions(y, order)
    return _piola(n_hat, _cell_jacobian(y, i, mesh), "hcurl")


def _check_vector_element(mesh: Mesh, out_dim: int, name: str) -> None:
    """The two conditions a vector element imposes on the space it is built on."""
    if mesh.dim not in (2, 3):
        raise NotImplementedError(
            f"{name} is implemented in 2D and 3D only, got dim={mesh.dim}."
        )
    ambient = getattr(mesh, "ambient_dim", None) or mesh.dim
    if out_dim != ambient:
        raise ValueError(
            f"out_dim ({out_dim}) must equal the dimension of the points ({ambient}): "
            f"{name} shape functions are vector-valued."
        )


def fourier_mode_count(modes: tuple[int, ...]) -> int:
    """Number of real Fourier functions for the toroidal numbers ``modes``.

    Args:
        modes: Non-negative toroidal mode numbers, each listed once.

    Returns:
        One function for ``n = 0`` (the constant), two (cos, sin) otherwise.
    """
    return sum(1 if int(n) == 0 else 2 for n in modes)


def local_fourier_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    modes: tuple[int, ...],
    out_dim: int,
    axis: int = 0,
) -> scimba.xp.ndarray:
    """Real Fourier modes of an angle: ``1, cos(n phi), sin(n phi)``.

    A global basis of the periodic direction: one cell spans the whole period
    and ``i`` is unused. Functions in the order of ``modes``, the constant
    alone for ``n = 0``, ``cos`` then ``sin`` otherwise. Any list of toroidal
    numbers (``(0, 1, 2)``, ``(0, 2, 4)``...).

    Args:
        coords: Physical coordinates of a single point; ``coords[axis]`` is the
            angle, in radians.
        i: Index of the cell (unused: the modes are global).
        mesh: The mesh (unused).
        modes: Non-negative toroidal mode numbers, each listed once.
        out_dim: Output dimension (number of PDE unknowns).
        axis: Which coordinate is the angle.

    Returns:
        Array of shape ``(fourier_mode_count(modes), out_dim)``, repeated per
        unknown.
    """
    del i, mesh
    phi = coords[axis]
    values = []
    for n in modes:
        if int(n) == 0:
            values.append(scimba.xp.ones_like(phi))
        else:
            values.append(scimba.xp.cos(n * phi))
            values.append(scimba.xp.sin(n * phi))
    stacked = scimba.xp.stack(values)
    return scimba.xp.repeat(stacked[:, scimba.xp.newaxis], out_dim, axis=-1)


def local_fourier_basis_by_logical(
    y: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    modes: tuple[int, ...],
    out_dim: int,
    axis: int = 0,
) -> scimba.xp.ndarray:
    """The Fourier modes at a unit-cell point of the angle mesh.

    Equal to :func:`local_fourier_basis` at ``F(y)``: the angle's map is
    explicit, so the logical evaluation just applies it. What a product with
    a section that has no closed-form inverse needs from this factor.

    Args:
        y: Unit-cell coordinates of one point, ``(dim,)``.
        i: Index of the cell.
        mesh: The angle mesh.
        modes: Non-negative toroidal mode numbers, each listed once.
        out_dim: Output dimension (number of PDE unknowns).
        axis: Which coordinate is the angle.

    Returns:
        Array of shape ``(fourier_mode_count(modes), out_dim)``.
    """
    coords = mesh._cell_forward(i)(y)
    return local_fourier_basis(coords, i, mesh, modes, out_dim, axis)
