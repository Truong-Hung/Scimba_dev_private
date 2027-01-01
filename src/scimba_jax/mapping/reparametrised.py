"""Piecewise-affine reparametrisation of a patch map (non-uniform knots).

A spline patch has a map ``F`` of the spline parameter ``u`` in ``[0, 1]^d``
and, per direction, increasing breaks ``b_0 = 0 < ... < b_n = 1``. The mesh of
the patch keeps a UNIFORM logical grid ``y`` (``n`` equal cells, every fast
path of ``Mesh`` untouched), and the breaks enter through ``u = phi(y)``,
the piecewise-affine map with ``phi(k / n) = b_k``. The mesh map is then
``F o phi`` (:class:`ReparametrisedMapping`): each cell is affine in ``phi``,
so quadrature, ``det J`` and the face pairing are exact.

The breaks are DYNAMIC leaves (plan P3, item 6): two patches whose breaks
differ by their values only (same cell counts, same caps) have one treedef,
so the programs that read their geometry or their spline functions compile
once for all of them, and once for every rebuild with new breaks. The
structure stays static: the number of cells per axis (the leaf shapes) and
the continuity caps (they change the knot pattern). The host readers (DOF
maps, knot vectors, projections, the cell family's rows) take numpy copies
(:func:`mesh_breaks`); traced code reads the leaves (:func:`mesh_break_leaves`)
and evaluates the B-splines by Cox-de Boor on the traced knots
(``splines.cell_rows``).

``phi`` is written with ``searchsorted`` and gathers (no ``interp``, which the
torch layer lacks), so it differentiates and vmaps on both backends.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def uniform_breaks(breaks: Any) -> bool:
    """Whether the breaks are exactly ``np.linspace(0, 1, n + 1)``.

    Args:
        breaks: Increasing break points.

    Returns:
        True when the reparametrisation is the identity.
    """
    breaks = np.asarray(breaks, dtype=float)
    return bool(np.array_equal(breaks, np.linspace(0.0, 1.0, len(breaks))))


def _phi(y: NDARRAY_TYPE, breaks: np.ndarray) -> NDARRAY_TYPE:
    """``u = phi(y)`` for one axis (array in, array out)."""
    n = len(breaks) - 1
    table = scimba.xp.asarray(breaks)
    cell = scimba.xp.clip(
        scimba.xp.floor(y * n).astype(int), 0, n - 1
    )  # the cell is constant: the derivative is the slope
    local = y * n - cell
    return table[cell] + local * (table[cell + 1] - table[cell])


def _phi_inverse(u: NDARRAY_TYPE, breaks: np.ndarray) -> NDARRAY_TYPE:
    """``y = phi^-1(u)`` for one axis."""
    n = len(breaks) - 1
    table = scimba.xp.asarray(breaks)
    cell = scimba.xp.clip(scimba.xp.searchsorted(table, u, side="right") - 1, 0, n - 1)
    return (cell + (u - table[cell]) / (table[cell + 1] - table[cell])) / n


class ReparametrisedMapping(ScimbaPytree):
    """The map ``F o phi`` of a patch with non-uniform breaks.

    An element of a :class:`Mapping`.

    A patch may also lower the continuity of its spline spaces at some of its
    breaks (``caps``): a C^0 line through the patch, which a T-junction of a
    multipatch mesh needs at the end of an interface segment (plan, P3). The
    caps are part of the knot vectors, so they travel with the breaks; the
    map itself does not read them.

    Args:
        base: The patch map ``F`` (an ``InvertibleFunction``, a quad mapping:
            anything with ``__call__`` and ``backward``).
        breaks: One increasing break vector per direction, ``(n_d + 1,)``
            each, from 0 to 1.
        caps: ``None``, or per direction ``None`` or an int array of the
            ``n_d - 1`` interior breaks: the highest continuity of the spline
            spaces there (``0``: a C^0 line; a large value: no cap). The H1
            regularity at break ``k`` is ``min(r, caps[k])``; a reduced
            (degree ``p - 1``) factor has one less.

    Raises:
        ValueError: If the breaks do not increase or do not span ``[0, 1]``,
            or a cap vector does not match its breaks.
    """

    base: Any = None

    def __init__(self, base: Any, breaks: Any, caps: Any = None):
        self.base = base
        checked = []
        for b in breaks:
            b = np.asarray(b, dtype=float)
            if b.ndim != 1 or b.size < 2 or np.any(np.diff(b) <= 0):
                raise ValueError("each break vector must be strictly increasing.")
            if b[0] != 0.0 or b[-1] != 1.0:
                raise ValueError("the breaks must span [0, 1] in every direction.")
            checked.append(b)
        # caps first, on the host values: static (they are the knot pattern)
        self.caps = _checked_caps(caps, tuple(checked))
        # dynamic leaves: patches that differ by their break values share a
        # treedef, hence their compiled programs (module docstring)
        self.breaks = tuple(scimba.xp.asarray(b) for b in checked)

    def phi(self, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Image of a point of the uniform grid in the spline parameter, ``(dim,)``.

        Args:
            y: Point of the uniform logical grid.

        Returns:
            The point of the spline parameter.
        """
        return scimba.xp.stack(
            [_phi(y[d], b) for d, b in enumerate(self.breaks)], axis=-1
        )

    def phi_inverse(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Preimage of a point of the spline parameter in the uniform grid, ``(dim,)``.

        Args:
            u: Point of the spline parameter.

        Returns:
            The point of the uniform logical grid.
        """
        return scimba.xp.stack(
            [_phi_inverse(u[d], b) for d, b in enumerate(self.breaks)], axis=-1
        )

    def __call__(self, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``F(phi(y))``."""
        return self.base(self.phi(y))

    def forward(self, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``F(phi(y))`` (the :class:`_QuadMapping` name)."""
        return self(y)

    def backward(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``phi^-1(F^-1(x))``."""
        return self.phi_inverse(self.base.backward(x))

    inverse = backward

    def jets(self, y: NDARRAY_TYPE, n_deriv: int = 1) -> NDARRAY_TYPE:
        """``d^alpha (F o phi)`` at points of the uniform logical grid.

        The convention of the field mappings (``FieldPatchMapping.jets``), so
        the cell family reads the geometry of a reparametrised patch as it
        reads a field patch (``meshes/cell_family.py``). Forward-mode
        derivatives of ``F o phi`` (``phi`` is affine on each cell, so the
        points must not sit on a break). Concrete points go through one
        compiled call on a batch padded to a few sizes
        (``utils/padded_batch.py``), shared by every patch of one treedef.

        Args:
            y: ``(m, d)`` logical points.
            n_deriv: Highest derivative order per direction.

        Returns:
            ``(n_deriv + 1,) * d + (m, d_phys)``: entry ``[a_1, ..., a_d]`` is
            ``d^(a_1 + ... + a_d) x / dy_1^a_1 ... dy_d^a_d``.
        """
        from scimba_jax.utils.padded_batch import (
            bucket,
            cut_axis,
            is_concrete,
            pad_axis,
        )

        m = int(y.shape[0])
        dim = len(self.breaks)
        if m and is_concrete(self, y):
            if callable(getattr(self.base, "jets", None)):
                return self._chained_jets(np.asarray(y, dtype=float), int(n_deriv))
            out = _jets(self, scimba.xp.asarray(pad_axis(y, bucket(m))), int(n_deriv))
            return cut_axis(out, m, axis=dim)
        return _jets_body(self, y, int(n_deriv))

    def _chained_jets(self, y: np.ndarray, n_deriv: int) -> NDARRAY_TYPE:
        """:meth:`jets` on concrete points through the base map's own ``jets``.

        ``phi`` is affine on each cell with a diagonal Jacobian, so
        ``d^alpha (F o phi) = prod_a phi_a'^alpha_a (d^alpha F)(phi(y))``: the
        base's jets at ``u = phi(y)`` (host), scaled by the cell slopes. A field
        map evaluates them through its padded program, so patches of unequal
        sizes or breaks share it (``F o phi`` traced as a whole compiled one
        program per patch: 99 s of a JET H(curl) container set-up).
        """
        u, slopes = [], []
        for d, b in enumerate(self.breaks):
            b = np.asarray(b)
            n = len(b) - 1
            cell = np.clip(np.floor(y[:, d] * n).astype(int), 0, n - 1)
            local = y[:, d] * n - cell
            u.append(b[cell] + local * (b[cell + 1] - b[cell]))
            slopes.append(n * (b[cell + 1] - b[cell]))
        out = np.array(self.base.jets(scimba.xp.asarray(np.stack(u, 1)), n_deriv))
        for alpha in np.ndindex(*((n_deriv + 1,) * len(slopes))):
            scale = np.ones(y.shape[0])
            for d, a in enumerate(alpha):
                scale = scale * slopes[d] ** a
            out[alpha] *= scale[:, None]
        return scimba.xp.asarray(out)


def _jets_body(mapping: Any, y: Any, n_deriv: int) -> Any:
    """The work of :meth:`ReparametrisedMapping.jets` (traceable)."""
    xp = scimba.xp
    dim = len(mapping.breaks)
    top = n_deriv * dim
    tensors = [scimba.vmap(mapping)(y)]  # (m, D), then (m, D, d, ..., d)
    f = mapping
    for _ in range(top):
        f = scimba.jacfwd(f)
        tensors.append(scimba.vmap(f)(y))
    entries = []
    for alpha in np.ndindex(*((n_deriv + 1,) * dim)):
        axes = [a for a in range(dim) for _ in range(alpha[a])]
        entries.append(tensors[len(axes)][(slice(None), slice(None), *axes)])
    out = xp.stack(entries)
    return xp.reshape(out, (n_deriv + 1,) * dim + tuple(out.shape[1:]))


_jets = functools.partial(scimba.jit, static_argnums=(2,))(_jets_body)


def mesh_break_leaves(mesh: Any) -> tuple | None:
    """The break leaves of a reparametrised mesh (possibly traced), else ``None``.

    Args:
        mesh: A mesh (reads ``mesh.mapping``).

    Returns:
        One break vector per direction, as backend arrays, or ``None``.
    """
    mapping = getattr(mesh, "mapping", None)
    for element in getattr(mapping, "mappings", ()):
        if isinstance(element, ReparametrisedMapping):
            return element.breaks
    return None


def _checked_caps(caps: Any, breaks: tuple) -> tuple | None:
    """Per axis ``None`` or an int array of the interior breaks; ``None`` if no cap."""
    if caps is None:
        return None
    out = []
    for c, b in zip(caps, breaks):
        if c is None:
            out.append(None)
            continue
        c = np.asarray(c, dtype=np.int64).reshape(-1)
        if c.shape != (len(b) - 2,):
            raise ValueError(
                f"a cap vector has {c.size} entries for {len(b) - 2} interior breaks."
            )
        out.append(c if np.any(c < NO_CAP) else None)
    return tuple(out) if any(c is not None for c in out) else None


#: The cap of a break that lowers nothing.
NO_CAP = 1 << 20


def reparametrise(mapping: Any, breaks: Any, caps: Any = None) -> Mapping:
    """The patch map ``F o phi`` as a :class:`Mapping`, or ``F`` itself when uniform.

    The reparametrisation is composed in front of the first element of the
    mapping (``F_n o ... o F_1 o phi``). When every break vector is exactly
    uniform the mapping is returned unchanged, so the uniform case keeps every
    bit of today's results (and its compiled programs).

    Args:
        mapping: A :class:`Mapping`, or a single element (``InvertibleFunction``,
            quad mapping).
        breaks: One break vector per direction, or ``None`` (identity).
        caps: Continuity caps per direction (see :class:`ReparametrisedMapping`),
            or ``None``. With caps the wrapper is kept even on uniform breaks.

    Returns:
        A :class:`Mapping`.
    """
    if not isinstance(mapping, Mapping):
        mapping = Mapping([mapping])
    if breaks is None:
        return mapping
    breaks = [np.asarray(b, dtype=float) for b in breaks]
    caps = _checked_caps(caps, tuple(breaks))
    if caps is None and all(uniform_breaks(b) for b in breaks):
        return mapping
    elements = list(mapping.mappings)
    elements[0] = ReparametrisedMapping(elements[0], breaks, caps)
    return Mapping(elements)


def mesh_breaks(mesh: Any) -> tuple[np.ndarray, ...] | None:
    """The breaks of a mesh whose map is reparametrised (host numpy), else ``None``.

    Host readers only (knot vectors, DOF tables, rows): the leaves must be
    concrete. Traced code reads :func:`mesh_break_leaves`.

    Args:
        mesh: A mesh (reads ``mesh.mapping``).

    Returns:
        One break vector per direction, or ``None`` for a uniform patch.
    """
    leaves = mesh_break_leaves(mesh)
    if leaves is None:
        return None
    return tuple(np.asarray(scimba.to_numpy(b), dtype=float) for b in leaves)


def mesh_caps(mesh: Any) -> tuple | None:
    """The continuity caps of a reparametrised mesh (per axis None or ints), or None.

    Args:
        mesh: A mesh (reads ``mesh.mapping``).

    Returns:
        The caps of its :class:`ReparametrisedMapping`, or ``None``.
    """
    mapping = getattr(mesh, "mapping", None)
    for element in getattr(mapping, "mappings", ()):
        if isinstance(element, ReparametrisedMapping):
            return element.caps
    return None


def graded_breaks(n_cells: int, grading: float = 1.0) -> np.ndarray:
    """Breaks ``g(k / n)`` of a smooth monotone grading ``g``, nested in ``n``.

    ``g(t) = (exp(a t) - 1) / (exp(a) - 1)`` with ``a = ln(grading)``: the
    last cell is ``grading`` times the first one in the limit of fine grids
    (the ratio of ``g'`` at 1 and 0). ``grading = 1`` is uniform. Because
    ``g`` is one function, the breaks of ``n`` cells are a subset of those
    of ``2 n``: a nested hierarchy.

    Args:
        n_cells: Cells.
        grading: Ratio ``g'(1) / g'(0)``, at least 1.

    Returns:
        ``(n_cells + 1,)`` increasing breaks from 0 to 1.
    """
    t = np.linspace(0.0, 1.0, n_cells + 1)
    if grading == 1.0:
        return t
    a = np.log(grading)
    out = np.expm1(a * t) / np.expm1(a)
    out[0], out[-1] = 0.0, 1.0
    return out
