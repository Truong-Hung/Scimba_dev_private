"""One family of cells: every cell of a block-structured mesh through one kernel.

Opt-in protocol, read by duck typing:

- the local basis (``trial_basis.local_basis_by_logical``) has
  ``cell_family_key(mesh)`` (a hashable key, its first item a class with a
  static ``evaluate_cell(key, params, y)`` and optionally ``piola(key)``)
  and ``cell_parameters(mesh)`` (``(n_cells, ...)`` numpy);
- the patch map (the single element of ``mesh.mapping``) has ``jets(y, order)``;
- the mesh evaluates its basis at unit-cell points (``wants_unit_cell_points``).

Anything else has no family: the callers keep their per-group path.
``CELL_BATCHING = "group"`` (or ``cell_batching="group"``) forces that path.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

import scimba

#: ``"auto"``: one kernel over all cells when the patches form one family;
#: ``"group"``: always the per-group path.
CELL_BATCHING = "auto"


class CellFamily(NamedTuple):
    """Every cell of a list of patch spaces, as one family.

    Args:
        key: The bases' common key (static).
        params: ``(n, ...)`` per cell, the basis's data.
        patch: ``(n,)`` the patch of each cell.
        dofs: ``(n, nb)`` its functions' rows in the patches' stacked DOFs
            (patch ``p``'s rows start at ``offsets[p]``).
        offsets: ``(n_patches + 1,)``.
        signs: ``(n, nb)`` orientation signs of a vector space, else None.
    """

    key: tuple
    params: np.ndarray
    patch: np.ndarray
    dofs: np.ndarray
    offsets: np.ndarray
    signs: np.ndarray | None = None


def _single_map(mesh: Any) -> Any:
    """The mesh's patch map when it composes one map, else None."""
    maps = getattr(getattr(mesh, "mapping", None), "mappings", None)
    return maps[0] if maps is not None and len(maps) == 1 else None


def cell_family(spaces: list, cell_batching: str | None = None) -> CellFamily | None:
    """The cells of patch spaces as one family, or None (the per-group path).

    Args:
        spaces: Per patch, a ``VariablesFE`` on a structured mesh.
        cell_batching: ``"auto"`` or ``"group"``; :data:`CELL_BATCHING` by
            default.

    Returns:
        The :class:`CellFamily`, or None when a basis or a map does not
        implement the protocol, or the keys differ.

    Raises:
        ValueError: For an unknown ``cell_batching``.
    """
    mode = CELL_BATCHING if cell_batching is None else cell_batching
    if mode not in ("auto", "group"):
        raise ValueError(f"cell_batching must be 'auto' or 'group', got {mode!r}")
    if mode == "group" or not spaces:
        return None
    # One patch shape: the per-group path is one program already.
    shapes = {
        (
            tuple(np.atleast_1d(v.mesh.n_cells)),
            scimba.tree_util.tree_structure(v.mesh.mapping),
            tuple(np.shape(a) for a in scimba.tree_util.tree_leaves(v.mesh.mapping)),
        )
        for v in spaces
    }
    if len(shapes) < 2:
        return None
    keys = set()
    for v in spaces:
        local = getattr(v.trial_basis, "local_basis_by_logical", None)
        if (
            getattr(v, "post_processing", None) is not None
            or not getattr(v.mesh, "wants_unit_cell_points", False)
            or v.test_basis is not v.trial_basis
            or not hasattr(_single_map(v.mesh), "jets")
            or not hasattr(local, "cell_family_key")
        ):
            return None
        keys.add(local.cell_family_key(v.mesh))
        if len(keys) > 1 or None in keys:
            return None
    params, patch, dofs, offsets, signs = [], [], [], [0], []
    for p, v in enumerate(spaces):
        params.append(v.trial_basis.local_basis_by_logical.cell_parameters(v.mesh))
        patch.append(np.full(params[-1].shape[0], p))
        dofs.append(np.asarray(v.connectivity) + offsets[-1])
        offsets.append(offsets[-1] + int(v.dofsl.shape[0]))
        if getattr(v, "signs", None) is not None:
            signs.append(np.asarray(scimba.to_numpy(v.signs), dtype=float))
    if signs and len(signs) != len(spaces):
        return None
    return CellFamily(
        keys.pop(),
        np.concatenate(params),
        np.concatenate(patch),
        np.concatenate(dofs),
        np.asarray(offsets),
        np.concatenate(signs) if signs else None,
    )


def piola(key: tuple) -> str | None:
    """The Piola map a family declares, or None for a scalar family.

    Args:
        key: The family's key.

    Returns:
        ``"covariant"``, ``"contravariant"``, ``"density"`` or None.
    """
    of = getattr(key[0], "piola", None)
    return None if of is None else of(key)


def lattice_jets(
    mapping: Any, n_cells: Any, y: np.ndarray, order: int = 1, centres: bool = False
) -> tuple:
    """``(x, J[, H])`` of ``mapping`` at ``y`` in every cell of an ``n_cells`` lattice.

    ``J``, ``H`` with respect to the unit-cell coordinates; ``centres`` appends
    the image of every cell centre, from the same ``jets`` call.
    """
    n_cells = tuple(int(n) for n in n_cells)
    d = len(n_cells)
    index = np.stack(np.unravel_index(np.arange(int(np.prod(n_cells))), n_cells), 1)
    size = np.asarray(n_cells, dtype=float)
    n, q = index.shape[0], y.shape[0]
    logical = ((index[:, None, :] + y[None, :, :]) / size).reshape(-1, d)
    if centres:
        logical = np.concatenate([logical, (index + 0.5) / size])
    jets = np.asarray(mapping.jets(scimba.xp.asarray(logical), order))

    def part(*axes: int) -> np.ndarray:
        e = tuple(sum(int(c == a) for a in axes) for c in range(d))
        return jets[e][: n * q] / np.prod([size[a] for a in axes])

    x = jets[(0,) * d]
    jac = np.stack([part(a) for a in range(d)], axis=-1).reshape(n, q, -1, d)
    out = (x[: n * q].reshape(n, q, -1), jac)
    if order == 2:
        hess = np.stack(
            [np.stack([part(a, b) for b in range(d)], axis=-1) for a in range(d)],
            axis=-2,
        )
        out += (hess.reshape(n, q, -1, d, d),)
    return out + (x[n * q :],) if centres else out


def cell_points(spaces: list, y: np.ndarray, order: int = 1) -> tuple:
    """``(x, J)`` (or ``(x, J, H)``) at the unit-cell points ``y`` of every cell.

    Read off each patch map's ``jets`` (numpy, kept on the mesh per ``y`` and
    order): ``x`` is ``(n, q, d_phys)``, ``J = dx / dy`` ``(n, q, d_phys, d)``,
    ``H = d^2 x / dy^2`` ``(n, q, d_phys, d, d)``, ``y`` the unit-cell
    coordinates (the cell's scale included).

    Args:
        spaces: The patch spaces of a :class:`CellFamily`.
        y: ``(q, d)`` unit-cell points.
        order: 1, or 2 for the second derivatives too (a Piola family's
            gradients).

    Returns:
        ``(x, J)`` or ``(x, J, H)``, the cells in the family's order.
    """
    y = np.asarray(y, dtype=float)
    slot = "_scimba_cell_points" if order == 1 else f"_scimba_cell_points{order}"
    parts = []
    for v in spaces:
        mesh, mapping = v.mesh, _single_map(v.mesh)
        coefficients = getattr(mapping, "coefficients", None)
        cached = mesh.__dict__.get(slot)
        if (
            cached is not None
            and cached[0] is mapping
            and cached[1] is coefficients
            and np.array_equal(cached[2], y)
        ):
            parts.append(cached[3:])
            continue
        found = lattice_jets(mapping, np.atleast_1d(mesh.n_cells), y, order)
        mesh.__dict__[slot] = (mapping, coefficients, y) + found
        parts.append(found)
    return tuple(np.concatenate(p) for p in zip(*parts))


def cell_basis(key: tuple, params: Any, y: Any, jac: Any = None) -> Any:
    """The basis of one cell at a unit-cell point ``y``, ``(nb, out_dim)``.

    A Piola family (:func:`piola`) is mapped with ``jac``, the unit-cell
    Jacobian at ``y`` (square): ``phi J^-1`` (covariant, H(curl)),
    ``phi J^T / |det J|`` (contravariant, H(div)), ``phi / |det J|``
    (density, L2). A scalar family ignores ``jac``.
    """
    phi = key[0].evaluate_cell(key, params, y)
    kind = piola(key)
    if kind is None:
        return phi
    xp = scimba.xp
    if kind == "covariant":
        return phi @ xp.linalg.inv(jac)
    det = xp.abs(xp.linalg.det(jac))
    if kind == "contravariant":
        return (phi @ jac.T) / det
    return phi / det
