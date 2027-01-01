r"""DG Taylor (or Lagrange) basis enriched with a fixed prior ``g``.

Franck, Michel-Dansac, Navoret (arXiv:2310.14754). Categories: ``"no_prior"``
(``phi_k = T_k``), ``"with_prior_additive"`` (the last mode ``T_p`` replaced by
``g``), ``"with_prior_multiplicative"`` (``phi_k = T_k g``).
"""

from __future__ import annotations

from typing import Callable, Literal, Sequence

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG

Category = Literal["no_prior", "with_prior_additive", "with_prior_multiplicative"]
CATEGORIES: tuple[Category, ...] = (
    "no_prior",
    "with_prior_additive",
    "with_prior_multiplicative",
)

BaseBasis = Literal["taylor", "lagrange"]
BASE_BASES: tuple[BaseBasis, ...] = ("taylor", "lagrange")


def _base_local_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    out_dim: int,
    base_basis: BaseBasis,
) -> scimba.xp.ndarray:
    if base_basis == "taylor":
        return local_taylor_basis(coords, i, mesh, order=order, out_dim=out_dim)
    if base_basis == "lagrange":
        return local_lagrange_basis(coords, i, mesh, order=order, out_dim=out_dim)
    raise ValueError(f"unknown base_basis {base_basis!r}, expected one of {BASE_BASES}")


#: Relative spread below which a prior component counts as constant.
CONSTANT_PRIOR_RTOL = 1e-12


def constant_prior_components(
    mesh: Mesh,
    prior_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    out_dim: int,
) -> scimba.xp.ndarray:
    """Which components of the prior are constant over the mesh's quadrature points.

    An additive enrichment by a constant duplicates ``T_0``: the local basis is
    rank-deficient and the local mass singular. Such a component keeps its
    polynomial basis. The flags are arrays, so a prior closing over a vmapped
    parameter gives traced flags and the choice is made per batch element.

    Args:
        mesh: The mesh.
        prior_fn: The frozen prior ``x -> g(x)``, ``(out_dim,)``.
        out_dim: Number of PDE unknowns.

    Returns:
        Boolean array ``(out_dim,)``.
    """
    points = scimba.xp.reshape(mesh.evaluate_mesh_points(), (-1, mesh.dim))
    values = scimba.xp.reshape(scimba.vmap(prior_fn)(points), (-1, out_dim))
    spread = scimba.xp.max(values, axis=0) - scimba.xp.min(values, axis=0)
    scale = scimba.xp.maximum(scimba.xp.max(scimba.xp.abs(values), axis=0), 1.0)
    return spread <= CONSTANT_PRIOR_RTOL * scale


def _additive_last_mode(
    base_last: scimba.xp.ndarray,
    prior: scimba.xp.ndarray,
    constant: scimba.xp.ndarray | None,
) -> scimba.xp.ndarray:
    """The prior in the last slot, except where it is constant (``T_p`` kept)."""
    if constant is None:
        return prior
    return scimba.xp.where(constant, base_last, prior)


def enriched_local_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    out_dim: int,
    prior_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None,
    category: Category,
    base_basis: BaseBasis = "taylor",
    constant_components: scimba.xp.ndarray | None = None,
) -> scimba.xp.ndarray:
    """The enriched basis at a physical point.

    Args:
        coords: Physical coordinates of one point, ``(dim,)``.
        i: Cell index.
        mesh: The mesh.
        order: Polynomial degree ``p`` (``(p + 1) ** dim`` basis functions).
        out_dim: Number of PDE unknowns.
        prior_fn: The frozen prior ``x -> g(x)``, ``(out_dim,)``, or ``None``.
        category: Which of the three enrichments to apply.
        base_basis: The polynomial basis enriched, ``"taylor"`` or ``"lagrange"``.
        constant_components: ``(out_dim,)`` flags of prior components that are
            constant (:func:`constant_prior_components`); an additive
            enrichment leaves them polynomial. ``None``: no flag.

    Returns:
        Array of shape ``((order + 1) ** dim, out_dim)``.

    Raises:
        ValueError: on an unknown category or base_basis.
    """
    base = _base_local_basis(coords, i, mesh, order, out_dim, base_basis)
    if category == "no_prior":
        return base
    prior = prior_fn(coords)
    if category == "with_prior_multiplicative":
        return base * prior
    if category == "with_prior_additive":
        return scimba.at(base)[-1].set(
            _additive_last_mode(base[-1], prior, constant_components)
        )
    raise ValueError(f"unknown category {category!r}, expected one of {CATEGORIES}")


def mixed_enriched_local_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    out_dim: int,
    prior_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    multiplicative_indices: Sequence[int] = (),
    base_basis: BaseBasis = "taylor",
    constant_components: scimba.xp.ndarray | None = None,
) -> scimba.xp.ndarray:
    """Enriched basis with a multiplicative or additive choice per component.

    List a component as multiplicative only if its prior never vanishes: a
    zero of the prior makes the cell's local mass matrix singular.

    Args:
        coords: Physical coordinates of one point, ``(dim,)``.
        i: Cell index.
        mesh: The mesh.
        order: Polynomial degree ``p``.
        out_dim: Number of PDE unknowns.
        prior_fn: The frozen prior ``x -> g(x)``, ``(out_dim,)``.
        multiplicative_indices: Components enriched multiplicatively; default none.
        base_basis: The polynomial basis enriched, ``"taylor"`` or ``"lagrange"``.
        constant_components: ``(out_dim,)`` flags of constant prior components;
            the additive ones among them stay polynomial. ``None``: no flag.

    Returns:
        Array of shape ``((order + 1) ** dim, out_dim)``.
    """
    base = _base_local_basis(coords, i, mesh, order, out_dim, base_basis)
    prior = prior_fn(coords)
    multiplicative = set(multiplicative_indices)
    cols = [
        base[:, c] * prior[c]
        if c in multiplicative
        else scimba.at(base[:, c])[-1].set(
            _additive_last_mode(
                base[-1, c],
                prior[c],
                None if constant_components is None else constant_components[c],
            )
        )
        for c in range(out_dim)
    ]
    return scimba.xp.stack(cols, axis=1)


MixedCategory = Literal["with_prior_mixed"]


def dispatch_local_basis(
    coords: scimba.xp.ndarray,
    i: int,
    mesh: Mesh,
    order: int,
    out_dim: int,
    prior_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None,
    category: Category | MixedCategory,
    multiplicative_indices: Sequence[int] = (),
    base_basis: BaseBasis = "taylor",
    constant_components: scimba.xp.ndarray | None = None,
) -> scimba.xp.ndarray:
    """The enriched basis for any category, ``"with_prior_mixed"`` included.

    Args:
        coords: Cell-local physical coordinates at which to evaluate.
        i: The cell index.
        mesh: The mesh on which the basis lives.
        order: Polynomial order of the local basis.
        out_dim: Number of vector components.
        prior_fn: Optional prior ``x -> value``, or None.
        category: The enrichment category to dispatch on.
        multiplicative_indices: Component indices enriched multiplicatively
            (used only by ``"with_prior_mixed"``).
        base_basis: The base analytic basis to enrich.
        constant_components: ``(out_dim,)`` flags of constant prior components,
            left polynomial by an additive enrichment, or ``None``.

    Returns:
        The local basis values, with shape matching the evaluation points.
    """
    if category == "with_prior_mixed":
        return mixed_enriched_local_basis(
            coords,
            i,
            mesh,
            order=order,
            out_dim=out_dim,
            prior_fn=prior_fn,
            multiplicative_indices=multiplicative_indices,
            base_basis=base_basis,
            constant_components=constant_components,
        )
    return enriched_local_basis(
        coords,
        i,
        mesh,
        order=order,
        out_dim=out_dim,
        prior_fn=prior_fn,
        category=category,
        base_basis=base_basis,
        constant_components=constant_components,
    )


def make_variables(
    mesh: Mesh,
    order: int,
    out_dim: int,
    prior_fn: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None,
    category: Category | MixedCategory,
    *,
    multiplicative_indices: Sequence[int] = (),
    base_basis: BaseBasis = "taylor",
) -> VariablesDG:
    """Enriched-basis :class:`VariablesDG` on an already-built mesh.

    Adds ``local_basis_by_logical`` (unit-cell point pushed forward) when
    ``mesh.wants_unit_cell_points``. An additive enrichment leaves polynomial
    the components whose prior is constant on the mesh
    (:func:`constant_prior_components`).

    Args:
        mesh: The already-built mesh on which to build the variables.
        order: Polynomial order of the local basis.
        out_dim: Number of vector components.
        prior_fn: Optional prior ``x -> value``, or None.
        category: The enrichment category (any of ``CATEGORIES`` or
            ``"with_prior_mixed"``).
        multiplicative_indices: Component indices enriched multiplicatively
            (used only by ``"with_prior_mixed"``).
        base_basis: The base analytic basis to enrich.

    Returns:
        An enriched-basis :class:`VariablesDG` on the given mesh.
    """
    constant = None
    if prior_fn is not None and category in ("with_prior_additive", "with_prior_mixed"):
        constant = constant_prior_components(mesh, prior_fn, out_dim)

    def local_basis(y, i, m):
        return dispatch_local_basis(
            y,
            i,
            m,
            order,
            out_dim,
            prior_fn,
            category,
            multiplicative_indices,
            base_basis,
            constant,
        )

    extra = {}
    if getattr(mesh, "wants_unit_cell_points", False):

        def local_basis_by_logical(y, i, m):
            x_local = m._unit_hypercube_to_cell(i, y[scimba.xp.newaxis, :])
            coords = m.mapping.local_mapping(x_local)[0]
            return local_basis(coords, i, m)

        extra["local_basis_by_logical"] = local_basis_by_logical

    basis = AnalyticBasis(
        nb_basis=(order + 1) ** mesh.dim,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=local_basis,
        basis_type="scalar" if out_dim == 1 else "vec",
        **extra,
    )
    return VariablesDG(basis=basis, nb_variables=out_dim)
