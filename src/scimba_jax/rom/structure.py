"""How a reduced basis follows the structure of the full space.

A full DOF vector is the concatenation of the spaces of a scheme, each one
flattened in C order (``dofsl``: node-major, component-minor). The reduced
basis is split into BLOCKS, one per space by default, each of one kind:

- ``"scalar"``: a one-component space, one basis ``Phi`` (``N x r``);
- ``"shared"``: ``k`` variables on one scalar basis (``VariablesFE`` /
  ``VariablesDG`` with ``nb_variables = k``): ONE scalar basis shared by the
  components, ``u_c = Phi a_c``, ``k r`` reduced unknowns;
- ``"field"``: a vector-element space (``VariablesVectorElement``, RT and
  Nedelec): modes on the face/edge DOFs, i.e. vector-valued modes, in the
  space's vector mass (shared across ``n_fields`` fields if several);
- ``"monolithic"``: one basis on the whole flat vector of one space or of
  several spaces (the override).

:func:`block_layouts` turns spaces and a ``structure`` choice into a tuple of
:class:`BlockLayout` (static: kinds and sizes fix shapes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from scimba_jax.rom.inner_product import InnerProduct

#: The kinds of reduced-basis blocks.
KINDS = ("scalar", "shared", "field", "monolithic")


@dataclass(frozen=True)
class BlockLayout:
    """Where a block sits in the full vector and how its modes act.

    Args:
        kind: One of :data:`KINDS`.
        size: Number of full DOFs of the block, ``n * components``.
        components: ``k``, the components sharing the block's modes (1 but
            for ``"shared"`` and a multi-field ``"field"``).
        offset: First full DOF of the block.
        spaces: Indices of the spaces the block covers.
    """

    kind: str
    size: int
    components: int
    offset: int
    spaces: tuple

    @property
    def n(self) -> int:
        """Length of the modes (one component).

        Returns:
            ``size / components``.
        """
        return self.size // self.components


def space_size(space: Any) -> int:
    """Number of DOFs of a space (its ``dofsl`` flattened).

    Args:
        space: A ``VariablesFE`` / ``VariablesDG`` / ``VariablesVectorElement``.

    Returns:
        The size.
    """
    return int(np.prod(space.dofsl.shape))


def space_kind(space: Any) -> tuple[str, int]:
    """The block kind a space asks for, and its number of components.

    Args:
        space: The variables.

    Returns:
        ``(kind, k)``.
    """
    from scimba_jax.linear_approximation.variables.variables_vector_element import (  # noqa: E501
        VariablesVectorElement,
    )

    if isinstance(space, VariablesVectorElement):
        return "field", int(space.dofsl.shape[-1])
    k = int(getattr(space, "_nb_variables_pre_postprocessing", 1))
    return ("scalar", 1) if k == 1 else ("shared", k)


def _normalise_structure(structure: Any, n_spaces: int) -> Any:
    if structure in ("auto", "monolithic"):
        return structure
    structure = tuple(structure)
    if len(structure) != n_spaces:
        raise ValueError(
            f"structure gives {len(structure)} entries for {n_spaces} spaces"
        )
    for entry in structure:
        if entry not in ("auto", "monolithic"):
            raise ValueError(
                f"unknown structure entry {entry!r}: 'auto' (follow the space) "
                "or 'monolithic' (vector modes on the whole space)"
            )
    return structure


def block_layouts(spaces: tuple | None, structure: Any, n_total: int) -> tuple:
    """The blocks of a reduced basis on these spaces.

    Args:
        spaces: The spaces, in the scheme's order, or None (one generic
            block of size ``n_total``).
        structure: ``"auto"`` (one block per space, of the space's kind),
            ``"monolithic"`` (one block over everything) or a tuple, one
            ``"auto"``/``"monolithic"`` per space.
        n_total: The full size (checked against the spaces).

    Returns:
        A tuple of :class:`BlockLayout`.

    Raises:
        ValueError: If the sizes do not match, or ``structure`` is unknown.
    """
    if spaces is None:
        if structure not in ("auto", "monolithic"):
            raise ValueError("a per-space structure needs the spaces")
        return (BlockLayout("scalar", int(n_total), 1, 0, ()),)
    sizes = [space_size(s) for s in spaces]
    if sum(sizes) != n_total:
        raise ValueError(
            f"snapshots of size {n_total}, spaces of total size {sum(sizes)}"
        )
    structure = _normalise_structure(structure, len(spaces))
    if structure == "monolithic":
        if len(spaces) == 1 and space_kind(spaces[0])[1] == 1:
            kind = space_kind(spaces[0])[0]
            return (BlockLayout(kind, sizes[0], 1, 0, (0,)),)
        return (BlockLayout("monolithic", sum(sizes), 1, 0, tuple(range(len(sizes)))),)
    entries = ("auto",) * len(spaces) if structure == "auto" else structure
    layouts, offset = [], 0
    for index, (space, size, entry) in enumerate(zip(spaces, sizes, entries)):
        kind, k = space_kind(space)
        if entry == "monolithic" and k > 1:
            kind, k = "monolithic", 1
        layouts.append(BlockLayout(kind, size, k, offset, (index,)))
        offset += size
    return tuple(layouts)


def default_inner_product(
    layout: BlockLayout, spaces: tuple | None, rule: Any = "l2"
) -> InnerProduct:
    """The inner product of a block from its spaces.

    Args:
        layout: The block.
        spaces: All the spaces (the block reads ``layout.spaces``), or None.
        rule: ``"l2"`` (consistent mass, the default), ``"lumped"`` (row-sum
            lumped mass) or ``"identity"``.

    Returns:
        The product on one component (size ``layout.n``).

    Raises:
        ValueError: If ``rule`` is unknown or the block has no space for an
            L2 product.
    """
    if rule == "identity":
        return InnerProduct.identity(layout.n)
    if rule not in ("l2", "lumped"):
        raise ValueError(f"unknown inner product rule {rule!r}")
    if spaces is None or not layout.spaces:
        raise ValueError(
            "no inner product: give `space` (L2 mass, the default) or "
            "`inner_product` (InnerProduct.identity(n) for the Euclidean one)"
        )
    lumped = rule == "lumped"
    own = [spaces[i] for i in layout.spaces]
    if layout.kind == "monolithic" and len(own) > 1:
        return InnerProduct.block_diagonal(
            [InnerProduct.l2(s, lumped=lumped) for s in own]
        )
    return InnerProduct.l2(own[0], lumped=lumped, component=layout.components > 1)
