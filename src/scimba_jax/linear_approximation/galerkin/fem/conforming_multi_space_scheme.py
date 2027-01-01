"""Block-structured CG-FEM on several spaces glued C0 (saddle points on patches).

Stokes on Taylor-Hood pairs (Lagrange Q2/Q1, the spline pair
``(S^{p+1,r})^2 x S^{p,r}``) and other multi-space problems. Each space is
glued by its own :class:`ConformingBlockStructuredFEscheme`, built once on
views of the patches (:func:`as_space_view`): its extraction, Dirichlet sites
and evaluation. The residual gathers every space per group of patches,
assembles the multi-space patches in one ``vmap`` per group, and scatters
each space back (galerkin/fem NOTES, "Multi-space container").
"""

import copy
import types
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.block_structured_scheme import (
    BlockStructuredScheme,
    GroupedSchemes,
    _with_pde,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
    _lifted_patch,
    _on_host,
    add_face_products,
    add_face_rows,
    extracted_triplets,
    face_triplets,
    stacked_row_tables,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (
    as_space_view,
    space_model,
)
from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
    deferred_preparation,
)
from scimba_jax.linear_approximation.galerkin.galerkin import (
    element_blocks,
    has_pre_computation,
)
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.utils.padded_batch import is_concrete
from scimba_jax.utils.scimba_pytree import StaticRef

__all__ = ["ConformingMultiSpaceFEscheme", "taylor_hood_container"]

_CONFORMING = ConformingBlockStructuredFEscheme


def _space_views(schemes: Any, space: int, members: tuple) -> Any:
    """The views of space ``space`` of every patch, in the form ``schemes`` has."""
    if isinstance(schemes, GroupedSchemes):
        if schemes._list is None:  # a traced rebuild: the stacked groups' views
            return GroupedSchemes(
                None,
                members,
                tuple(as_space_view(stacked, space) for stacked in schemes._stacked),
            )
        return GroupedSchemes([as_space_view(p, space) for p in schemes._list], members)
    return [as_space_view(p, space) for p in schemes]


class ConformingMultiSpaceFEscheme(BlockStructuredScheme):
    """CG-FEM on several spaces (velocity, pressure), each glued across the patches.

    The patches are multi-space schemes (``EllipticSaddleScheme`` or
    ``EllipticFEscheme`` with a list of spaces), equation ``k`` on space
    ``k``. Space ``s`` is glued by a :class:`ConformingBlockStructuredFEscheme`
    on the views of space ``s`` of the patches (:meth:`space`), with this
    container's groups. The global vector is the spaces' global vectors end
    to end, each ``(n_nodes_global_s, out_dim_s)`` flattened.

    Args:
        block_mesh: The patches and their adjacency.
        schemes: One multi-space scheme per patch, in patch order, boundary
            conditions keyed ``"<space>/<side>"`` on physical sides only (a
            per-patch ``boundary_scale`` releases a side that is an interface).
        orders: Per space, the ``order`` of its conforming container (a
            Lagrange degree; ``None`` reads ``nb_basis``).
        extractions: Per space, its extraction ``E_s`` (e.g. a spline
            sequence's ``extraction["h1"]``), or ``None`` (the block DOF table).
        flux: Interface terms on top of the gluing, per space
            (``flux.for_space(s)``, ``None`` for none): a ``PerSpaceFlux``
            whose velocity entry is a ``TangentialSIPGFlux`` (a
            divergence-conforming velocity, its tangential trace penalised).
            Its face blocks join the element blocks, per space:
            ``(flat, blocks_per_group, face_blocks_per_space)``.

    Raises:
        ValueError: If a patch has one space, or the equations are not one per
            space in order, or the patches disagree on their spaces.
        NotImplementedError: For a model with a pre-computation.

    Attributes:
        n_spaces: Number of spaces.
        equation_spaces: ``[0, ..., n_spaces - 1]``.
    """

    KRYLOV_DEFAULTS = {"cg_solver": "minres"}

    #: Strong gluing: no interface face term.
    _glues_weakly = False

    #: Read by :func:`~...solvers.schur.block_layout`.
    multi_space_container = True

    def __init__(
        self,
        block_mesh: Any,
        schemes: Any,
        orders: Any = None,
        extractions: Any = None,
        flux: Any = None,
    ):
        schemes = list(schemes)
        n_spaces = {int(getattr(s, "n_spaces", 1)) for s in schemes}
        if len(n_spaces) != 1 or min(n_spaces) < 2:
            raise ValueError(
                f"the patches carry {sorted(n_spaces)} spaces: a multi-space "
                "container takes patches of one number of spaces, at least two "
                "(one space: ConformingBlockStructuredFEscheme)."
            )
        n = n_spaces.pop()
        for patch, scheme in enumerate(schemes):
            if list(scheme.equation_spaces) != list(range(n)):
                raise ValueError(
                    f"patch {patch}: equation k must live on space k "
                    f"(equation_spaces={list(scheme.equation_spaces)})."
                )
        super().__init__(block_mesh, schemes, flux=flux)
        if has_pre_computation(self):
            raise NotImplementedError(
                "a model pre-computation on a multi-space container: not written "
                "(the pre-computation reads one field)."
            )
        orders = [None] * n if orders is None else list(orders)
        extractions = [None] * n if extractions is None else list(extractions)
        templates = []
        # The views never assemble: no plan prepared for them.
        with deferred_preparation():
            for space in range(n):
                templates.append(
                    _CONFORMING(
                        block_mesh,
                        [as_space_view(p, space) for p in list(self.schemes)],
                        order=orders[space],
                        extraction=extractions[space],
                        groups=self.group_members,
                    )
                )
        self.n_spaces = n
        self.equation_spaces = list(range(n))
        # Topology of each space (tables, Dirichlet plan) in the aux_data, by
        # value; its values (views, weights, pseudo-inverses) are re-attached
        # from this container's children by `space` (no duplicated leaf).
        self._space_templates = StaticRef(tuple(templates))
        self.space_extractions = tuple(
            None if isinstance(t._extraction, StaticRef) else t._extraction
            for t in templates
        )
        self.space_projection_matrices = tuple(
            tuple(t._dirichlet_projection_matrices) for t in templates
        )
        self._dof_shapes = tuple((t.n_nodes_global, t.out_dim) for t in templates)
        self._dof_sizes = tuple(int(np.prod(shape)) for shape in self._dof_shapes)
        self._dof_splits = tuple(int(c) for c in np.cumsum(self._dof_sizes)[:-1])

    @staticmethod
    def _as_patch(scheme: Any) -> Any:
        """The patch as given: the multi-space API."""
        return scheme

    @staticmethod
    def _patch_dofs_shape(scheme: Any) -> tuple:
        """A patch's DOFs, every space concatenated."""
        return (int(sum(scheme._dof_sizes)),)

    # ── The spaces ──────────────────────────────────────────────────────────

    def space(self, s: int) -> ConformingBlockStructuredFEscheme:
        """The conforming container of space ``s``, on this container's patches.

        Its patches are views of this container's (they share the variables:
        :meth:`store` fills them); its model holds the Dirichlet conditions
        on ``s``. For evaluation (``space(s).variables.evaluate``), the
        Dirichlet data and the gathers of the residual.

        Args:
            s: The space.

        Returns:
            A :class:`ConformingBlockStructuredFEscheme` (a copy, cheap).
        """
        template = self._space_templates.value[s]
        out = copy.copy(template)
        out.schemes = _space_views(self.schemes, s, self.group_members)
        if template.shared_pde is not None:
            out.shared_pde = space_model(self.pde, s)
        held = self.space_extractions[s]
        if held is not None:
            out._extraction = held
        out._dirichlet_projection_matrices = self.space_projection_matrices[s]
        return out

    @property
    def variables(self):
        """Refused: a multi-space container has one variables per space.

        Raises:
            AttributeError: Always; read ``space(s).variables``.
        """
        raise AttributeError(
            "a multi-space container has no single `variables`: read "
            "`container.space(s).variables` (or `variables_list[s]`)."
        )

    @property
    def variables_list(self) -> list:
        """The variables of each space (``space(s).variables``).

        Returns:
            One :class:`~...block_structured_scheme.BlockStructuredVariables`
            per space.
        """
        return [self.space(s).variables for s in range(self.n_spaces)]

    @property
    def n_dofs(self) -> int:
        """Scalar DOFs of the system, every space's global DOFs."""
        return int(sum(self._dof_sizes))

    def _split_dofs(self, flat: scimba.xp.ndarray) -> list:
        """The global vector per space, ``(n_nodes_global_s, out_dim_s)``."""
        parts = scimba.xp.split(flat.reshape(-1), list(self._dof_splits))
        return [p.reshape(shape) for p, shape in zip(parts, self._dof_shapes)]

    def _concat_dofs(self, parts: list) -> scimba.xp.ndarray:
        """The spaces' global vectors, end to end."""
        return scimba.xp.concatenate([p.reshape(-1) for p in parts])

    def _initial_dofs(self):
        """Zeros, every space (from the host)."""
        return scimba.xp.asarray(np.zeros(self.n_dofs))

    def _store_dofs(self, dofsl_sol: scimba.xp.ndarray) -> None:
        """Write the solution into the patches' variables, space by space."""
        for s, part in enumerate(self._split_dofs(dofsl_sol)):
            self.space(s)._store_dofs(part.reshape(-1))

    def store(self, flat: scimba.xp.ndarray) -> None:
        """Write a flat solution into the patches' variables.

        Args:
            flat: The solution, every space's global DOFs end to end.
        """
        self._store_dofs(flat)

    def gather_global(self) -> scimba.xp.ndarray:
        """The global vector read back from the patches, every space.

        Returns:
            The global DOFs.
        """
        return self._concat_dofs(
            [self.space(s).gather_global() for s in range(self.n_spaces)]
        )

    def split(self, flat: scimba.xp.ndarray) -> list:
        """The global vector per space, flat (see :meth:`_split_dofs`).

        Args:
            flat: The global DOFs.

        Returns:
            One flat array per space.
        """
        return [p.reshape(-1) for p in self._split_dofs(flat)]

    def pressure_mean(self, flat: scimba.xp.ndarray, mass: Any, space: int = -1) -> Any:
        """The mean of one space's field, ``(1, M u) / (1, M 1)``.

        For a pressure defined up to a constant (Dirichlet velocity on the
        whole boundary): the system is singular and consistent, MINRES returns
        one of its solutions; compare pressures modulo this mean.

        Args:
            flat: The global DOFs.
            mass: The mass container of that space (a
                :class:`ConformingBlockStructuredFEscheme` with a mass form and
                no Dirichlet condition, same numbering).
            space: The space (the last one by default).

        Returns:
            The mean, a scalar.
        """
        part = self.split(flat)[space]
        ones = scimba.xp.ones_like(part)
        blocks = type(mass).element_matrices(mass, scimba.xp.zeros_like(part))
        m_ones = type(mass)._block_apply(mass, blocks, ones)
        return scimba.xp.dot(m_ones, part) / scimba.xp.dot(m_ones, ones)

    # ── The system ──────────────────────────────────────────────────────────

    @classmethod
    def _stacks(cls, scheme_pytree: Any) -> list:
        """Every group's patches, stacked (once per trace, read by all)."""
        return [
            cls._group(scheme_pytree, index)[0]
            for index in range(len(scheme_pytree.group_members))
        ]

    @staticmethod
    def _spaces(scheme_pytree: Any, stacks: list, with_values: bool = True) -> list:
        """Per space: its container, its stacked views and its Dirichlet sites."""
        out = []
        for s in range(scheme_pytree.n_spaces):
            container = scheme_pytree.space(s)
            views = [as_space_view(stacked, s) for stacked in stacks]
            sites = _CONFORMING._dirichlet_data(container, views, with_values)
            out.append((container, sites))
        return out

    @staticmethod
    def _local(scheme: Any, parts: tuple) -> scimba.xp.ndarray:
        """A patch's spaces' local DOFs, flat end to end (its multi-space layout)."""
        return scimba.xp.concatenate([p.reshape(-1) for p in parts])

    @staticmethod
    def _local_split(scheme: Any, flat: scimba.xp.ndarray) -> tuple:
        """A patch's flat multi-space vector, per space ``(n_local_s, out_dim_s)``."""
        return tuple(scheme._split_dofs(flat))

    @classmethod
    def _gathered(cls, scheme_pytree: Any, spaces: list, parts: list) -> list:
        """Per space, the lifted (or kept) global part gathered per group."""
        groups = scheme_pytree.group_members
        return [
            container.apply_extraction.gather_groups(part, groups)
            for (container, _), part in zip(spaces, parts)
        ]

    @classmethod
    def _scattered(cls, scheme_pytree: Any, spaces: list, per_group: list) -> list:
        """Per space, the patches' parts scatter-added to the global numbering."""
        groups = scheme_pytree.group_members
        out = []
        for s, (container, _) in enumerate(spaces):
            zeros = scimba.xp.zeros(scheme_pytree._dof_shapes[s])
            out.append(
                container.apply_extraction.scatter_add_groups(
                    zeros, [parts[s] for parts in per_group], groups
                )
            )
        return out

    @classmethod
    def _patches_residual_and_blocks(
        cls, scheme_pytree: Any, flat: scimba.xp.ndarray, patch_fn: Any
    ) -> tuple:
        """``patch_fn`` on every patch, one ``vmap`` per group; the global residual."""
        dofs = scheme_pytree._split_dofs(flat)
        stacks = cls._stacks(scheme_pytree)
        spaces = cls._spaces(scheme_pytree, stacks)
        lifted = [
            _CONFORMING._lift_global(container, d, sites)
            for (container, sites), d in zip(spaces, dofs)
        ]
        gathered = cls._gathered(scheme_pytree, spaces, lifted)
        shared = scheme_pytree.shared_pde
        blocks, per_group = [], []
        for index in range(len(scheme_pytree.group_members)):

            def one(sch, *parts):
                local = cls._local(sch, parts)
                seen = _lifted_patch(_with_pde(sch, shared), local)
                if patch_fn is None:
                    patch_blocks = None
                    res = type(seen)._assembly_scheme_pure(seen, local)
                else:
                    patch_blocks, res = patch_fn(seen, local)
                return patch_blocks, cls._local_split(sch, res)

            group_blocks, parts = scimba.vmap(one)(
                stacks[index], *[g[index] for g in gathered]
            )
            blocks.append(group_blocks)
            per_group.append(list(parts))
        faces = cls._add_faces(
            scheme_pytree, stacks, gathered, per_group, patch_fn is not None
        )
        res = cls._scattered(scheme_pytree, spaces, per_group)
        residual = [
            _CONFORMING._impose_global(container, r, d, sites)
            for (container, sites), r, d in zip(spaces, res, dofs)
        ]
        return tuple(blocks), scheme_pytree._concat_dofs(residual), faces

    @staticmethod
    def _faces(scheme_pytree: Any, stacks: list, s: int) -> Any:
        """Space ``s``'s faces (``None`` without a flux on it) and its stacks."""
        flux = None if scheme_pytree.flux is None else scheme_pytree.flux.for_space(s)
        if flux is None:
            return None, None
        members = scheme_pytree.group_members
        faces = types.SimpleNamespace(
            traces=scheme_pytree.traces,
            group_members=members,
            face_groups=scheme_pytree.face_groups,
            shared_pde=scheme_pytree.space(s).shared_pde,
            flux=flux,
        )
        views = [
            (
                None if stacks is None else as_space_view(stacks[g], s),
                as_space_view(scheme_pytree.schemes[m[0]], s),
            )
            for g, m in enumerate(members)
        ]
        return faces, views

    @staticmethod
    def _local_shaped(views: list, gathered: list) -> list:
        """Per group, the gathered part as ``(n_members,) + dofsl.shape``."""
        return [
            g.reshape((g.shape[0],) + tuple(e.variables.dofsl.shape))
            for g, (_, e) in zip(gathered, views)
        ]

    @classmethod
    def _add_faces(
        cls,
        scheme_pytree: Any,
        stacks: list,
        gathered: list,
        per_group: list,
        with_blocks: bool = False,
    ) -> tuple:
        """Add the interface rows of each space with a flux to its patches' parts.

        Returns per space its face blocks (``()`` without a flux), or ``None``
        when the container has no flux.
        """
        if scheme_pytree.flux is None:
            return None
        out = []
        for s in range(scheme_pytree.n_spaces):
            faces, views = cls._faces(scheme_pytree, stacks, s)
            if faces is None:
                out.append(())
                continue
            parts = [p[s] for p in per_group]
            out.append(
                add_face_rows(
                    faces,
                    views,
                    cls._local_shaped(views, gathered[s]),
                    parts,
                    with_blocks,
                )  # fmt: skip
            )
            for g, part in enumerate(parts):
                per_group[g][s] = part
        return tuple(out)

    @classmethod
    def _assembly_scheme_pure(
        cls, scheme_pytree: Any, flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Global residual: lift and gather per space, assemble per group, scatter."""
        return cls._patches_residual_and_blocks(
            scheme_pytree,
            flat,
            None,
        )[1]

    @classmethod
    def element_matrices(cls, scheme_pytree: Any, flat: scimba.xp.ndarray) -> tuple:
        """The Jacobian at ``flat`` in blocks, per group ``[eq][t]``.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise.

        Returns:
            ``(flat, blocks_per_group)``, ``blocks_per_group[g][eq][t]`` of
            shape ``(n_members, n_cells, k_eq, o_eq, k_t, o_t)``.
        """
        return element_blocks(cls, scheme_pytree, flat)

    @classmethod
    def element_matrices_and_residual(cls, scheme_pytree: Any, flat: scimba.xp.ndarray):
        """The blocks of :meth:`element_matrices` and the residual, from one trace.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise, and where the residual is taken.

        Returns:
            ``((flat, blocks_per_group), residual)``.
        """
        blocks, residual, faces = cls._patches_residual_and_blocks(
            scheme_pytree,
            flat,
            lambda sch, d: EllipticFEscheme.element_matrices_and_residual(sch, d),
        )
        if faces is None:
            return (flat, blocks), residual
        return (flat, blocks, faces), residual

    @classmethod
    def linearisation_blocks_and_residual(
        cls, scheme_pytree: Any, flat: scimba.xp.ndarray
    ) -> tuple:
        """What a block linearisation stores (the patches' own linearisation blocks).

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise.

        Returns:
            ``((flat, blocks_per_group), residual)``.
        """
        blocks, residual, faces = cls._patches_residual_and_blocks(
            scheme_pytree,
            flat,
            lambda sch, d: EllipticFEscheme.linearisation_blocks_and_residual(sch, d),
        )
        if faces is None:
            return (flat, blocks), residual
        return (flat, blocks, faces), residual

    @staticmethod
    def _linearize_scheme(scheme_pytree: Any, flat: scimba.xp.ndarray):
        """The residual and the block operator (``linearization="blocks"``)."""
        from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec

        cls = type(scheme_pytree)
        if scheme_pytree.linearization != "blocks":
            return BlockStructuredScheme._linearize_scheme(scheme_pytree, flat)
        blocks, residual = cls.element_matrices_and_residual(scheme_pytree, flat)
        return residual, BlockMatvec(scheme_pytree, blocks, flat.shape)

    @classmethod
    def _apply_rows(
        cls,
        scheme_pytree: Any,
        blocks: tuple,
        x: scimba.xp.ndarray,
        rows: tuple,
        cols: tuple,
    ) -> list:
        """Equations ``rows`` of ``J x``, reading the spaces ``cols`` of ``x``."""
        per_group = blocks[1]
        x_parts = scheme_pytree._split_dofs(x)
        stacks = cls._stacks(scheme_pytree)
        spaces = cls._spaces(scheme_pytree, stacks, with_values=False)
        keeps = [
            _CONFORMING._keep(container, part, sites)
            for (container, sites), part in zip(spaces, x_parts)
        ]
        kept = [
            keep * part if s in cols else scimba.xp.zeros_like(part)
            for s, (keep, part) in enumerate(zip(keeps, x_parts))
        ]
        gathered = cls._gathered(scheme_pytree, spaces, kept)
        shared = scheme_pytree.shared_pde
        out_group = []
        for index in range(len(scheme_pytree.group_members)):

            def one(sch, b, *parts):
                sch = _with_pde(sch, shared)
                local = cls._local(sch, parts)
                if len(rows) == sch.n_spaces and len(cols) == sch.n_spaces:
                    applied = EllipticFEscheme._block_apply(sch, b, local)
                    return cls._local_split(sch, applied)
                out = []
                for s in range(sch.n_spaces):
                    if s not in rows:
                        out.append(scimba.xp.zeros(sch._dof_shapes[s]))
                        continue
                    row = EllipticFEscheme.block_row_apply(sch, b, local, s, cols)
                    out.append(row.reshape(sch._dof_shapes[s]))
                return tuple(out)

            out_group.append(
                list(
                    scimba.vmap(one)(
                        stacks[index], per_group[index], *[g[index] for g in gathered]
                    )
                )
            )
        for s, face_blocks in enumerate(blocks[2] if len(blocks) == 3 else ()):
            if face_blocks and s in rows and s in cols:
                faces, views = cls._faces(scheme_pytree, stacks, s)
                parts = [p[s] for p in out_group]
                x_local = cls._local_shaped(views, gathered[s])
                parts = [p.reshape(x.shape) for p, x in zip(parts, x_local)]
                add_face_products(faces, views, face_blocks, x_local, parts)
                for g, part in enumerate(parts):
                    out_group[g][s] = part
        scattered = cls._scattered(scheme_pytree, spaces, out_group)
        return [keeps[s] * scattered[s] + (1.0 - keeps[s]) * x_parts[s] for s in rows]

    @classmethod
    def _block_apply(cls, scheme_pytree: Any, blocks: tuple, x: scimba.xp.ndarray):
        """``J x`` from :meth:`element_matrices`."""
        every = tuple(range(scheme_pytree.n_spaces))
        return scheme_pytree._concat_dofs(
            cls._apply_rows(scheme_pytree, blocks, x, every, every)
        )

    @classmethod
    def block_row_apply(
        cls,
        scheme_pytree: Any,
        blocks: tuple,
        x_flat: scimba.xp.ndarray,
        row: int,
        cols: tuple | None = None,
    ) -> scimba.xp.ndarray:
        """Equation ``row`` of ``J x``, reading only the spaces in ``cols``.

        Its constrained rows read ``x`` of space ``row`` (the identity), as
        the single-patch scheme's.

        Args:
            scheme_pytree: The container.
            blocks: What :meth:`element_matrices` returned.
            x_flat: The direction, every space.
            row: The equation.
            cols: The spaces of ``x``; all if None.

        Returns:
            Flat, the size of space ``row``.
        """
        cols = (
            tuple(range(scheme_pytree.n_spaces))
            if cols is None
            else tuple(int(c) for c in cols)
        )
        return cls._apply_rows(scheme_pytree, blocks, x_flat, (int(row),), cols)[
            0
        ].reshape(-1)

    @classmethod
    def coo_from_blocks(cls, scheme_pytree: Any, blocks: tuple) -> tuple:
        """The Jacobian as ``(values, rows, cols)`` triplets, every space.

        Each cell block ``(e, t)`` and each face block of a space is carried
        by the two spaces' extractions (:func:`extracted_triplets`); the
        constrained rows and columns are zeroed and their identity added,
        as :meth:`_apply_rows` does.

        Args:
            scheme_pytree: The container.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            ``(values, rows, cols)``, duplicates allowed.
        """
        xp = scimba.xp
        per_group = _on_host(tuple(_on_host(e) for e in g) for g in blocks[1])
        spaces = [scheme_pytree.space(s) for s in range(scheme_pytree.n_spaces)]
        # the constraints' linear part, on the host when concrete (as the
        # single-space coo_from_blocks)
        host = np if is_concrete(scheme_pytree, blocks) else xp
        keep = host.concatenate(
            [
                _CONFORMING._keep(container, host.zeros(shape)).reshape(-1)
                for container, shape in zip(spaces, scheme_pytree._dof_shapes)
            ]
        )
        offsets = (0,) + scheme_pytree._dof_splits
        tables = [stacked_row_tables(c.extraction) for c in spaces]
        out_dims = [int(shape[1]) for shape in scheme_pytree._dof_shapes]
        values, rows, cols = [], [], []
        for index, members in enumerate(scheme_pytree.group_members):
            example = scheme_pytree.schemes[members[0]]
            local = []
            for s in range(scheme_pytree.n_spaces):
                conn = np.asarray(as_space_view(example, s).variables.connectivity)
                nodes = tables[s][2][np.asarray(members)][:, None, None] + conn[None]
                local.append(nodes)  # (n_members, n_cells, k_s)
            for e in range(scheme_pytree.n_spaces):
                for t in range(scheme_pytree.n_spaces):
                    block = per_group[index][e][t]
                    shape = block.shape  # (m, c, k_e, o_e, k_t, o_t)

                    def grid(a, _shape=shape):
                        return np.broadcast_to(a, _shape).reshape(-1)

                    n_r = grid(local[e][:, :, :, None, None, None])
                    a_r = grid(np.arange(shape[3])[:, None, None])
                    n_c = grid(local[t][:, :, None, None, :, None])
                    a_c = grid(np.arange(shape[5]))
                    v, r, c = extracted_triplets(
                        block.reshape(-1),
                        (n_r, a_r, tables[e], out_dims[e], offsets[e]),
                        (n_c, a_c, tables[t], out_dims[t], offsets[t]),
                    )
                    values.append(v)
                    rows.append(r)
                    cols.append(c)
        for s, face_blocks in enumerate(blocks[2] if len(blocks) == 3 else ()):
            if face_blocks:
                faces, views = cls._faces(scheme_pytree, None, s)
                v, r, c = face_triplets(
                    faces, views, face_blocks, (tables[s], out_dims[s], offsets[s])
                )
                values.append(v)
                rows.append(r)
                cols.append(c)
        rows_all, cols_all = np.concatenate(rows), np.concatenate(cols)
        if all(isinstance(v, np.ndarray) for v in values) and host is np:
            xp = np
        values_all = xp.concatenate(values) * keep[rows_all] * keep[cols_all]
        diag = np.arange(scheme_pytree.n_dofs)
        return (
            xp.concatenate([values_all, 1.0 - keep]),
            np.concatenate([rows_all, diag]),
            np.concatenate([cols_all, diag]),
        )

    # ── Solves ──────────────────────────────────────────────────────────────

    def solve(
        self,
        solver: Any = None,
        return_report: bool = False,
        matrix_free: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Solve and store; the default Krylov method is MINRES (indefinite).

        Args:
            solver: A solver strategy; a Newton-Krylov with MINRES by default.
            return_report: Also return the report.
            matrix_free: Accepted and ignored.
            **kwargs: Settings of the default solver.

        Returns:
            The container, or ``(container, report)``.
        """
        if solver is None:
            kwargs.setdefault("cg_solver", "minres")
            solver = NewtonKrylov(**kwargs)
            kwargs = {}
        return super().solve(solver, return_report, matrix_free, **kwargs)


#: The Lagrange local bases, one closure per (order, components): closures are
#: part of the treedef, so patches built here group.
_LAGRANGE: dict = {}

#: One Stokes model per (weak form, datum, sides), shared by every patch.
_TH_MODELS: dict = {}


def _lagrange_space(mesh: Any, order: int, out_dim: int) -> Any:
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_lagrange_basis,
        local_lagrange_basis_by_logical,
    )
    from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
    from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    key = (int(order), int(out_dim))
    if key not in _LAGRANGE:
        _LAGRANGE[key] = (
            lambda y, i, m, _o=key[0], _d=key[1]: local_lagrange_basis(
                y, i, m, order=_o, out_dim=_d
            ),
            lambda y, i, m, _o=key[0], _d=key[1]: local_lagrange_basis_by_logical(
                y, i, m, order=_o, out_dim=_d
            ),
        )
    local, by_logical = _LAGRANGE[key]
    basis = AnalyticBasis(
        nb_basis=(int(order) + 1) ** mesh.dim,
        out_dim=int(out_dim),
        mesh=mesh,
        basis_type="field" if int(out_dim) > 1 else "scalar",
        local_basis=local,
        local_basis_by_logical=by_logical,
    )
    return VariablesFE(basis=basis, nb_variables=int(out_dim), dof_map=LagrangeDofMap)


def _zero_velocity(x: Any) -> Any:
    return scimba.xp.zeros(x.shape[-1])


def taylor_hood_container(
    block_mesh: Any,
    weak_form: Any,
    dirichlet: Any = None,
    order: int = 2,
    **scheme_kwargs: Any,
) -> ConformingMultiSpaceFEscheme:
    """Stokes on Lagrange Taylor-Hood ``Q_k^d x Q_{k-1}`` patches, glued C0.

    The velocity is held on the physical boundary (``"0/<side>"``, a
    per-patch ``boundary_scale`` releasing the interface sides), the pressure
    is free (determined up to a constant).

    Args:
        block_mesh: The patches (a ``BlockStructuredMesh`` of cell counts).
        weak_form: The two-space form (``StokesWeakForm``), shared by the patches.
        dirichlet: The velocity datum ``x -> (dim,)`` (a module-level function:
            part of the treedef); ``None``: zero.
        order: The velocity degree ``k >= 2``.
        **scheme_kwargs: Passed to every patch's ``EllipticSaddleScheme``.

    Returns:
        The container.
    """
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
        EllipticSaddleScheme,
    )
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        physical_boundary_sides,
    )
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    macro = block_mesh.macro
    sides = [physical_boundary_sides(macro, q) for q in range(macro.n_cells)]
    every = tuple(sorted({s for per in sides for s in per}))
    datum = _zero_velocity if dirichlet is None else dirichlet
    key = (id(weak_form), id(datum), every)
    held = _TH_MODELS.get(key)
    if held is None or held[0] is not weak_form or held[1] is not datum:
        model = AbstractPhysicalWeakModel(dim=int(macro.dim))
        model.add_weak_form("main", weak_form)
        for side in every:
            model.add_boundary_condition(f"0/{side}", Dirichlet(datum))
        held = (weak_form, datum, model)
        _TH_MODELS[key] = held
    model = held[2]
    dim = int(macro.dim)
    schemes = [
        EllipticSaddleScheme(
            model,
            [_lagrange_space(mesh, order, dim), _lagrange_space(mesh, order - 1, 1)],
            boundary_scale=[1.0 if s in sides[q] else 0.0 for s in every],
            **scheme_kwargs,
        )
        for q, mesh in enumerate(block_mesh.meshes)
    ]
    return ConformingMultiSpaceFEscheme(block_mesh, schemes, orders=[order, order - 1])
