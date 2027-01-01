"""One scheme per patch, glued at the interfaces: the container CG-FEM and DG share.

Each patch assembles alone; the container adds the interface term
(:func:`~...dg.interface_flux.interface_flux_rows`) into the two patches it joins.
"""

import collections.abc
import contextlib
import copy
import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.dg.interface_flux import (
    interface_flux_rows,
)
from scimba_jax.linear_approximation.galerkin.galerkin import (
    _OWNED,
    Galerkin,
    element_blocks,
    has_pre_computation,
    jitted_solve,
    owned_pre_computation,
    refuse_blocks_with_global_derivative,
)
from scimba_jax.linear_approximation.galerkin.projection import ContainerProjector
from scimba_jax.linear_approximation.meshes.point_location import (
    MEMORY_BUDGET,
    chunked_vmap,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, NewtonKrylov
from scimba_jax.physical_models.pre_computation import with_dofs
from scimba_jax.utils.critical_points import CriticalPoints
from scimba_jax.utils.padded_batch import is_concrete
from scimba_jax.utils.scimba_pytree import stack_pytrees, take_slot

#: Containers of at least this many patches carry them as :class:`GroupedSchemes`;
#: fewer keep the plain list, whose leaves keep their identity (partitions of
#: trainable fields, ``with_geometry``): their programs are small anyway.
GROUP_SCHEMES_FROM = 32


class GroupedSchemes(collections.abc.Sequence):
    """A container's patch schemes, a list that crosses a trace stacked by group.

    As a plain list of thousands of schemes the patches enter a compiled
    program leaf by leaf (tens of thousands of arguments) and are stacked
    inside it, one ``broadcast_in_dim`` per patch and leaf: 84k operations at
    3096 Hermite-Bezier elements, 230 MB of StableHLO and 6 GB of compilation.
    Here the stacking is done once outside (:meth:`stacked`, on the host when
    concrete) and the group-stacked pytrees are the children: the program
    receives a few dozen arrays and :meth:`__getitem__` slices a patch only
    when asked. Outside a trace it is the list it was made from.

    Args:
        schemes: The patches (concrete use), or None.
        members: Per group, its patch indices.
        stacked: Per group, the patches stacked (a traced rebuild), or None.
    """

    def __init__(self, schemes: Any, members: tuple, stacked: Any = None):
        self._list = None if schemes is None else list(schemes)
        self.members = tuple(tuple(m) for m in members)
        self._stacked = None if stacked is None else tuple(stacked)
        self._slot = {
            patch: (g, k)
            for g, patches in enumerate(self.members)
            for k, patch in enumerate(patches)
        }
        self._stack_cache = None

    def __len__(self) -> int:
        """The number of patches."""
        return len(self._slot)

    def __getitem__(self, index: Any) -> Any:
        """The patch ``index`` (a slice of the stacked group in a trace)."""
        if isinstance(index, slice):
            return [self[i] for i in range(len(self))[index]]
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("patch index out of range")
        if self._list is not None:
            return self._list[index]
        # not kept: a slice made under a trace is a tracer of that trace
        g, k = self._slot[index]
        return scimba.tree.map(lambda a, _k=k: a[_k], self._stacked[g])

    def __setitem__(self, index: int, scheme: Any) -> None:
        """Replace the patch ``index`` (concrete use)."""
        if self._list is None:
            raise TypeError("the patches of a traced container are read only")
        self._list[int(index)] = scheme
        self._stack_cache = None

    def stacked(self, group: int) -> Any:
        """The patches of ``group`` stacked (leading patch axis on every leaf)."""
        return self._stacked_groups()[group]

    def _stacked_groups(self) -> tuple:
        """Every group stacked, reused while the patches' leaves are the same."""
        if self._list is None:
            return self._stacked
        leaves = scimba.tree_util.tree_leaves(self._list)
        key = tuple(id(leaf) for leaf in leaves)
        cached = self._stack_cache
        if cached is not None and cached[0] == key:
            return cached[2]
        stacked = tuple(
            stack_pytrees(*[self._list[p] for p in patches]) for patches in self.members
        )
        # never kept for traced leaves: the cache would outlive their trace
        if not any(
            scimba.is_tracing(leaf)
            for leaf in (*leaves, *scimba.tree_util.tree_leaves(stacked))
        ):
            self._stack_cache = (key, leaves, stacked)
        return stacked


def grouped_by_structure(items: Any) -> Any:
    """``items`` as a :class:`GroupedSchemes` grouped by pytree structure, if it helps.

    Concrete pytrees of equal structure and leaf shapes are stacked when the
    sequence crosses a trace: a few dozen leaves for a level's per-patch
    transfers or projectors instead of thousands (each one an argument of
    every compiled solve, galerkin NOTES). A short or traced sequence is
    returned as a tuple.

    Args:
        items: The pytrees.

    Returns:
        A :class:`GroupedSchemes`, or ``tuple(items)``.
    """
    items = list(items)
    if len(items) < 2 or not is_concrete(items):
        return tuple(items)
    groups: dict = {}
    for index, item in enumerate(items):
        leaves, treedef = scimba.tree_util.tree_flatten(item)
        shapes = tuple(
            (tuple(np.shape(a)), str(getattr(a, "dtype", ""))) for a in leaves
        )
        groups.setdefault((treedef, shapes), []).append(index)
    if len(groups) == len(items):
        return tuple(items)
    return GroupedSchemes(items, tuple(tuple(g) for g in groups.values()))


def _flatten_grouped(grouped: GroupedSchemes) -> tuple:
    """``GroupedSchemes`` as a pytree: the group-stacked patches, groups static."""
    return grouped._stacked_groups(), grouped.members


def _unflatten_grouped(members: tuple, stacked: Any) -> GroupedSchemes:
    """The traced rebuild: patches sliced from the stacked groups on demand."""
    return GroupedSchemes(None, members, stacked)


scimba.tree_util.register_pytree_node(
    GroupedSchemes, _flatten_grouped, _unflatten_grouped
)


def _stack(schemes: list) -> Any:
    """One scheme pytree with a leading patch axis on every leaf."""
    return stack_pytrees(*schemes)


@scimba.jit
def _face_weights(per_patch: tuple, slots: Any, cells: Any) -> scimba.xp.ndarray:
    """The local prolongation of the cell on one side of each face, one call."""
    return scimba.xp.stack(per_patch)[slots, cells]


@functools.partial(scimba.jit, static_argnums=0)
def _glue_factors(cls: type, scheme: Any, d: scimba.xp.ndarray) -> tuple:
    """The three linear factors of a patch's glue, flat: slope, row factor, identity."""
    ones, zeros = scimba.xp.ones_like(d), scimba.xp.zeros_like(d)
    slope = scimba.jvp(lambda dd: cls._interface_dofs(scheme, dd), (d,), (ones,))[1]
    row_factor = scimba.jvp(
        lambda p, q: cls._finalise(scheme, p, q), (zeros, d), (ones, zeros)
    )[1]
    identity = scimba.jvp(
        lambda p, q: cls._finalise(scheme, p, q), (zeros, d), (zeros, ones)
    )[1]
    return slope.reshape(-1), row_factor.reshape(-1), identity.reshape(-1)


def _with_pde(scheme: Any, pde: Any) -> Any:
    """``scheme`` seeing ``pde``, closed over rather than stacked into the vmap."""
    if pde is None:
        return scheme
    seen = copy.copy(scheme)
    seen.pde = pde
    return seen


def _slot_bytes(stacked: Any) -> int:
    """Bytes of one member of a stacked pytree (leaves have a leading patch axis)."""
    return sum(
        int(leaf.nbytes) // max(int(leaf.shape[0]), 1)
        for leaf in scimba.tree_util.tree_flatten(stacked)[0]
        if hasattr(leaf, "nbytes") and getattr(leaf, "ndim", 0) > 0
    )


def _cell_value(variables: Any, theta: Any, values: Any) -> Any:
    """``sum_i theta_i phi_i`` of one cell."""
    contract = getattr(type(variables), "cell_value", None)
    if contract is not None:
        return contract(theta, values)
    return scimba.xp.einsum("iv,iv->v", theta, values)


def _on_piece(variables: Any, dofs: Any, xi: Any, by_logical: bool) -> tuple:
    """One patch at its logical points ``xi``: ``(F_p(xi), field(F_p(xi)))``."""
    mesh = variables.mesh
    x = mesh.mapping.local_mapping(xi)
    if not by_logical:
        values = scimba.vmap(
            lambda point: type(variables).local_evaluate_pure(variables, dofs, point)
        )(x)
        return x, values

    def read(point_logical):
        cell = mesh._cells_from_logical(point_logical[scimba.xp.newaxis, :])[1][0]
        point_hat = mesh._cell_to_unit_hypercube(cell, point_logical)
        theta = type(variables).cell_coefficients(variables, dofs, cell)
        basis = variables.trial_basis
        values = basis.local_basis_by_logical(point_hat, cell, basis.mesh)
        return _cell_value(variables, theta, values)

    return x, scimba.vmap(read)(xi)


def _select(stacked: Any, slot: Any) -> Any:
    """The ``slot``-th member of a stacked pytree; ``slot`` may be traced."""
    # In bounds by construction: skips the index arithmetic `x[slot]` traces.
    return scimba.tree.map(
        lambda x: scimba.lax.dynamic_index_in_dim(x, slot, 0, keepdims=False), stacked
    )


def _owning_pre_computation(method: Any) -> Any:
    """Run a container's ``method(cls, scheme, flat, ...)`` holding the values."""

    @functools.wraps(method)
    def wrapped(cls: Any, scheme_pytree: Any, flat: Any, *args: Any, **kwargs: Any):
        with scheme_pytree._pre_computation_context(flat):
            return method(cls, scheme_pytree, flat, *args, **kwargs)

    return wrapped


class BlockStructuredScheme(Galerkin):
    """Several patch schemes solved as one system.

    Patches are batched by ``(treedef, leaf shapes)``: callables and models must
    be the same objects across patches meant to share a group.

    Args:
        block_mesh: The patches and their interface pairing.
        schemes: One scheme per patch, in patch order, with boundary conditions
            on the physical sides only.
        flux: The interface flux; ``None`` takes each face's left patch flux.
        interface_geometry: ``False`` for a Galerkin-projected coarse level,
            which keeps the face topology and assembles no face.
        groups: The patch groups, ``(patch, ...)`` per group, when another
            container decides them (a multi-space container's space
            containers take its groups); ``None`` sorts the patches by
            structure.

    Raises:
        ValueError: If the interface flux is the same object as a patch's flux.
        NotImplementedError: If a patch carries a nonlocal boundary term and
            this container does not assemble it across its patches.

    Attributes:
        block_mesh: The block mesh.
        schemes: The per-patch schemes, the only pytree children.
        block_sizes: Number of scalar DOFs each patch contributes.
        group_members: ``(patch, ...)`` per group, in stacking order (static).
        face_groups: ``((group_left, group_right), faces)``, one traced call each.
    """

    #: Defaults of :meth:`solve_linear`'s Krylov solver (``minres`` for a saddle point).
    KRYLOV_DEFAULTS: dict = {}

    #: Whether patches are glued by a face term (False when they share DOFs).
    _glues_weakly = True

    @property
    def pde(self):
        """The model: ``shared_pde`` when the container owns it, else patch 0's.

        Read this, never ``schemes[i].pde``, which is a frozen copy.
        """
        shared = getattr(self, "shared_pde", None)
        return shared if shared is not None else self.schemes[0].pde

    @pde.setter
    def pde(self, model: Any) -> None:
        """Replace the shared model (a container whose patches share one).

        Args:
            model: The new model.

        Raises:
            ValueError: If the patches carry models of their own.
        """
        if getattr(self, "shared_pde", None) is None:
            raise ValueError(
                "this container's patches carry models of their own: replace "
                "them patch by patch"
            )
        self.shared_pde = model

    def __init__(
        self,
        block_mesh: Any,
        schemes: list,
        flux: Any = None,
        interface_geometry: bool = True,
        groups: tuple | None = None,
    ):
        # Patches are read through the one-array API (blocks and DOFs per patch),
        # unless a subclass says otherwise (`_as_patch`).
        schemes = [self._as_patch(s) for s in schemes]
        # Galerkin.__init__ is not called: `pde` is a property, patches set `dim`.
        if flux is not None and any(flux is getattr(s, "flux", None) for s in schemes):
            raise ValueError(
                "the interface flux is the same OBJECT as a patch's own flux. "
                "It would then sit in this container's pytree twice -- once "
                "here, once inside that patch -- and a transformation would "
                "give the two copies separate leaves. Pass flux=None, which "
                "means 'every face takes its left patch's flux', or build a "
                "separate instance."
            )
        if not hasattr(type(self), "_global_nonlocal_operators") and any(
            getattr(s, "_nonlocal", ()) for s in schemes
        ):
            raise NotImplementedError(
                f"{type(self).__name__} does not assemble a nonlocal boundary "
                "term across its patches (each patch would couple its own faces "
                "only); ConformingBlockStructuredFEscheme does."
            )
        self.block_mesh = block_mesh
        # The point locator reads the patches' geometry in numpy: a block mesh
        # builds it on first use, outside any trace (`locator`), so a level
        # that is never evaluated (a coarse multigrid level) does not pay it.
        # Another mesh: a dummy location builds it here, concretely (it used to
        # compile the whole locator op by op: 316 programs, 6 s on an 80-patch
        # flux-aligned mesh).
        if not hasattr(block_mesh, "locator") and hasattr(block_mesh, "locate"):
            block_mesh.locate(scimba.xp.zeros((1, self._patch_mesh(schemes[0]).dim)))
        # One model for the container when the patches share it (a pytree would
        # flatten it once per patch).
        shared = schemes[0].pde
        if len(schemes) > 1 and all(s.pde is shared for s in schemes):
            self.shared_pde = shared
            schemes = [copy.copy(s) for s in schemes]
            for scheme in schemes:
                scheme.pde_owned_by_parent = True
        else:
            self.shared_pde = None
        # Stable fast volume plan (it joins the grouping key), set on copies.
        schemes = [
            copy.copy(s).use_stable_plan() if hasattr(s, "use_stable_plan") else s
            for s in schemes
        ]
        if any(hasattr(s, "use_stable_plan") for s in schemes):
            # one sum-factorisation probe per group of patches of one structure
            from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
                preparation_deferred,
                prepare_stable_groups,
            )

            if preparation_deferred():
                # a Galerkin-coarsened level: never assembled, never prepared
                for s in schemes:
                    if hasattr(s, "_skip_preparation"):
                        s._skip_preparation = True
            else:
                prepare_stable_groups(schemes)
        self.schemes = schemes
        self.flux = flux
        self.block_shapes = tuple(self._patch_dofs_shape(s) for s in schemes)
        self.block_sizes = tuple(int(np.prod(shape)) for shape in self.block_shapes)
        self.group_members, self.group_of_patch = self._build_groups(groups)
        if len(self.schemes) >= GROUP_SCHEMES_FROM:
            self.schemes = GroupedSchemes(self.schemes, self.group_members)
        # Traces only for a weak gluing or face terms on top of a strong one;
        # their geometry only for a level that assembles its faces.
        if self._glues_weakly or flux is not None:
            self.traces = block_mesh.interface_traces(geometry=interface_geometry)
            self.face_groups = self._build_face_groups()
        else:
            self.traces, self.face_groups = None, []

    # ── Grouping ──────────────────────────────────────────────────────────────

    @staticmethod
    def _as_patch(scheme: Any) -> Any:
        """A patch as this container reads it: the one-array API by default."""
        return scheme.as_mono_space() if hasattr(scheme, "as_mono_space") else scheme

    @staticmethod
    def _patch_mesh(scheme: Any) -> Any:
        """The mesh of a patch (its first space's)."""
        spaces = getattr(scheme, "variables_list", None)
        return spaces[0].mesh if spaces else scheme.variables.mesh

    @staticmethod
    def _patch_dofs_shape(scheme: Any) -> tuple:
        """The shape of a patch's DOF block in the container's flat layout."""
        return tuple(scheme.variables.dofsl.shape)

    def _build_groups(self, groups: tuple | None = None):
        """Patches sorted by ``(treedef, leaf shapes)``, as patch indices."""
        if groups is not None:
            members = tuple(tuple(int(p) for p in patches) for patches in groups)
            if sorted(p for patches in members for p in patches) != list(
                range(len(self.schemes))
            ):
                raise ValueError(
                    f"the given groups {members} do not hold each of the "
                    f"{len(self.schemes)} patches once."
                )
        else:
            buckets: dict = {}
            for patch, scheme in enumerate(self.schemes):
                leaves, treedef = scimba.tree_util.tree_flatten(scheme)
                key = (treedef, tuple(scimba.xp.shape(leaf) for leaf in leaves))
                buckets.setdefault(key, []).append(patch)
            members = tuple(tuple(patches) for patches in buckets.values())
        group_of_patch = [0] * len(self.schemes)
        for index, patches in enumerate(members):
            for patch in patches:
                group_of_patch[patch] = index
        return members, tuple(group_of_patch)

    def _build_face_groups(self):
        """Interface faces sorted by the pair of patch groups they join."""
        buckets: dict = {}
        for face in range(self.block_mesh.n_interface_faces):
            left = self.group_of_patch[self.traces.patch_left[face]]
            right = self.group_of_patch[self.traces.patch_right[face]]
            buckets.setdefault((left, right), []).append(face)
        return [(pair, np.asarray(rows)) for pair, rows in buckets.items()]

    @staticmethod
    def _group(scheme_pytree: Any, index: int) -> Any:
        """One group's schemes, stacked, plus a representative."""
        members = scheme_pytree.group_members[index]
        schemes = scheme_pytree.schemes
        if isinstance(schemes, GroupedSchemes):
            stacked, example = schemes.stacked(index), schemes[members[0]]
        else:
            patches = [schemes[patch] for patch in members]
            stacked, example = _stack(patches), patches[0]
        if scheme_pytree.shared_pde is not None:
            # The traced model, kept out of the vmap (`_with_pde` closes over it).
            example = copy.copy(example)
            example.pde = scheme_pytree.shared_pde
        return stacked, example

    # ── What a subclass says ──────────────────────────────────────────────────

    @staticmethod
    def _patch_residual(scheme: Any, dofs: Any) -> Any:
        """The patch's own residual, as if it were alone. Flat."""
        raise NotImplementedError

    @staticmethod
    def _interface_dofs(scheme: Any, dofs: Any) -> Any:
        """The DOFs the interface term reads: identity for DG, lifted for CG-FEM."""
        return dofs

    @staticmethod
    def _patch_element_matrices(scheme: Any, dofs: Any) -> Any:
        """The patch's element matrices at ``dofs`` (its Jacobian in blocks)."""
        raise NotImplementedError

    @classmethod
    def _patch_element_matrices_and_residual(cls, scheme: Any, dofs: Any) -> Any:
        """The patch's element matrices and its residual at ``dofs``."""
        return cls._patch_element_matrices(scheme, dofs), cls._patch_residual(
            scheme, dofs
        )

    @staticmethod
    def _patch_galerkin_projector(
        fine_blocks: Any, prolongation: tuple, coarse_scheme: Any, fine_scheme: Any
    ) -> Any:
        """The patch's projector ``P^T A_h P``, from its fine blocks' pattern."""
        raise NotImplementedError

    @classmethod
    def galerkin_projector(
        cls,
        fine_blocks: tuple,
        prolongations: list,
        coarse_container: Any,
        fine_scheme: Any = None,
    ) -> ContainerProjector:
        """The container's projector ``P^T A_h P``.

        Block-diagonal by patch; each interface face block is sandwiched by its
        two cells' local prolongations. The affine glue is not projected.

        Args:
            fine_blocks: The fine container's :meth:`element_matrices`, concrete.
            prolongations: One ``local_prolongation()`` per patch, in patch order.
            coarse_container: The coarse container, grouped like the fine one.
            fine_scheme: The fine container, handed to the patches that need it.

        Returns:
            A :class:`~scimba_jax.linear_approximation.galerkin.projection.
            ContainerProjector`.
        """
        _, patch_blocks, face_blocks = fine_blocks
        groups = coarse_container.group_members
        members = []
        for group_index, patches in enumerate(groups):
            members.append(
                [
                    cls._patch_galerkin_projector(
                        take_slot(patch_blocks[group_index], slot),
                        prolongations[patch],
                        coarse_container.schemes[patch],
                        None if fine_scheme is None else fine_scheme.schemes[patch],
                    )
                    for slot, patch in enumerate(patches)
                ]
            )
        faces = []
        for ((left, right), _), group in zip(coarse_container.face_groups, face_blocks):
            _, _, _, _, slots_l, slots_r, cells_l, cells_r = group
            slots_l_np, slots_r_np = np.asarray(slots_l), np.asarray(slots_r)
            cells_l_np, cells_r_np = np.asarray(cells_l), np.asarray(cells_r)
            parent_l = np.stack([np.asarray(prolongations[p][1]) for p in groups[left]])
            parent_r = np.stack(
                [np.asarray(prolongations[p][1]) for p in groups[right]]
            )
            faces.append(
                (
                    _face_weights(
                        tuple(prolongations[p][0] for p in groups[left]),
                        slots_l,
                        cells_l,
                    ),
                    _face_weights(
                        tuple(prolongations[p][0] for p in groups[right]),
                        slots_r,
                        cells_r,
                    ),
                    slots_l,
                    slots_r,
                    scimba.xp.asarray(parent_l[slots_l_np, cells_l_np]),
                    scimba.xp.asarray(parent_r[slots_r_np, cells_r_np]),
                )
            )
        return ContainerProjector(members, faces, coarse_container._initial_dofs())

    @classmethod
    def galerkin_blocks(
        cls,
        fine_blocks: tuple,
        prolongations: list,
        coarse_container: Any,
        fine_scheme: Any = None,
    ) -> tuple:
        """The container's coarse blocks: :meth:`galerkin_projector` applied.

        Args:
            fine_blocks: The fine container's :meth:`element_matrices`.
            prolongations: One ``local_prolongation()`` per patch.
            coarse_container: The coarse container.
            fine_scheme: The fine container.

        Returns:
            ``(dofsl, patch_blocks, face_blocks)`` in the coarse layout.
        """
        return cls.galerkin_projector(
            fine_blocks, prolongations, coarse_container, fine_scheme
        )(fine_blocks)

    @staticmethod
    def _patch_block_apply(scheme: Any, blocks: Any, x: Any) -> Any:
        """``J_patch x`` from the patch's own element matrices."""
        raise NotImplementedError

    @staticmethod
    def _cell_dof_indices(example: Any, cell: Any) -> Any:
        """The flat (patch-local) DOF indices of one cell, ``(nb_basis * out_dim,)``."""
        raise NotImplementedError

    @staticmethod
    def _cell_dofs(example: Any, dofs: Any, cell: Any) -> Any:
        """The coefficients of one cell, read out of the patch's DOF block."""
        raise NotImplementedError

    @staticmethod
    def _scatter(example: Any, parts: Any, slots: Any, cells: Any, rows: Any) -> Any:
        """Add a batch of faces' rows to their patches' residual blocks."""
        raise NotImplementedError

    @staticmethod
    def _finalise(scheme: Any, part: Any, dofs: Any) -> Any:
        """Last word on one patch's rows, after the interface terms."""
        return part

    # ── The system ────────────────────────────────────────────────────────────

    @property
    def n_dofs(self) -> int:
        """Total scalar DOFs, all patches together."""
        return int(sum(self.block_sizes))

    def split(self, flat: scimba.xp.ndarray) -> list:
        """A flat DOF vector as one block per patch, in each patch's own shape.

        Args:
            flat: The flat DOF vector, in the container's layout.

        Returns:
            One block per patch, each in the patch's own shape.
        """
        blocks, start = [], 0
        for size, shape in zip(self.block_sizes, self.block_shapes):
            blocks.append(flat[start : start + size].reshape(shape))
            start += size
        return blocks

    # ── The model's pre-computation, on the whole field ──────────────────────

    def field(self, flat: scimba.xp.ndarray) -> Any:
        """The solution at these DOFs: the container's variables holding them.

        Args:
            flat: The DOFs, in the container's layout.

        Returns:
            The :class:`BlockStructuredVariables` at those DOFs (each patch's
            block, lifted in FEM, flat in patch order).
        """
        blocks = self._pre_computation_dofs(flat)
        return with_dofs(
            self.variables,
            scimba.xp.concatenate([block.reshape(-1) for block in blocks]),
        )

    def _pre_computation_dofs(self, flat: scimba.xp.ndarray) -> list:
        """Each patch's DOFs as its model sees them (lifted where FEM lifts)."""
        shared = self.shared_pde
        return [
            type(self)._interface_dofs(_with_pde(scheme, shared), block)
            for scheme, block in zip(self.schemes, self.split(flat))
        ]

    def _pre_computation_context(self, flat: scimba.xp.ndarray) -> Any:
        """The model's values on the whole field, or a null context."""
        if _OWNED.get() or not has_pre_computation(self):
            return contextlib.nullcontext()
        return owned_pre_computation(self.pde, self.field(flat))

    @classmethod
    @_owning_pre_computation
    def _assembly_scheme_pure(
        cls, scheme_pytree: Any, flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The whole residual: patches batched per group, faces per group pair."""
        stacks = [
            cls._group(scheme_pytree, index)
            for index in range(len(scheme_pytree.group_members))
        ]
        blocks = scheme_pytree.split(flat)
        stacked_dofs = [
            scimba.xp.stack([blocks[p] for p in members])
            for members in scheme_pytree.group_members
        ]
        shared = scheme_pytree.shared_pde
        parts = [
            scimba.vmap(lambda sch, d: cls._patch_residual(_with_pde(sch, shared), d))(
                stacked, dofs
            ).reshape(dofs.shape)
            for (stacked, _), dofs in zip(stacks, stacked_dofs)
        ]
        coupling = [
            scimba.vmap(lambda sch, d: cls._interface_dofs(_with_pde(sch, shared), d))(
                stacked, dofs
            )
            for (stacked, _), dofs in zip(stacks, stacked_dofs)
        ]

        for (left, right), faces in scheme_pytree.face_groups:
            rows_left, rows_right, slots_left, slots_right, cells_left, cells_right = (
                cls._face_group_rows(
                    scheme_pytree, stacks, left, right, faces, coupling
                )
            )
            parts[left] = cls._scatter(
                stacks[left][1], parts[left], slots_left, cells_left, rows_left
            )
            parts[right] = cls._scatter(
                stacks[right][1], parts[right], slots_right, cells_right, rows_right
            )

        out = [None] * len(scheme_pytree.schemes)
        for members, (stacked, _), part, dofs in zip(
            scheme_pytree.group_members, stacks, parts, stacked_dofs
        ):
            final = scimba.vmap(
                lambda sch, pa, d: cls._finalise(_with_pde(sch, shared), pa, d)
            )(stacked, part, dofs)
            for slot, patch in enumerate(members):
                out[patch] = final[slot]
        return scimba.xp.concatenate([part.reshape(-1) for part in out])

    @staticmethod
    def _over_face_group(
        scheme_pytree: Any, left: int, right: int, faces: Any, per_face: Any
    ) -> tuple:
        """``per_face(slot_l, slot_r, cell_l, cell_r, trace)`` over a face group.

        Returns ``(result, slots_left, slots_right, cells_left, cells_right)``.
        """
        traces = scheme_pytree.traces
        if scimba.xp.size(traces.points) == 0 and traces.patch_left:
            raise ValueError(
                "this container was built with interface_geometry=False: it can "
                "group its faces and place projected face blocks, not assemble "
                "them. Build the level that assembles with the geometry."
            )
        members_left = scheme_pytree.group_members[left]
        members_right = scheme_pytree.group_members[right]
        slots_left = scimba.xp.asarray(
            [members_left.index(traces.patch_left[f]) for f in faces]
        )
        slots_right = scimba.xp.asarray(
            [members_right.index(traces.patch_right[f]) for f in faces]
        )
        cells_left = scimba.xp.asarray([traces.cell_left[f] for f in faces])
        cells_right = scimba.xp.asarray([traces.cell_right[f] for f in faces])
        take = faces

        def one_face(slot_l, slot_r, cell_l, cell_r, *geometry):
            points, weights, normals, xl, xr, glc, glj, grc, grj = geometry
            trace = _FaceTrace(
                cell_l, cell_r, points, weights, normals, xl, xr, (glc, glj), (grc, grj)
            )
            return per_face(slot_l, slot_r, cell_l, cell_r, trace)

        out = scimba.vmap(one_face)(
            slots_left,
            slots_right,
            cells_left,
            cells_right,
            scimba.xp.asarray(traces.points[take]),
            scimba.xp.asarray(traces.weights[take]),
            scimba.xp.asarray(traces.normals[take]),
            scimba.xp.asarray(traces.x_hat_left[take]),
            scimba.xp.asarray(traces.x_hat_right[take]),
            # Stored expansion, so the flux does not re-derive it per basis call.
            scimba.xp.asarray(traces.geom_left[0][take]),
            scimba.xp.asarray(traces.geom_left[1][take]),
            scimba.xp.asarray(traces.geom_right[0][take]),
            scimba.xp.asarray(traces.geom_right[1][take]),
        )
        return out, slots_left, slots_right, cells_left, cells_right

    @classmethod
    def _face_group_rows(
        cls,
        scheme_pytree: Any,
        stacks: Any,
        left: int,
        right: int,
        faces: Any,
        coupling: Any,
    ) -> Any:
        """The interface rows of one group of faces, in one traced call."""
        stacked_left, stacked_right = stacks[left][0], stacks[right][0]

        def per_face(slot_l, slot_r, cell_l, cell_r, trace):
            return interface_flux_rows(
                _with_pde(_select(stacked_left, slot_l), scheme_pytree.shared_pde),
                _with_pde(_select(stacked_right, slot_r), scheme_pytree.shared_pde),
                coupling[left][slot_l],
                coupling[right][slot_r],
                trace,
                flux=scheme_pytree.flux,
            )

        rows, *where = cls._over_face_group(scheme_pytree, left, right, faces, per_face)
        return (*rows, *where)

    @property
    def linearization(self) -> str:
        """How the Krylov solve applies the Jacobian, read off the patches.

        Returns:
            ``"jvp"`` or ``"blocks"``.

        Raises:
            ValueError: If the patches disagree.
        """
        modes = {getattr(scheme, "linearization", "jvp") for scheme in self.schemes}
        if len(modes) != 1:
            raise ValueError(
                f"the patches disagree on their linearization: {sorted(modes)}. "
                "Build every patch with the same `linearization=`."
            )
        return modes.pop()

    @classmethod
    def _face_group_blocks_and_rows(
        cls,
        scheme_pytree: Any,
        stacks: Any,
        left: int,
        right: int,
        faces: Any,
        coupling: Any,
    ) -> Any:
        """The face blocks of one face group and its rows, from one trace."""
        (stacked_left, example_left), (stacked_right, example_right) = (
            stacks[left],
            stacks[right],
        )

        def per_face(slot_l, slot_r, cell_l, cell_r, trace):
            shared = scheme_pytree.shared_pde
            scheme_l = _with_pde(_select(stacked_left, slot_l), shared)
            scheme_r = _with_pde(_select(stacked_right, slot_r), shared)
            theta_l = cls._cell_dofs(example_left, coupling[left][slot_l], cell_l)
            theta_r = cls._cell_dofs(example_right, coupling[right][slot_r], cell_r)

            def rows(tl, tr):
                return interface_flux_rows(
                    scheme_l,
                    scheme_r,
                    tl,
                    tr,
                    trace,
                    flux=scheme_pytree.flux,
                    dofsl_is_gathered=True,
                )

            # `jacrev` spelled out with `vjp`, to keep the primal.
            (rows_l, rows_r), pullback = scimba.vjp(rows, theta_l, theta_r)
            eye_l = scimba.xp.eye(scimba.xp.size(rows_l)).reshape(
                (scimba.xp.size(rows_l),) + rows_l.shape
            )
            eye_r = scimba.xp.eye(scimba.xp.size(rows_r)).reshape(
                (scimba.xp.size(rows_r),) + rows_r.shape
            )
            zero_l, zero_r = scimba.xp.zeros_like(rows_l), scimba.xp.zeros_like(rows_r)
            ll, lr = scimba.vmap(lambda e: pullback((e, zero_r)))(eye_l)
            rl, rr = scimba.vmap(lambda e: pullback((zero_l, e)))(eye_r)
            return (
                ll.reshape(rows_l.shape + theta_l.shape),
                lr.reshape(rows_l.shape + theta_r.shape),
                rl.reshape(rows_r.shape + theta_l.shape),
                rr.reshape(rows_r.shape + theta_r.shape),
                rows_l,
                rows_r,
            )

        (*blocks, rows_left, rows_right), *where = cls._over_face_group(
            scheme_pytree, left, right, faces, per_face
        )
        return (*blocks, *where), (rows_left, rows_right)

    @classmethod
    def element_matrices(cls, scheme_pytree: Any, flat: scimba.xp.ndarray) -> tuple:
        """The container's Jacobian at ``flat``, in blocks.

        The affine glue (:meth:`_interface_dofs`, :meth:`_finalise`) is not
        assembled: :meth:`_block_apply` applies it by ``jvp``.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise.

        Returns:
            ``(dofsl, patch_blocks, face_blocks)``, blocks per group and per face group.
        """
        return element_blocks(cls, scheme_pytree, flat)

    @classmethod
    @_owning_pre_computation
    def element_matrices_and_residual(cls, scheme_pytree: Any, flat: scimba.xp.ndarray):
        """The container's Jacobian in blocks and its residual, from one trace.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise and take the residual.

        Returns:
            ``(blocks, residual)``: :meth:`element_matrices` and the flat residual.
        """
        stacks = [
            cls._group(scheme_pytree, index)
            for index in range(len(scheme_pytree.group_members))
        ]
        shared = scheme_pytree.shared_pde
        blocks = scheme_pytree.split(flat)
        stacked_dofs = [
            scimba.xp.stack([blocks[p] for p in members])
            for members in scheme_pytree.group_members
        ]
        both = [
            scimba.vmap(
                lambda sch, d: cls._patch_element_matrices_and_residual(
                    _with_pde(sch, shared), d
                )
            )(stacked, dofs)
            for (stacked, _), dofs in zip(stacks, stacked_dofs)
        ]
        patch_blocks = [patch_block for patch_block, _ in both]
        parts = [
            residual.reshape(dofs.shape)
            for (_, residual), dofs in zip(both, stacked_dofs)
        ]
        coupling = [
            scimba.vmap(lambda sch, d: cls._interface_dofs(_with_pde(sch, shared), d))(
                stacked, dofs
            )
            for (stacked, _), dofs in zip(stacks, stacked_dofs)
        ]
        face_blocks = []
        for (left, right), faces in scheme_pytree.face_groups:
            group_blocks, (rows_left, rows_right) = cls._face_group_blocks_and_rows(
                scheme_pytree, stacks, left, right, faces, coupling
            )
            face_blocks.append(group_blocks)
            _, _, _, _, slots_left, slots_right, cells_left, cells_right = group_blocks
            parts[left] = cls._scatter(
                stacks[left][1], parts[left], slots_left, cells_left, rows_left
            )
            parts[right] = cls._scatter(
                stacks[right][1], parts[right], slots_right, cells_right, rows_right
            )

        out = [None] * len(scheme_pytree.schemes)
        for members, (stacked, _), part, dofs in zip(
            scheme_pytree.group_members, stacks, parts, stacked_dofs
        ):
            final = scimba.vmap(
                lambda sch, pa, d: cls._finalise(_with_pde(sch, shared), pa, d)
            )(stacked, part, dofs)
            for slot, patch in enumerate(members):
                out[patch] = final[slot]
        residual = scimba.xp.concatenate([part.reshape(-1) for part in out])
        return (flat, tuple(patch_blocks), tuple(face_blocks)), residual

    @classmethod
    def block_operator(cls, scheme_pytree: Any, flat: scimba.xp.ndarray):
        """The container's Jacobian at ``flat``, assembled once, as ``x -> J x``.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise.

        Returns:
            ``x -> J x`` on flat vectors of the container's layout.
        """
        blocks = cls.element_matrices(scheme_pytree, flat)
        return lambda x: cls._block_apply(scheme_pytree, blocks, x)

    @classmethod
    def _block_apply(cls, scheme_pytree: Any, blocks: tuple, x: scimba.xp.ndarray):
        """``J x`` from :meth:`element_matrices`."""
        flat, patch_blocks, face_blocks = blocks
        stacks = [
            cls._group(scheme_pytree, index)
            for index in range(len(scheme_pytree.group_members))
        ]
        shared = scheme_pytree.shared_pde
        dofs_blocks = scheme_pytree.split(flat)
        stacked_dofs = [
            scimba.xp.stack([dofs_blocks[p] for p in members])
            for members in scheme_pytree.group_members
        ]
        pairs = [pair for pair, _ in scheme_pytree.face_groups]

        x_blocks = scheme_pytree.split(x)
        stacked_x = [
            scimba.xp.stack([x_blocks[p] for p in members])
            for members in scheme_pytree.group_members
        ]
        parts = [
            scimba.vmap(
                lambda sch, b, v: cls._patch_block_apply(_with_pde(sch, shared), b, v)
            )(stacked, pb, v).reshape(v.shape)
            for (stacked, _), pb, v in zip(stacks, patch_blocks, stacked_x)
        ]
        # The lifting is affine: its jvp is its action on the interface DOFs.
        coupling_x = [
            scimba.vmap(
                lambda sch, d, v: scimba.jvp(
                    lambda dd: cls._interface_dofs(_with_pde(sch, shared), dd),
                    (d,),
                    (v,),
                )[1]
            )(stacked, d, v)
            for (stacked, _), d, v in zip(stacks, stacked_dofs, stacked_x)
        ]
        for (left, right), group in zip(pairs, face_blocks):
            ll, lr, rl, rr, slots_l, slots_r, cells_l, cells_r = group
            example_l, example_r = stacks[left][1], stacks[right][1]
            theta_l = scimba.vmap(
                lambda slot, cell: cls._cell_dofs(
                    example_l, coupling_x[left][slot], cell
                )
            )(slots_l, cells_l)
            theta_r = scimba.vmap(
                lambda slot, cell: cls._cell_dofs(
                    example_r, coupling_x[right][slot], cell
                )
            )(slots_r, cells_r)
            rows_l = scimba.xp.einsum("fiajb,fjb->fia", ll, theta_l) + scimba.xp.einsum(
                "fiajb,fjb->fia", lr, theta_r
            )
            rows_r = scimba.xp.einsum("fiajb,fjb->fia", rl, theta_l) + scimba.xp.einsum(
                "fiajb,fjb->fia", rr, theta_r
            )
            parts[left] = cls._scatter(example_l, parts[left], slots_l, cells_l, rows_l)
            parts[right] = cls._scatter(
                example_r, parts[right], slots_r, cells_r, rows_r
            )
        out = [None] * len(scheme_pytree.schemes)
        for members, (stacked, _), part, d, v in zip(
            scheme_pytree.group_members, stacks, parts, stacked_dofs, stacked_x
        ):
            # _finalise is affine in (part, dofs): its jvp is its action.
            final = scimba.vmap(
                lambda sch, pa, dd, vv: scimba.jvp(
                    lambda p, q: cls._finalise(_with_pde(sch, shared), p, q),
                    (scimba.xp.zeros_like(pa), dd),
                    (pa, vv),
                )[1]
            )(stacked, part, d, v)
            for slot, patch in enumerate(members):
                out[patch] = final[slot]
        return scimba.xp.concatenate([part.reshape(-1) for part in out])

    @classmethod
    def coo_from_blocks(cls, scheme_pytree: Any, blocks: tuple) -> tuple:
        """The container's Jacobian as ``(values, rows, cols)`` triplets.

        Patch triplets, interface face rectangles, and the affine glue read off
        :meth:`_interface_dofs` and :meth:`_finalise` by ``jvp``.

        Args:
            scheme_pytree: The container.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            ``(values, rows, cols)``, duplicates allowed.
        """
        flat, patch_blocks, face_blocks = blocks
        shared = scheme_pytree.shared_pde
        starts = np.concatenate([[0], np.cumsum(scheme_pytree.block_sizes)])
        dofs_blocks = scheme_pytree.split(flat)
        values, rows, cols = [], [], []
        # The glue's coefficients, per patch, flat over the patch's slice.
        slope, row_factor, identity = {}, {}, {}
        for group_index, members in enumerate(scheme_pytree.group_members):
            for slot, patch in enumerate(members):
                scheme = _with_pde(scheme_pytree.schemes[patch], shared)
                stacked_blocks = patch_blocks[group_index]
                # Eager slice (not `take_slot`): index leaves must stay concrete
                # under the jit of `_inverse_diagonal`.
                own = scimba.tree_util.tree_map(
                    lambda a, _s=slot: a[_s], stacked_blocks
                )
                v, r, c = type(scheme).coo_from_blocks(scheme, own)
                values.append(v)
                rows.append(np.asarray(r) + starts[patch])
                cols.append(np.asarray(c) + starts[patch])
                slope[patch], row_factor[patch], identity[patch] = _glue_factors(
                    cls, scheme, dofs_blocks[patch]
                )
        stacks = [
            cls._group(scheme_pytree, index)
            for index in range(len(scheme_pytree.group_members))
        ]
        # Per face group: a face's columns are a gather in one flat slope.
        slope_all = scimba.xp.concatenate(
            [slope[p] for p in range(len(scheme_pytree.schemes))]
        )
        for (left, right), group in zip(
            [pair for pair, _ in scheme_pytree.face_groups], face_blocks
        ):
            ll, lr, rl, rr, slots_l, slots_r, cells_l, cells_r = group
            members_l = np.asarray(scheme_pytree.group_members[left])
            members_r = np.asarray(scheme_pytree.group_members[right])
            example_l, example_r = stacks[left][1], stacks[right][1]
            patch_l = members_l[np.asarray(slots_l)]
            patch_r = members_r[np.asarray(slots_r)]
            global_l = (
                np.stack(
                    [
                        np.asarray(cls._cell_dof_indices(example_l, int(cell)))
                        for cell in np.asarray(cells_l)
                    ]
                )
                + starts[patch_l][:, None]
            )
            global_r = (
                np.stack(
                    [
                        np.asarray(cls._cell_dof_indices(example_r, int(cell)))
                        for cell in np.asarray(cells_r)
                    ]
                )
                + starts[patch_r][:, None]
            )
            n_faces = global_l.shape[0]
            for block, row_global, col_global in (
                (ll, global_l, global_l),
                (lr, global_l, global_r),
                (rl, global_r, global_l),
                (rr, global_r, global_r),
            ):
                n_r, n_c = row_global.shape[1], col_global.shape[1]
                # A face entry reads the lifted neighbour: column x slope.
                scaled = (
                    block.reshape(n_faces, n_r, n_c)
                    * slope_all[scimba.xp.asarray(col_global)][:, None, :]
                )
                values.append(scaled.reshape(-1))
                rows.append(np.repeat(row_global, n_c, axis=1).reshape(-1))
                cols.append(np.tile(col_global, (1, n_r)).reshape(-1))
        rows_all, cols_all = np.concatenate(rows), np.concatenate(cols)
        values_all = scimba.xp.concatenate(values)
        # _finalise: every entry of a row scaled by its factor, plus the identity.
        patches = range(len(scheme_pytree.schemes))
        factor = scimba.xp.concatenate([row_factor[p] for p in patches])
        weight = scimba.xp.concatenate([identity[p] for p in patches])
        values_all = values_all * factor[scimba.xp.asarray(rows_all)]
        diag = np.arange(int(starts[-1]))
        return (
            scimba.xp.concatenate([values_all, weight]),
            np.concatenate([rows_all, diag]),
            np.concatenate([cols_all, diag]),
        )

    @staticmethod
    def _linearize_scheme(scheme_pytree: Any, flat: scimba.xp.ndarray):
        """The residual and the operator, per the patches' ``linearization``."""
        cls = type(scheme_pytree)
        if scheme_pytree.linearization != "blocks":
            return Galerkin._linearize_scheme(scheme_pytree, flat)
        refuse_blocks_with_global_derivative(
            scheme_pytree, f"{cls.__name__}(linearization='blocks')"
        )
        from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec

        # One trace for both: the residual is the primal of the blocks' vjp.
        blocks, residual = cls.element_matrices_and_residual(scheme_pytree, flat)
        # The blocks travel with the operator: a preconditioner reads its
        # triplets (Schwarz blocks by lookup, no probing of the patches).
        return residual, BlockMatvec(scheme_pytree, blocks, flat.shape)

    def residual(self, flat: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The residual at ``flat``. The bound spelling of the ``Galerkin`` hook.

        Args:
            flat: DOFs, in the container's flat layout.

        Returns:
            The residual, same length.
        """
        return type(self)._assembly_scheme_pure(self, flat)

    def _initial_dofs(self):
        """Zeros, flat over every patch (the container's layout)."""
        return scimba.xp.asarray(np.zeros(self.n_dofs))

    def _store_dofs(self, dofsl_sol: scimba.xp.ndarray) -> None:
        """Write a flat solution back into each patch's variables."""
        for patch, block in zip(self.schemes, self.split(dofsl_sol)):
            patch.variables.dofsl = block

    @property
    def variables(self):
        """The container's unknowns as one :class:`BlockStructuredVariables` view."""
        return BlockStructuredVariables(self)

    def solve(
        self,
        solver: Any = None,
        return_report: bool = False,
        matrix_free: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Solve the whole multi-patch system and store the result.

        The framework's jitted solve. An instance method (``Galerkin.solve`` is a
        staticmethod), so ``container.solve(...)`` works; it returns the container.

        Args:
            solver: A solver strategy; a matrix-free
                :class:`~...solvers.newton.NewtonKrylov` by default.
            return_report: Also return the :class:`SolveReport`.
            matrix_free: Accepted and ignored; a container always solves matrix-free.
            **kwargs: Settings for the default solver; exclusive with ``solver``.

        Returns:
            The container, its patches' variables holding the solution; or
            ``(container, report)`` if ``return_report`` is set.

        Raises:
            TypeError: If both ``solver`` and settings for the default one are
                given.
            ValueError: If the solver takes its operator from a preconditioner
                linearised at another point.
        """
        if solver is not None and kwargs:
            raise TypeError(
                "pass the iteration settings to the solver itself, not to "
                f"solve(): got {sorted(kwargs)} alongside "
                f"solver={type(solver).__name__}(...)"
            )
        solver = solver or NewtonKrylov(**kwargs)
        cls = type(self)
        dofsl_init = self._initial_dofs()
        check = getattr(solver, "linearisation_point_ok", None)
        if check is not None and not check(dofsl_init):
            raise ValueError(
                "the solver would take its operator from the preconditioner, "
                "which is linearised at another point than the container's DOFs: "
                "a stale operator solves another system. Use operator_source='own'."
            )
        dofsl, report = jitted_solve(
            solver,
            cls._make_assembly_fn(),
            cls._make_jacobian_fn() if solver.needs_jacobian else None,
            cls._make_jvp_base_fn() if solver.needs_jvp else None,
            cls._make_linearize_fn() if solver.needs_linearize else None,
        )(self, dofsl_init)
        self._store_dofs(dofsl)
        return (self, report) if return_report else self

    def solve_linear(
        self, tol: float = 1e-12, return_report: bool = False, **kwargs: Any
    ) -> Any:
        """Solve as a linear problem, with :class:`~...solvers.newton.LinearKrylov`.

        Args:
            tol: Krylov tolerance, and the threshold the report uses.
            return_report: Also return the :class:`SolveReport`.
            **kwargs: Passed to the solver (``preconditioner``, ``max_iter_linear``).

        Returns:
            The flat DOF vector, also stored into the patches' variables; or
            ``(flat, report)`` if ``return_report`` is set.
        """
        kwargs = {**self.KRYLOV_DEFAULTS, **kwargs}
        out = self.solve(
            solver=LinearKrylov(tol=tol, **kwargs), return_report=return_report
        )
        flat = self.gather_global()
        return (flat, out[1]) if return_report else flat

    def gather_global(self) -> scimba.xp.ndarray:
        """The patches' DOFs as one flat vector (a conforming container overrides it).

        Returns:
            The flat DOF vector.
        """
        return scimba.xp.concatenate(
            [scheme.variables.dofsl.reshape(-1) for scheme in self.schemes]
        )

    def store(self, flat: scimba.xp.ndarray) -> None:
        """Write a flat solution back into each patch's variables.

        Args:
            flat: The solution, in the container's flat layout.
        """
        self._store_dofs(flat)


class _FaceTrace:
    """One face's geometry, as `interface_flux_rows` reads it inside a ``vmap``.

    Args:
        cell_left: The cell index on the left side.
        cell_right: The cell index on the right side.
        points: The quadrature points on the face.
        weights: The quadrature weights.
        normals: The face normals.
        xl: The left-side basis values.
        xr: The right-side basis values.
        gl: The left-side expansion, or ``None`` to recompute.
        gr: The right-side expansion, or ``None`` to recompute.
    """

    __slots__ = (
        "cell_left",
        "cell_right",
        "points",
        "weights",
        "normals",
        "x_hat_left",
        "x_hat_right",
        "geom_left",
        "geom_right",
    )

    def __init__(
        self,
        cell_left: int,
        cell_right: int,
        points: scimba.xp.ndarray,
        weights: scimba.xp.ndarray,
        normals: scimba.xp.ndarray,
        xl: scimba.xp.ndarray,
        xr: scimba.xp.ndarray,
        gl: Any = None,
        gr: Any = None,
    ):
        self.cell_left = cell_left
        self.cell_right = cell_right
        self.points = points
        self.weights = weights
        self.normals = normals
        self.x_hat_left = xl
        self.x_hat_right = xr
        # `(centre, jac)` of the expansion per side; `None` lets the flux recompute.
        self.geom_left = gl
        self.geom_right = gr


class BlockStructuredVariables:
    """A container's unknowns, presented as one variables object.

    Not a pytree; the container builds it on access. Its ``dofsl`` reads the
    patches' until one is set: ``with_dofs(container.variables, dofs)`` is then
    the field at those DOFs, as for one mesh (what the model's pre-computation
    sees). Writing into the patches is :meth:`BlockStructuredScheme.store`.

    Args:
        container: The :class:`BlockStructuredScheme` it speaks for.
    """

    def __init__(self, container: Any):
        self.container = container
        self._dofsl = None

    def _patch_blocks(self) -> list:
        """Each patch's DOFs, in the patch's shape."""
        if self._dofsl is None:
            return [patch.variables.dofsl for patch in self.container.schemes]
        if self._dofsl.ndim > 1:
            return list(self._dofsl)
        offsets = np.cumsum((0,) + self.container.block_sizes)
        return [
            self._dofsl[start:stop].reshape(shape)
            for start, stop, shape in zip(
                offsets[:-1], offsets[1:], self.container.block_shapes
            )
        ]

    @property
    def _first(self):
        """The patch that answers for all of them on questions of kind."""
        return self.container.schemes[0].variables

    @property
    def variable_type(self):
        """Scalar, field or vec (the patches agree)."""
        return self._first.variable_type

    @property
    def nb_variables(self):
        """Number of variables per patch, same for all patches."""
        return self._first.nb_variables

    @property
    def mesh(self):
        """The block-structured mesh, i.e. the one domain."""
        return self.container.block_mesh

    @property
    def ndof(self):
        """Total number of degrees of freedom across all patches."""
        return int(sum(patch.variables.ndof for patch in self.container.schemes))

    @property
    def ndof_linear(self):
        """Total scalar DOFs in the flat (linear) DOF layout."""
        return int(sum(self.container.block_sizes))

    @property
    def dofsl(self):
        """The patches' DOFs: stacked on a patch axis, or flat when ragged.

        ``ndim`` tells the two layouts apart.
        """
        if self._dofsl is not None:
            return self._dofsl
        blocks = self._patch_blocks()
        if len({block.shape for block in blocks}) > 1:
            return scimba.xp.concatenate([block.reshape(-1) for block in blocks])
        return scimba.xp.stack(blocks, axis=0)

    @property
    def dofsl_shape(self) -> tuple:
        """The shape of :attr:`dofsl`, read off the block shapes (no patch is read).

        Reading ``dofsl`` slices every patch of a traced container out of
        its stacked group (227 pieces: 0.4 s per read in a V-cycle trace).
        """
        if self._dofsl is not None:
            return tuple(self._dofsl.shape)
        shapes = [tuple(shape) for shape in self.container.block_shapes]
        if len(set(shapes)) > 1:
            return (int(sum(self.container.block_sizes)),)
        return (len(shapes), *shapes[0])

    @dofsl.setter
    def dofsl(self, value: Any):
        """Hold these DOFs (stacked, or flat in patch order); the patches keep theirs.

        Args:
            value: The DOF values.
        """
        self._dofsl = scimba.xp.asarray(value)

    def owner_of(self, container: Any, point: scimba.xp.ndarray) -> Any:
        """The patch holding ``point`` (traceable), or the nearest one if none does.

        Merit: distance outside the unit cell plus the inverse-map round-trip error.

        Args:
            container: The container holding the patch schemes.
            point: The spatial point to locate.

        Returns:
            The index of the owning (or nearest) patch.
        """

        def outside_measure(patch):
            mapping = container.schemes[patch].variables.mesh.mapping
            unit = mapping.local_inverse_mapping(point[scimba.xp.newaxis, :])[0]
            back = mapping.local_mapping(unit[scimba.xp.newaxis, :])[0]
            out = scimba.xp.maximum(scimba.xp.max(-unit), scimba.xp.max(unit - 1.0))
            return scimba.xp.maximum(out, 0.0) + scimba.xp.max(
                scimba.xp.abs(back - point)
            )

        return scimba.xp.argmin(
            scimba.xp.stack([outside_measure(p) for p in range(len(container.schemes))])
        )

    @staticmethod
    def local_evaluate_pure(
        variables_pytree: Any, dofsl: Any, point: scimba.xp.ndarray
    ) -> Any:
        """The field at one point, whichever patch it falls in.

        The owner is gathered from its stacked group; ``lax.switch`` runs over groups.

        Args:
            variables_pytree: The variables object, as JAX hands it back.
            dofsl: The DOF values, in stacked or flat form.
            point: The spatial point at which to evaluate.

        Returns:
            The field value at the point, from whichever patch contains it.
        """
        container = variables_pytree.container
        owner = variables_pytree.owner_of(container, point)
        groups = container.group_members
        slot_of_patch = [0] * len(container.schemes)
        for members in groups:
            for slot, patch in enumerate(members):
                slot_of_patch[patch] = slot
        slot = scimba.xp.asarray(slot_of_patch)[owner]
        offsets = np.cumsum((0,) + container.block_sizes)

        def dofs_of(index: int) -> Any:
            """The owner's block, in whichever layout ``dofsl`` arrived in.

            Args:
                index: The group index.

            Returns:
                The owner's DOF block, in the patch's own shape.
            """
            if dofsl.ndim > 1:
                return dofsl[owner]
            members = groups[index]
            starts = scimba.xp.asarray([offsets[p] for p in members])
            size = container.block_sizes[members[0]]
            return scimba.lax.dynamic_slice(dofsl, (starts[slot],), (size,)).reshape(
                container.block_shapes[members[0]]
            )

        def on_group(index):
            def run():
                stacked = _stack(
                    [container.schemes[p].variables for p in groups[index]]
                )
                variables = _select(stacked, slot)
                return variables.local_evaluate_pure(variables, dofs_of(index), point)

            return run

        if len(groups) == 1:  # the usual case: no branch at all
            return on_group(0)()
        group = scimba.xp.asarray(container.group_of_patch)[owner]
        return scimba.lax.switch(group, [on_group(i) for i in range(len(groups))])

    def local_evaluate(self, point: scimba.xp.ndarray) -> Any:
        """Non-differentiable form, reading the stored DOFs.

        Args:
            point: The spatial point at which to evaluate.

        Returns:
            The field value at the point.
        """
        return self.local_evaluate_pure(self, self.dofsl, point)

    def evaluate(
        self, points: scimba.xp.ndarray, chunk: int | None = None
    ) -> scimba.xp.ndarray:
        """The field on a batch: located by the block mesh, read in the cell.

        The patch and cell come from the block locator (patches ranked by
        their corner planes, the best one inverted); the value from the
        patch's logical basis there, at ``local_inverse_expansion`` of the
        located preimage: the same value, and differentiable in the point
        (the location itself is not; a velocity ``grad phi`` reads it). The
        points go ``chunk`` at a time
        (``lax.map``): a batched slot read copies the patch data once per
        point, which used to take gigabytes for thousands of points on a
        spline mesh. To sample every patch on a grid, with no location at
        all, see :meth:`evaluate_on_pieces`.

        Args:
            points: ``(n, dim)``.
            chunk: Points per chunk; ``None`` fits a memory budget of 256 MB.

        Returns:
            ``(n, nb_variables)``.
        """
        container = self.container
        if getattr(self._first.trial_basis, "local_basis_by_logical", None) is None:
            return chunked_vmap(self.local_evaluate, points, self._chunk(chunk))
        locator = container.block_mesh.locator()
        blocks = self._patch_blocks()
        groups = container.group_members
        slot_of = np.zeros(len(container.schemes), int)
        for members in groups:
            slot_of[list(members)] = np.arange(len(members))
        stacked = [
            (
                _stack([container.schemes[p].variables for p in members]),
                scimba.xp.stack([blocks[p] for p in members]),
            )
            for members in groups
        ]

        def one(point):
            patch, cell, point_hat, _ = locator.locate_one(
                scimba.lax.stop_gradient(point)
            )
            slot = scimba.xp.asarray(slot_of)[patch]

            def on_group(index):
                def run():
                    variables = _select(stacked[index][0], slot)
                    dofs = _select(stacked[index][1], slot)
                    theta = type(variables).cell_coefficients(variables, dofs, cell)
                    basis = variables.trial_basis
                    # exact in value and first derivative around the preimage
                    x_hat = basis.mesh.local_inverse_expansion(cell, point_hat, point)
                    values = basis.local_basis_by_logical(x_hat, cell, basis.mesh)
                    return _cell_value(variables, theta, values)

                return run

            if len(groups) == 1:
                return on_group(0)()
            group = scimba.xp.asarray(container.group_of_patch)[patch]
            return scimba.lax.switch(group, [on_group(i) for i in range(len(groups))])

        points = scimba.xp.asarray(points)
        read_bytes = max(
            _slot_bytes(stacked_variables) + _slot_bytes(stacked_dofs)
            for stacked_variables, stacked_dofs in stacked
        )
        size = locator.chunk_size(chunk, extra_bytes=read_bytes)
        return chunked_vmap(one, points, size)

    def locate_points(self, points: scimba.xp.ndarray) -> tuple:
        """``(patches, cells, x_hat, ok)`` of fixed points (:meth:`evaluate_located`).

        Args:
            points: ``(n, dim)``.

        Returns:
            The block locator's answer (``ok`` False outside the container).
        """
        return self.container.block_mesh.locator().locate(scimba.xp.asarray(points))

    def evaluate_located(self, located: tuple, chunk: int | None = None) -> Any:
        """The field at points already located (:meth:`locate_points`).

        No location: each point reads its cell at its unit preimage, so a
        field sampled again and again at the same points (a readout grid
        after every solve) pays the location once. Not differentiable in
        the points (they are not given).

        Args:
            located: ``(patches, cells, x_hat, ...)`` of the points.
            chunk: Points per chunk; ``None`` fits a memory budget of 256 MB.

        Returns:
            ``(n, nb_variables)``.
        """
        container = self.container
        patches, cells, x_hats = located[0], located[1], located[2]
        locator = container.block_mesh.locator()
        blocks = self._patch_blocks()
        groups = container.group_members
        slot_of = np.zeros(len(container.schemes), int)
        for members in groups:
            slot_of[list(members)] = np.arange(len(members))
        stacked = [
            (
                _stack([container.schemes[p].variables for p in members]),
                scimba.xp.stack([blocks[p] for p in members]),
            )
            for members in groups
        ]

        def one(where):
            patch, cell, x_hat = where
            slot = scimba.xp.asarray(slot_of)[patch]

            def on_group(index):
                def run():
                    variables = _select(stacked[index][0], slot)
                    dofs = _select(stacked[index][1], slot)
                    theta = type(variables).cell_coefficients(variables, dofs, cell)
                    basis = variables.trial_basis
                    values = basis.local_basis_by_logical(x_hat, cell, basis.mesh)
                    return _cell_value(variables, theta, values)

                return run

            if len(groups) == 1:
                return on_group(0)()
            group = scimba.xp.asarray(container.group_of_patch)[patch]
            return scimba.lax.switch(group, [on_group(i) for i in range(len(groups))])

        read_bytes = max(
            _slot_bytes(stacked_variables) + _slot_bytes(stacked_dofs)
            for stacked_variables, stacked_dofs in stacked
        )
        size = locator.chunk_size(chunk, extra_bytes=read_bytes)
        where = (patches, cells, x_hats)
        if int(patches.shape[0]) <= size:
            return scimba.vmap(one)(where)
        return scimba.lax.map(one, where, batch_size=int(size))

    def readout_plan(self, located: tuple) -> tuple:
        """The field at fixed located points as a fixed sparse matrix (once).

        The value at a point is ``sum_k W_k c[I_k]``: the basis functions of
        its cell at its unit preimage times the cell's coefficients, ``c``
        the patches' coefficients end to end. Everything but ``c`` is fixed:
        :meth:`evaluate_plan` is one gather and one sum, where
        :meth:`evaluate_located` reads each point's patch again (a slot copy
        per point: chunks of 64, measured 9.5 ms for 147 456 points against
        under 1 ms).

        Args:
            located: ``(patches, cells, x_hat, ...)`` (:meth:`locate_points`).

        Returns:
            ``(index, weights, located)``: ``(n, nb)`` and ``(n, nb, 1)``; both
            None where a patch's coefficients are not a gather of a
            connectivity (then :meth:`evaluate_plan` reads ``located``).
        """
        from scimba_jax.linear_approximation.variables.variables_fe import (
            VariablesFE,
        )

        container = self.container
        located = tuple(located[:3])
        variables = [scheme.variables for scheme in container.schemes]
        plain = all(
            type(v).cell_coefficients is VariablesFE.cell_coefficients
            and getattr(type(v), "cell_value", None) is None
            and getattr(v.trial_basis, "local_basis_by_logical", None) is not None
            for v in variables
        )
        if not plain:
            return None, None, located
        groups = container.group_members
        slot_of = np.zeros(len(variables), int)
        for members in groups:
            slot_of[list(members)] = np.arange(len(members))
        rows = [int(np.prod(shape[:-1])) for shape in container.block_shapes]
        offsets = np.concatenate([[0], np.cumsum(rows)[:-1]]).astype(np.int32)
        nb = max(int(np.asarray(v.connectivity).shape[1]) for v in variables)
        group_of = np.asarray(container.group_of_patch)
        stacked = [_stack([variables[p] for p in members]) for members in groups]

        def one(stacked, where):
            patch, cell, x_hat = where
            slot = scimba.xp.asarray(slot_of)[patch]

            def on_group(index):
                def run():
                    v = _select(stacked[index], slot)
                    basis = v.trial_basis
                    values = basis.local_basis_by_logical(x_hat, cell, basis.mesh)
                    idx = v.connectivity[cell].astype(scimba.xp.int32)
                    pad = nb - idx.shape[0]  # a group of fewer functions
                    idx = scimba.xp.pad(idx, (0, pad))
                    values = scimba.xp.pad(values, ((0, pad), (0, 0)))
                    return idx + scimba.xp.asarray(offsets)[patch], values

                return run

            if len(groups) == 1:
                return on_group(0)()
            group = scimba.xp.asarray(group_of)[patch]
            return scimba.lax.switch(group, [on_group(i) for i in range(len(groups))])

        def plan(stacked, where):
            size = container.block_mesh.locator().chunk_size(
                None, extra_bytes=max(_slot_bytes(s) for s in stacked)
            )
            fn = functools.partial(one, stacked)
            if int(where[0].shape[0]) <= size:
                return scimba.vmap(fn)(where)
            return scimba.lax.map(fn, where, batch_size=int(size))

        index, weights = scimba.jit(plan)(stacked, located)
        return index, weights, located

    def evaluate_plan(self, plan: tuple) -> Any:
        """The field at the points of a :meth:`readout_plan`.

        Args:
            plan: ``(index, weights, located)``.

        Returns:
            ``(n, nb_variables)``.
        """
        index, weights, located = plan
        if index is None:
            return self.evaluate_located(located)
        blocks = self._patch_blocks()
        flat = scimba.xp.concatenate(
            [scimba.xp.reshape(b, (-1, b.shape[-1])) for b in blocks]
        )
        return scimba.xp.sum(weights * flat[index], axis=1)

    def _chunk(self, chunk: int | None) -> int:
        """Points per chunk of a path that does not locate: given, or 4096."""
        return 4096 if chunk is None else max(int(chunk), 1)

    def cell_sample_points(self, per_cell: int = 3) -> list:
        """Logical points of every patch: ``per_cell`` midpoints per cell and axis.

        The points ``(i + (j + 1/2) / per_cell) / n`` of each cell ``i`` (of
        ``n`` along an axis) and sub-interval ``j``, so a plot sees every cell.
        The patches may have different cell counts: a list, one array per patch.

        Args:
            per_cell: Points per cell and axis.

        Returns:
            One ``(n_p, dim)`` array of logical points per patch.
        """
        gauss = (np.arange(per_cell) + 0.5) / per_cell
        out = []
        for mesh in self.container.block_mesh.meshes:
            axes = [
                ((np.arange(n)[:, None] + gauss) / n).reshape(-1)
                for n in np.atleast_1d(np.asarray(mesh.n_cells_static)).tolist()
            ]
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
            out.append(scimba.xp.asarray(grid.reshape(-1, grid.shape[-1])))
        return out

    def evaluate_on_pieces(
        self,
        logical_points: Any,
        piece_chunk: int | None = None,
        return_points: bool = True,
    ) -> Any:
        """The field at given logical (reference) points of every patch.

        No point location: a logical point of patch ``p`` is a cell and a
        cell point by index arithmetic, and the physical point is the patch's
        map there. The patches of a group go together (``vmap`` over their
        stacked data, as the assembly does), ``piece_chunk`` of them at a time,
        so the memory is that of a chunk of a group. Traceable and
        differentiable in the DOFs.

        Args:
            logical_points: ``(n, dim)`` in ``[0, 1]^dim`` for every patch;
                ``(n_patches, n, dim)`` for one set per patch; or a list of
                ``n_patches`` arrays of any lengths (see
                :meth:`cell_sample_points`).
            piece_chunk: Patches per ``vmap``; ``None`` fits a memory budget of
                256 MB.
            return_points: Also return the physical points.

        Returns:
            ``(x, u)`` with ``x`` the physical points ``F_p(xi)`` and ``u`` the
            field values there, ``(n_patches, n, dim)`` and
            ``(n_patches, n, nb_variables)``; lists of ``(n_p, ...)`` arrays
            when ``logical_points`` is a list. Only ``u`` if ``return_points``
            is false.

        Raises:
            ValueError: If the number of point sets does not match the number of
                patches.
        """
        container = self.container
        n_patches = len(container.schemes)
        as_list = isinstance(logical_points, (list, tuple))
        if as_list:
            per_patch = [scimba.xp.asarray(p) for p in logical_points]
            if len(per_patch) != n_patches:
                raise ValueError(f"{len(per_patch)} point sets for {n_patches} patches")
        else:
            points = scimba.xp.asarray(logical_points)
            if points.ndim == 2:
                per_patch = [points] * n_patches
            elif points.ndim == 3 and points.shape[0] == n_patches:
                per_patch = [points[p] for p in range(n_patches)]
            else:
                raise ValueError(
                    "logical points must be (n, dim) or (n_patches, n, dim), "
                    f"got {tuple(points.shape)}"
                )
        blocks = self._patch_blocks()
        by_logical = (
            getattr(self._first.trial_basis, "local_basis_by_logical", None) is not None
        )
        buckets: dict = {}
        for group, members in enumerate(container.group_members):
            for patch in members:
                key = (group, tuple(per_patch[patch].shape))
                buckets.setdefault(key, []).append(patch)
        xs: list = [None] * n_patches
        us: list = [None] * n_patches
        for (group, shape), members in buckets.items():
            reference = container.schemes[members[0]].variables
            size = piece_chunk
            if size is None:
                basis_size = int(reference.trial_basis.nb_basis)
                nb_vars = int(reference.nb_variables)
                per_piece = 8 * 4 * shape[0] * (basis_size * (nb_vars + 4) + 8)
                size = max(1, MEMORY_BUDGET // max(per_piece, 1))
            size = max(int(size), 1)
            for start in range(0, len(members), size):
                part = members[start : start + size]
                x, u = scimba.vmap(
                    lambda variables, dofs, xi: _on_piece(
                        variables, dofs, xi, by_logical
                    )
                )(
                    _stack([container.schemes[p].variables for p in part]),
                    scimba.xp.stack([blocks[p] for p in part]),
                    scimba.xp.stack([per_patch[p] for p in part]),
                )
                for slot, patch in enumerate(part):
                    xs[patch], us[patch] = x[slot], u[slot]
        if not as_list:
            xs, us = scimba.xp.stack(xs), scimba.xp.stack(us)
        return (xs, us) if return_points else us

    def critical_points(
        self,
        box: Any = None,
        spacing: Any = None,
        inside: Any = None,
        seeds: Any = None,
        *,
        n_newton: int = 8,
        component: int = 0,
    ) -> CriticalPoints:
        """Every patch's cell-wise critical points, together.

        The signature every field shares; the cells are the search, so
        ``box``, ``spacing`` and ``seeds`` are unused. A point on an interface
        may be found by both patches, as one on a face by both cells.

        Args:
            box: Unused.
            spacing: Unused.
            inside: ``(n, dim) -> (n,)`` booleans: only points inside count.
            seeds: Unused.
            n_newton: Newton iterations per cell.
            component: Which component of a vector field.

        Returns:
            The candidates; ``cell`` numbers the cells patch after patch.
        """
        del box, spacing, seeds
        container = self.container
        blocks = self._patch_blocks()
        offsets = np.cumsum(
            [0] + [int(s.variables.mesh.n_cells_total) for s in container.schemes]
        )
        found = []
        # One search per group of patches of one structure, vmapped over them:
        # a Python loop over the patches traced 112 copies of it on JET.
        for members in container.group_members:
            variables = _stack([container.schemes[p].variables for p in members])
            dofs = scimba.xp.stack([blocks[p] for p in members])
            crit = scimba.vmap(
                lambda v, d: with_dofs(v, d).critical_points(
                    inside=inside, n_newton=n_newton, component=component
                )
            )(variables, dofs)
            shift = scimba.xp.asarray(offsets[list(members)])[:, None]
            crit = crit._replace(cell=crit.cell + shift)
            found.append(
                scimba.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), crit)
            )
        return CriticalPoints(
            *(
                scimba.xp.concatenate([getattr(f, name) for f in found])
                for name in CriticalPoints._fields
            )
        )
