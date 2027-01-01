"""Toroidal modes as Schwarz patches: the mode-block preconditioner.

A section x Fourier space (``TensorBasis(section, fourier_basis(...))``,
``TensorDofMap``) numbers its DOFs ``k * nb_b + j``, ``k`` a section node and
``j`` a Fourier function (``1``, then ``cos n phi``, ``sin n phi``). An
operator with phi-independent coefficients is block-diagonal in ``n`` (2 x 2
blocks of section operators: the helix couples cos and sin). The
preconditioner is the additive Schwarz without overlap whose patches are the
mode groups (``ModePatches``), notes/schwarz_dd_plan.md. Exact when the
operator is block-diagonal; a preconditioner otherwise (or with a model
operator: the phi-averaged coefficients, JOREK's choice).

``ModeBlocks`` is that Schwarz specialised for speed: the blocks are probed
for every mode at once (a distance-2 colouring of the section nodes times the
cos and sin classes: ``2 x colours`` products, whatever the number of modes),
and the local solver is a dense LU per mode, a block-tridiagonal LU per mode
(large sections) or a section multigrid. ``ModeBlocks.freeze`` sets it up once
(a time loop's stages).
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.solvers.schwarz import block_tridiagonal
from scimba_jax.linear_approximation.solvers.schwarz.block_tridiagonal import (
    level_sets,
)
from scimba_jax.linear_approximation.solvers.schwarz.local import in_precision
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import SchwarzOperator
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
    _scale_apply,
)
from scimba_jax.utils.host_graph import clique_pairs, pattern_colours
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree


def fourier_functions(basis: Any) -> list:
    """``(mode, kind)`` of each function of a Fourier factor, in its order.

    Args:
        basis: The factor (``fourier_basis``).

    Returns:
        One ``(n, "const" | "cos" | "sin")`` per function.

    Raises:
        ValueError: If the basis carries no ``modes``.
    """
    params = getattr(getattr(basis, "local_basis", None), "params", {}) or {}
    modes = params.get("modes")
    if modes is None:
        raise ValueError("not a Fourier factor: its local basis has no `modes`")
    out = []
    for n in modes:
        if int(n) == 0:
            out.append((0, "const"))
        else:
            out.extend([(int(n), "cos"), (int(n), "sin")])
    return out


def _tensor_basis(scheme: Any) -> TensorBasis:
    basis = scheme.variables.trial_basis
    if not isinstance(basis, TensorBasis):
        raise ValueError("mode patches need a section x Fourier TensorBasis space")
    return basis


def mode_dofs(scheme: Any, groups: Any = None) -> list:
    """The DOFs of each mode group, ``k * nb_b + j``.

    Args:
        scheme: A one-space scheme on a section x Fourier space.
        groups: Tuples of mode numbers, or None (one group per mode).

    Returns:
        One sorted DOF array per group.
    """
    basis = _tensor_basis(scheme)
    functions = fourier_functions(basis.basis_b)
    nb_b = len(functions)
    n_nodes = int(scimba.xp.size(scheme._initial_dofs())) // nb_b
    modes = sorted({n for n, _ in functions})
    groups = [(n,) for n in modes] if groups is None else [tuple(g) for g in groups]
    out = []
    for group in groups:
        js = np.array([j for j, (n, _) in enumerate(functions) if n in group])
        out.append(np.sort((np.arange(n_nodes)[:, None] * nb_b + js).reshape(-1)))
    return out


class ModePatches(KeyEquality):
    """One patch per toroidal mode group: a rule for ``Schwarz``.

    Args:
        groups: Tuples of mode numbers, or None (one patch per mode).
    """

    def __init__(self, groups: Any = None):
        self.groups = None if groups is None else tuple(tuple(g) for g in groups)

    def _eq_key(self) -> Any:
        """What equality compares."""
        return self.groups

    def __call__(self, scheme: Any) -> tuple:
        """The groups' DOFs.

        Args:
            scheme: A one-space scheme on a section x Fourier space.

        Returns:
            One sorted DOF array per group.
        """
        return tuple(mode_dofs(scheme, self.groups))


def section_connectivity(scheme: Any) -> np.ndarray:
    """The section nodes of each product cell, ``(n_cells, nb_a)``.

    Args:
        scheme: A one-space scheme on a section x Fourier space.

    Returns:
        Section node indices.
    """
    basis = _tensor_basis(scheme)
    nb_b = int(basis.basis_b.nb_basis)
    connectivity = np.asarray(scheme.variables.connectivity)
    # DOF (k * n_cells_b + c_b) * nb_b + j, one angle cell: k = dof // nb_b
    return connectivity.reshape(connectivity.shape[0], -1, nb_b)[:, :, 0] // nb_b


class ModeBlocks(KeyEquality):
    """The mode-block preconditioner: ``sum_n R_n^T A_n^-1 R_n``.

    ``Schwarz(patches=ModePatches())`` with the fast extraction (all modes
    probed at once) and a local solver per mode.

    Args:
        local_solver: ``"lu"`` (dense LU per mode, up to a few thousand DOFs
            per mode), ``"block_tridiagonal"`` (the LU of each mode's block on
            a level-set ordering of the section, ``block_tridiagonal.py``: the
            sum of the levels' squares in memory, for large sections) or
            ``"mg"`` (see ``mg``).
        model: A scheme whose operator is probed instead of the solved one
            (the phi-averaged coefficients), or None.
        mg: For ``"mg"``: an ``MG`` on the (model) operator, built beforehand
            (outside the solve's trace) on a hierarchy of sections x the same
            modes (``FactorTransfer``); its cycles act on every mode at once
            (on a block-diagonal operator, one cycle is a cycle per mode).
        mg_cycles: Cycles per application.
        precision: ``"float32"`` stores the factors and runs the local solves
            in single precision; None: the solver's.
        probe_batch: Probes per operator application in the extraction (the
            memory of a batched product grows with it).

    Raises:
        ValueError: On an unknown local solver, or ``"mg"`` without ``mg``.
    """

    wants_operator = True
    LOCAL_SOLVERS = ("lu", "block_tridiagonal", "mg")

    def __init__(
        self,
        local_solver: str = "lu",
        model: Any = None,
        mg: Callable | None = None,
        mg_cycles: int = 1,
        precision: str | None = None,
        probe_batch: int = 16,
    ):
        if local_solver not in self.LOCAL_SOLVERS:
            raise ValueError(
                f"local_solver={local_solver!r}: expected one of {self.LOCAL_SOLVERS}"
            )
        if local_solver == "mg" and mg is None:
            raise ValueError("local_solver='mg' needs mg, an MG built beforehand")
        self.local_solver = local_solver
        self.model = model
        self.mg = mg
        self.mg_cycles = int(mg_cycles)
        self.precision = (
            None
            if precision is None
            else str(scimba.xp.dtype(precision)).removeprefix("torch.")
        )
        self.probe_batch = int(probe_batch)
        self._key = None

    def _eq_key(self) -> tuple:
        if self._key is None:
            from scimba_jax.linear_approximation.solvers.schwarz.patches import (
                value_key,
            )

            self._key = (
                type(self),
                self.local_solver,
                self.mg_cycles,
                self.precision,
                self.probe_batch,
                value_key(self.model),
                None if self.mg is None else value_key(self.mg),
            )
        return self._key

    # -- extraction -----------------------------------------------------------

    def _probe(self, scheme: Any, matvec: Callable) -> dict:
        """The operator applied to the ``2 x colours`` probes of every mode."""
        basis = _tensor_basis(scheme)
        functions = fourier_functions(basis.basis_b)
        nb_b = len(functions)
        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        n_nodes = n_dofs // nb_b
        cells = section_connectivity(scheme)
        rows, cols = clique_pairs(cells)
        graph = scipy.sparse.coo_matrix(
            (np.ones(rows.size), (rows, cols)), shape=(n_nodes, n_nodes)
        ).tocsr()
        # distance 2: two probed columns never share a row
        colours = pattern_colours(graph)
        n_probes = 2 * (int(colours.max()) + 1)
        is_sin = np.array([k == "sin" for _, k in functions])
        kinds = np.stack([~is_sin, is_sin]).astype(float)  # const / cos, sin

        # In batches of `probe_batch` (the last padded: one compilation),
        # each probe built from the colours rather than stored.
        batch = max(1, min(self.probe_batch, n_probes))
        mapped = scimba.jit(scimba.vmap(matvec))
        responses = []
        for start in range(0, n_probes, batch):
            p = np.arange(start, start + batch) % n_probes
            probes = (colours[None, :] == (p // 2)[:, None])[:, :, None] * kinds[p % 2][
                :, None, :
            ]
            out = mapped(scimba.xp.asarray(probes.reshape(batch, -1)))
            responses.append(out[: min(batch, n_probes - start)])
        responses = scimba.xp.concatenate(responses).reshape(n_probes, n_nodes, nb_b)
        if not scimba.is_tracing(responses):
            responses = np.asarray(responses)
        # each mode's functions, (n_modes, 2), -1 where a mode has one
        modes = sorted({n for n, _ in functions})
        js = np.full((len(modes), 2), -1, dtype=np.int64)
        for m, n in enumerate(modes):
            own = [j for j, (mode, _) in enumerate(functions) if mode == n]
            js[m, : len(own)] = own
        return dict(
            functions=functions,
            nb_b=nb_b,
            n_dofs=n_dofs,
            n_nodes=n_nodes,
            graph=graph.tocoo(),
            colours=colours,
            responses=responses,
            js=js,
            is_sin=is_sin,
        )

    @staticmethod
    def _entries(probed: dict, k_row: np.ndarray, k_col: np.ndarray) -> tuple:
        """Values of the ``(mode, edge, a, b)`` entries, ``a``/``b`` the functions."""
        js, colours = probed["js"], probed["colours"]
        valid = js >= 0
        j = np.maximum(js, 0)
        kind = probed["is_sin"][j].astype(np.int64)  # (n_modes, 2)
        probe = 2 * colours[k_col][None, :, None, None] + kind[:, None, None, :]
        values = probed["responses"][
            probe, k_row[None, :, None, None], j[:, None, :, None]
        ]
        keep = (valid[:, None, :, None] & valid[:, None, None, :]).astype(float)
        return values * keep

    def blocks(self, scheme: Any, matvec: Callable) -> tuple:
        """Every mode's dense block, probed for all modes at once.

        Args:
            scheme: The (model) scheme on a section x Fourier space.
            matvec: ``v -> A v``, flat.

        Returns:
            ``(dofs, blocks)``: ``(n_modes, width)`` DOF table (padded with
            ``n_dofs``) and ``(n_modes, width, width)`` dense blocks (the
            padding set to the identity).
        """
        probed = self._probe(scheme, matvec)
        n_nodes, nb_b, n_dofs, js = (
            probed["n_nodes"],
            probed["nb_b"],
            probed["n_dofs"],
            probed["js"],
        )
        n_modes = js.shape[0]
        # node-major slots, two per node (the second one padding for mode 0)
        width = 2 * n_nodes
        nodes = np.arange(n_nodes)
        dofs = np.where(
            js[:, None, :] >= 0, nodes[None, :, None] * nb_b + js[:, None, :], n_dofs
        ).reshape(n_modes, width)
        k_row, k_col = probed["graph"].row, probed["graph"].col
        values = self._entries(probed, k_row, k_col)  # (m, e, a, b)
        a = np.arange(2)
        shape = values.shape[1:]
        rows = np.broadcast_to(2 * k_row[:, None, None] + a[None, :, None], shape)
        cols = np.broadcast_to(2 * k_col[:, None, None] + a[None, None, :], shape)
        blocks = _scatter(n_modes, width, width, rows, cols, values)
        # Single-function modes compact to the front (the slots `ModePatches`
        # numbers), padding at the back.
        order = np.argsort(dofs == n_dofs, axis=1, kind="stable")
        dofs = np.take_along_axis(dofs, order, axis=1)
        m = np.arange(n_modes)[:, None, None]
        blocks = blocks[m, order[:, :, None], order[:, None, :]]
        pad = dofs == n_dofs
        blocks = scimba.xp.where(
            scimba.xp.asarray(pad)[:, :, None], scimba.xp.eye(width)[None], blocks
        )
        return dofs, blocks

    def diagonal(self, scheme: Any, matvec: Callable) -> tuple:
        """The operator's diagonal, from the same probes (no block formed).

        Args:
            scheme: The (model) scheme on a section x Fourier space.
            matvec: ``v -> A v``, flat.

        Returns:
            ``(dofs, values)``: ``(n_modes, 2 n_nodes)`` DOFs (padded with
            ``n_dofs``) and the diagonal entries (one on the padding).
        """
        probed = self._probe(scheme, matvec)
        nodes = np.arange(probed["n_nodes"])
        js, nb_b, n_dofs = probed["js"], probed["nb_b"], probed["n_dofs"]
        values = self._entries(probed, nodes, nodes)  # (m, k, a, b)
        values = values[:, :, np.arange(2), np.arange(2)]  # a == b
        dofs = np.where(
            js[:, None, :] >= 0, nodes[None, :, None] * nb_b + js[:, None, :], n_dofs
        )
        values = values + (dofs == n_dofs)
        return dofs.reshape(js.shape[0], -1), values.reshape(js.shape[0], -1)

    def tridiagonal_blocks(
        self, scheme: Any, matvec: Callable, dtype: str | None = None
    ) -> tuple:
        """Every mode's block on the level sets of the section graph.

        Args:
            scheme: The (model) scheme on a section x Fourier space.
            matvec: ``v -> A v``, flat.
            dtype: The blocks' dtype (None: the probes'); each block is cast
                as it is built, so the double-precision set never exists.

        Returns:
            ``(dofs, diag, lower, upper)``: per level, ``(n_modes, 2 s_i)``
            DOF tables (padded with ``n_dofs``) and the blocks ``D_i``,
            ``A_{i, i-1}``, ``A_{i, i+1}`` (the padding an identity row).
        """
        probed = self._probe(scheme, matvec)
        n_nodes, nb_b, n_dofs, js = (
            probed["n_nodes"],
            probed["nb_b"],
            probed["n_dofs"],
            probed["js"],
        )
        graph = probed["graph"]
        level = level_sets(graph)
        n_levels = int(level.max()) + 1
        members = [np.flatnonzero(level == i) for i in range(n_levels)]
        position = np.empty(n_nodes, dtype=np.int64)
        for nodes in members:
            position[nodes] = np.arange(len(nodes))
        dofs = [
            np.where(
                js[:, None, :] >= 0,
                nodes[None, :, None] * nb_b + js[:, None, :],
                n_dofs,
            ).reshape(js.shape[0], -1)
            for nodes in members
        ]
        a = np.arange(2)

        def block(i, j):
            pick = (level[graph.row] == i) & (level[graph.col] == j)
            k_row, k_col = graph.row[pick], graph.col[pick]
            values = self._entries(probed, k_row, k_col)
            rows = 2 * position[k_row][:, None, None] + a[None, :, None]
            cols = 2 * position[k_col][:, None, None] + a[None, None, :]
            shape = values.shape[1:]
            out = _scatter(
                js.shape[0],
                2 * len(members[i]),
                2 * len(members[j]),
                np.broadcast_to(rows, shape),
                np.broadcast_to(cols, shape),
                values,
            )
            if i == j:  # identity rows on the padding
                pad = (dofs[i] == n_dofs).astype(float)[:, :, None]
                if scimba.is_tracing(out):
                    out = out + scimba.xp.eye(out.shape[1])[None] * scimba.xp.asarray(
                        pad
                    ).transpose(0, 2, 1)
                else:
                    out = out + np.eye(out.shape[1])[None] * pad.transpose(0, 2, 1)
            if dtype is not None:
                out = out.astype(
                    scimba.xp.dtype(dtype) if scimba.is_tracing(out) else dtype
                )
            return out

        diag = [block(i, i) for i in range(n_levels)]
        lower = [block(i, i - 1) for i in range(1, n_levels)]
        upper = [block(i, i + 1) for i in range(n_levels - 1)]
        return dofs, diag, lower, upper

    # -- set-up and application -----------------------------------------------

    def _matvec(self, dofsl: Any, jvp_fn: Any = None, operator: Any = None) -> Callable:
        """``v -> A v`` of the model, else of the solved operator."""
        if self.model is not None:
            from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
                EllipticFEscheme,
            )

            zero = self.model._initial_dofs().reshape(-1)
            model = self.model

            def matvec(v):
                return scimba.jvp(
                    lambda d: EllipticFEscheme._assembly_scheme_pure(model, d),
                    (zero,),
                    (v,),
                )[1]

            return matvec
        if operator is not None:
            return operator
        return lambda v: jvp_fn(dofsl, v)

    def state(self, scheme: Any, matvec: Callable) -> tuple:
        """The factored blocks and their DOF tables (the two LU local solvers).

        Args:
            scheme: The (model) scheme.
            matvec: ``v -> A v``, flat.

        Returns:
            ``(dofs, masks, factor)``: per level (one level for ``"lu"``) the
            ``(n_modes, w)`` DOF tables and masks, and the factor data.
        """
        if self.local_solver == "lu":
            dofs, blocks = self.blocks(scheme, matvec)
            n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
            factor = scimba.vmap(scimba.scipy.linalg.lu_factor)(
                scimba.xp.asarray(blocks)
            )
            tables = [dofs]
        else:
            tables, diag, lower, upper = self.tridiagonal_blocks(
                scheme, matvec, dtype=self.precision
            )
            n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
            # in the factors' precision from the start (JET x 201 modes: 20 GB
            # in double before the cast, 3.3 GB of factors after it)
            factor = block_tridiagonal.factor(diag, lower, upper)
            del diag, lower, upper
        factor = in_precision(factor, self.precision)
        masks = [(t < n_dofs).astype(float) for t in tables]
        to_device = scimba.tree_util.tree_map(
            lambda a: scimba.xp.asarray(a) if isinstance(a, np.ndarray) else a,
            (tables, masks, factor),
        )
        return to_device

    def apply(self, state: tuple, r: Any, transpose: bool = False) -> Any:
        """``M^-1 r`` (or ``M^-T r``) from :meth:`state`.

        Args:
            state: What :meth:`state` returned.
            r: The residual, flat.
            transpose: Apply the transposes of the mode blocks.

        Returns:
            The correction, flat.
        """
        tables, masks, factor = state
        n_dofs = r.shape[0]
        sizes = [int(t.shape[1]) for t in tables]
        idx = scimba.xp.concatenate(list(tables), axis=1)
        mask = scimba.xp.concatenate(list(masks), axis=1)
        padded = scimba.xp.concatenate([r, scimba.xp.zeros(1, dtype=r.dtype)])
        local = padded[idx] * mask
        low = (factor[0] if self.local_solver == "lu" else factor[0][0]).dtype
        local = local.astype(low)
        if self.local_solver == "lu":
            trans = 1 if transpose else 0
            z = scimba.vmap(
                lambda lu, piv, b: scimba.scipy.linalg.lu_solve(
                    (lu, piv), b, trans=trans
                )
            )(factor[0], factor[1], local)
        else:
            bounds = np.cumsum([0] + sizes)
            parts = [local[:, bounds[i] : bounds[i + 1]] for i in range(len(sizes))]
            z = scimba.xp.concatenate(
                block_tridiagonal.solve(factor, parts, transpose=transpose), axis=1
            )
        z = z.astype(r.dtype) * mask
        out = scimba.xp.zeros(n_dofs + 1, dtype=r.dtype)
        return scimba.at(out)[idx].add(z)[:n_dofs]

    # -- the preconditioner contract ------------------------------------------

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any = None,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> SchwarzOperator:
        """``M^-1`` and ``M^-T``, set up inside the solve.

        Args:
            scheme_pytree: The scheme (section x Fourier space).
            dofsl: The linearisation point.
            residual_fn: Unused.
            jvp_fn: ``(dofsl, v) -> J v``.
            operator: The linearised operator, if the solver hands one.

        Returns:
            The operator.
        """
        if self.local_solver == "mg":
            return _mg_operator(self.mg, self.mg_cycles)
        target = scheme_pytree if self.model is None else self.model
        state = self.state(target, self._matvec(dofsl, jvp_fn, operator))
        return SchwarzOperator(
            lambda r: self.apply(state, r),
            lambda r: self.apply(state, r, transpose=True),
        )

    def freeze(self, scheme: Any) -> "FrozenModeBlocks":
        """Set up once, outside any solve (a time loop's stages share it).

        Args:
            scheme: The scheme whose operator (at zero) is factored, unless a
                ``model`` is given.

        Returns:
            A ``FrozenModeBlocks``: the factors are children (arguments of
            the compiled solve), the configuration static.
        """
        # the configuration alone (static): no model, no MG arrays in it
        config = copy.copy(self)
        config.model, config.mg, config._key = None, None, None
        if self.local_solver == "mg":
            return FrozenModeBlocks(config, None, self.mg)
        target = scheme if self.model is None else self.model
        if self.model is None:
            from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
                EllipticFEscheme,
            )

            zero = target._initial_dofs().reshape(-1)

            def matvec(v):
                return scimba.jvp(
                    lambda d: EllipticFEscheme._assembly_scheme_pure(target, d),
                    (zero,),
                    (v,),
                )[1]

        else:
            matvec = self._matvec(None)
        return FrozenModeBlocks(config, self.state(target, matvec), None)


def mode_jacobi(scheme: Any, probe_batch: int = 16) -> Any:
    """The Jacobi preconditioner of a section x Fourier scheme, probed cheaply.

    The diagonal of the operator at zero (a linear scheme) from the
    ``2 x colours`` products of :meth:`ModeBlocks.diagonal`, in batches of
    ``probe_batch``, where the generic colouring of a tensor space needs one
    product per local function and colour (``coloured_jacobi``): what a
    matrix-free (``linearization="jvp"``) scheme with many modes can afford.
    The preconditioner of :class:`ModeJacobi`, as a Krylov preconditioner.

    Args:
        scheme: A scheme on a section x Fourier space.
        probe_batch: Probes per batched operator application.

    Returns:
        A ``ColouredJacobi`` holding ``1 / diag(A)``.
    """
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        ColouredJacobi,
    )

    zero = scheme._initial_dofs().reshape(-1)

    def matvec(v):
        return scimba.jvp(
            lambda d: EllipticFEscheme._assembly_scheme_pure(scheme, d), (zero,), (v,)
        )[1]

    return ColouredJacobi(_inverse_diagonal(scheme, matvec, probe_batch))


def _inverse_diagonal(scheme: Any, matvec: Callable, probe_batch: int = 16) -> Any:
    """``1 / diag(A)`` probed by :class:`ModeBlocks`, flat (scheme ordering)."""
    dofs, diagonal = ModeBlocks(probe_batch=probe_batch).diagonal(scheme, matvec)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    return scimba.at(scimba.xp.ones(n_dofs + 1))[scimba.xp.asarray(dofs)].set(
        1.0 / diagonal
    )[:n_dofs]


def _scatter(n_modes, n_rows, n_cols, rows, cols, values):
    """``(n_modes, n_rows, n_cols)`` with ``values[m, ...]`` at ``(rows, cols)``."""
    m = np.broadcast_to(
        np.arange(n_modes).reshape((-1,) + (1,) * rows.ndim), values.shape
    )
    r = np.broadcast_to(rows[None], values.shape)
    c = np.broadcast_to(cols[None], values.shape)
    if scimba.is_tracing(values):
        return scimba.at(scimba.xp.zeros((n_modes, n_rows, n_cols)))[m, r, c].add(
            values
        )
    out = np.zeros((n_modes, n_rows, n_cols))
    np.add.at(out, (m, r, c), np.asarray(values))
    return out


def _mg_operator(mg: Any, cycles: int) -> SchwarzOperator:
    """``cycles`` cycles of the section multigrid, all modes at once."""

    def apply(r):
        u = scimba.xp.zeros_like(r)
        for _ in range(cycles):
            u = mg.cycle(u, r)
        return u

    # a V-cycle with a symmetric smoother is symmetric
    return SchwarzOperator(apply, apply)


class FrozenModeBlocks(ScimbaPytree):
    """A mode-block preconditioner set up once (:meth:`ModeBlocks.freeze`).

    Args:
        config: The configuration (static, equal by value).
        state: :meth:`ModeBlocks.state`, or None for ``"mg"``.
        mg: The section multigrid for ``"mg"``, or None.
    """

    wants_operator = False

    def __init__(self, config: ModeBlocks, state: Any, mg: Any):
        self.config = config
        self.state = state
        self.mg = mg

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any = None,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> SchwarzOperator:
        """``M^-1`` and ``M^-T`` from the stored factors, nothing set up.

        Args:
            scheme_pytree: Unused.
            dofsl: Unused.
            residual_fn: Unused.
            jvp_fn: Unused.
            operator: Unused.

        Returns:
            The operator.
        """
        if self.mg is not None:
            return _mg_operator(self.mg, self.config.mg_cycles)
        state, config = self.state, self.config
        return SchwarzOperator(
            lambda r: config.apply(state, r),
            lambda r: config.apply(state, r, transpose=True),
        )


class ModeJacobi(DampedJacobiSmoother):
    """Damped Jacobi on a section x Fourier space, the diagonal probed cheaply.

    For every mode at once (``ModeBlocks.blocks``: ``2 x colours`` products,
    where the generic colouring of a tensor space needs one per local
    function).

    Args:
        omega: Damping.
    """

    def __init__(self, omega: float = 0.6):
        super().__init__(omega)

    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ) -> Callable:
        """``r -> r / diag(A)``.

        Args:
            scheme_pytree: The level's scheme.
            dofsl: Unused (the operator is linear).
            residual_fn: Unused.
            matvec: ``v -> A v``, flat.

        Returns:
            ``(factory, inverse diagonal)``.
        """
        # as data (one state layout, set up or refreshed)
        return _scale_apply, _inverse_diagonal(scheme_pytree, matvec)
