"""Smoothers: a few sweeps that damp the high-frequency part of the error.

``smooth`` runs ``u <- u + omega * M^-1 (b - R(u))``, ``R`` being ``v -> J v``
(linear cycle) or ``u -> F(u)`` (FAS). ``matvec`` and ``residual_fn`` arrive
flat and bound to their linearisation point.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import Any, Callable

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.derham import (
    GluedSpace,
    block_discrete_derivative,
    local_discrete_gradient,
)
from scimba_jax.linear_approximation.basis.dof_map import concatenated_dof_table
from scimba_jax.linear_approximation.solvers.preconditioners import (
    AbstractPreconditioner,
    BlockGaussSeidelPreconditioner,
    BlockJacobiPreconditioner,
    _cell_colour_masks,  # noqa: F401 (imported from here by tests)
    _cell_dofs,
    _face_neighbours,
    _patch_cell_dofs,
    _space_cell_dofs,
    coloured_jacobi,
    coupling_edges,
)
from scimba_jax.utils.host_graph import (
    clique_pairs,
    greedy_colours,
    members_of,
    pattern_colours,
)
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree, static


def _scale_apply(diagonal: scimba.xp.ndarray):
    """``r -> diagonal * r``, the action of an inverted diagonal."""
    return lambda r: diagonal * r


class SmootherState(ScimbaPytree):
    """What :meth:`AbstractSmoother.setup` prepared, once, for a level.

    The data is a child; the action is rebuilt on demand by ``make_apply``.
    ``make_apply=None``: ``data`` is the callable itself (unconverted path).

    Args:
        data: The arrays the action reads, or the callable itself on the
            unconverted path.
        make_apply: ``data -> (r -> M^-1 r)``, a module-level function, or
            ``None`` on the unconverted path.
        extra: What the smoother measured about this level (spectral bounds).
        sizes: The level's integer sizes, kept static.

    Attributes:
        data: The arrays the action reads, or the callable itself.
        make_apply: ``data -> (r -> M^-1 r)``, a module-level function.
        extra: What the smoother measured about this level.
    """

    data: Any = None
    make_apply: Any = static(None)
    extra: Any = None
    #: The smoother's integer sizes, static (a traced size breaks `scatter`).
    sizes: Any = static(None)

    def __init__(
        self,
        data: Any,
        make_apply: Any = None,
        extra: Any = None,
        sizes: Any = None,
    ):
        self.data = data
        self.make_apply = make_apply
        self.extra = extra
        self.sizes = sizes

    def with_extra(self, extra: Any) -> "SmootherState":
        """The same state, with another ``extra``.

        Args:
            extra: The new level-dependent measurement.

        Returns:
            A new state.
        """
        return SmootherState(self.data, self.make_apply, extra, self.sizes)

    @property
    def apply(self) -> Callable:
        """``r -> M^-1 r``, rebuilt from :attr:`data` at every call.

        Returns:
            The action of the level's inverse.
        """
        if self.make_apply is None:
            return self.data
        if self.sizes is None:
            return self.make_apply(self.data)
        return self.make_apply(self.data, self.sizes)


class AbstractSmoother(KeyEquality, ScimbaPytree, abc.ABC):
    """``nu`` sweeps that damp the high-frequency part of the error.

    Subclasses implement :meth:`build_inverse`. Every field here is static; a
    learned subclass declares its own dynamic ``omega``.

    Attributes:
        omega: Damping factor of the sweep.
        nonlinear: Whether the sweep uses ``F(u)`` (FAS) rather than ``J v``.
        fuse_residual: Return the sweeps' final residual from the same traced
            operator (see :meth:`smooth_and_residual`).
        share_trace: Wrap the level's operator in ``scimba.checkpoint`` so that the
            two call sites of a cycle share one trace of it.
    """

    omega: float = 1.0
    nonlinear: bool = False
    fuse_residual: bool = True
    # `scimba.checkpoint` for its single trace per signature: the two call sites
    # of a cycle (pre- and post-smoothing) share one trace of the residual.
    share_trace: bool = True

    def _eq_key(self) -> tuple:
        """What distinguishes two smoothers, for equality and hashing."""
        return (
            type(self),
            self.omega,
            self.nonlinear,
            self.fuse_residual,
            self.share_trace,
        )

    @abc.abstractmethod
    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ) -> Callable:
        """Build ``M^-1`` for this level. Called once, at setup.

        Args:
            scheme_pytree: The scheme carrying the parameters.
            dofsl: Linearisation point.
            residual_fn: ``u -> F(u)``, flat, or None.
            matvec: ``v -> J v``, flat, or None.

        Returns:
            ``r -> M^-1 r``, flat.
        """

    def setup(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ) -> SmootherState:
        """Prepare the level: build ``M^-1`` and pick the residual.

        Args:
            scheme_pytree: The scheme carrying the parameters.
            dofsl: Linearisation point.
            residual_fn: ``u -> F(u)``, flat. Required if :attr:`nonlinear`.
            matvec: ``v -> J v``, flat. Required otherwise.

        Returns:
            The :class:`SmootherState` to hand to :meth:`smooth`.

        Raises:
            ValueError: If the operator the chosen regime needs is missing.
        """
        if self.nonlinear:
            if residual_fn is None:
                raise ValueError("A nonlinear smoother needs residual_fn.")
        elif matvec is None:
            raise ValueError("A linear smoother needs matvec.")
        built = self.build_inverse(scheme_pytree, dofsl, residual_fn, matvec)
        # The residual is supplied by the cycle, not stored in the state.
        if isinstance(built, tuple) and callable(built[0]):
            if len(built) == 2:
                make_apply, data = built
                return SmootherState(data, make_apply)
            make_apply, data, sizes = built
            return SmootherState(data, make_apply, sizes=sizes)
        return SmootherState(built)

    def refresh_plan(self, scheme_pytree: Any, matvec: Callable, state: Any) -> Any:
        """The structure :meth:`refresh` reuses for new values (host, once).

        Args:
            scheme_pytree: The level's scheme.
            matvec: The level's operator.
            state: What :meth:`setup` returned on it.

        Returns:
            ``None``: by default the state is set up again from the values.
        """
        return None

    def refresh(
        self,
        plan: Any,
        state: Any,
        scheme_pytree: Any,
        dofsl: Any,
        matvec: Callable,
    ) -> Any:
        """The state for new operator values on the same structure, traceable.

        By default :meth:`setup` on the new operator (a smoother whose
        set-up is array operations: Jacobi, Chebyshev, block Jacobi).

        Args:
            plan: What :meth:`refresh_plan` returned.
            state: The current state.
            scheme_pytree: The level's scheme, new values.
            dofsl: Its linearisation point.
            matvec: Its operator.

        Returns:
            The new state.
        """
        return self.setup(scheme_pytree, dofsl, matvec=matvec)

    def smooth(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """Run ``nu`` damped sweeps of ``u <- u + omega M^-1 (b - R(u))``.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate, flat.
        """

        def body(_, current):
            return current + self.omega * state.apply(b - residual(current))

        return scimba.lax.fori_loop(0, nu, body, u)

    def post_smooth(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """The sweeps after the coarse correction: the adjoint of :meth:`smooth`.

        With ``S = I - M^-1 A`` before the correction and ``S* = I - M^-T A``
        after it, a V-cycle on a symmetric ``A`` is symmetric. A smoother
        whose ``M`` is symmetric (Jacobi, polynomial, additive) is its own
        adjoint: this default runs :meth:`smooth`. A multiplicative one (by
        colours) overrides it with the colours in reverse.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate, flat.
        """
        return self.smooth(state, u, b, nu, residual)

    def smooth_from_zero(
        self,
        state: SmootherState,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """:meth:`smooth` from ``u = 0``: the first residual is ``b`` (linear sweeps).

        Args:
            state: What :meth:`setup` returned.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator, flat.

        Returns:
            The smoothed iterate, flat.
        """
        if nu == 0 or self.nonlinear or not self._fuses_residual():
            return self.smooth(state, scimba.xp.zeros_like(b), b, nu, residual)
        first = self.omega * state.apply(b)
        return self.smooth(state, first, b, nu - 1, residual)

    def smooth_from_zero_and_residual(
        self,
        state: SmootherState,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """:meth:`smooth_and_residual` from ``u = 0``, one operator product saved.

        Args:
            state: What :meth:`setup` returned.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator, flat.

        Returns:
            ``(u, b - A u)``, both flat.
        """
        if nu == 0 or self.nonlinear or not self._fuses_residual():
            zero = scimba.xp.zeros_like(b)
            return self.smooth_and_residual(state, zero, b, nu, residual)
        first = self.omega * state.apply(b)
        return self.smooth_and_residual(state, first, b, nu - 1, residual)

    def _fuses_residual(self) -> bool:
        """Whether :meth:`smooth` is the base sweep, which the fusion rewrites."""
        return type(self).smooth is AbstractSmoother.smooth

    def smooth_and_residual(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """``nu`` sweeps and the residual they end on, from one traced operator.

        Runs ``nu + 1`` passes, the last update zeroed. Subclasses that override
        :meth:`smooth` are not fused.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            ``(u, b - R(u))``, both flat.
        """
        if not self.fuse_residual or not self._fuses_residual():
            smoothed = self.smooth(state, u, b, nu, residual)
            return smoothed, b - residual(smoothed)

        def pass_(carry, last):
            current, _ = carry
            r = b - residual(current)
            step = scimba.xp.where(last, 0.0, self.omega) * state.apply(r)
            return (current + step, r), None

        (u, residual), _ = scimba.lax.scan(
            pass_, (u, scimba.xp.zeros_like(u)), scimba.xp.arange(nu + 1) == nu
        )
        return u, residual


class PreconditionerSmoother(AbstractSmoother):
    """Any preconditioner, used as a smoother.

    Rebuilds the scheme-shaped ``residual_fn`` and ``jvp_fn`` the preconditioner
    expects from the scheme.

    Args:
        preconditioner: Anything exposing ``build(scheme, dofsl, residual_fn,
            jvp_fn)``.
        omega: Damping factor.
        nonlinear: Whether to sweep on ``F(u)`` rather than ``J v``.
        fuse_residual: Return the sweeps' final residual from the same traced
            operator (see :meth:`AbstractSmoother.smooth_and_residual`).
    """

    def __init__(
        self,
        preconditioner: Any,
        omega: float = 1.0,
        nonlinear: bool = False,
        fuse_residual: bool = True,
    ):
        self.preconditioner = preconditioner
        self.omega = omega
        self.nonlinear = nonlinear
        self.fuse_residual = fuse_residual

    def _fuses_residual(self) -> bool:
        """Not for a sweeping preconditioner (block Gauss-Seidel): own sweep."""
        return (
            not getattr(self.preconditioner, "sweeps", False)
            and type(self).smooth is PreconditionerSmoother.smooth
        )

    def smooth(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """``nu`` sweeps: the preconditioner's own when its action has some.

        A preconditioner declaring ``sweeps`` (block Gauss-Seidel) builds an
        action with a ``sweep`` method, run here; any other is applied to the
        residual as in the base class.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate, flat.
        """
        sweep = getattr(state.apply, "sweep", None)
        if sweep is None:
            return super().smooth(state, u, b, nu, residual)
        return sweep(u, b, nu, residual, self.omega)

    def post_smooth(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """The adjoint sweeps: the colours in reverse for a sweeping action.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate, flat.
        """
        sweep = getattr(state.apply, "sweep", None)
        if sweep is None:
            return super().post_smooth(state, u, b, nu, residual)
        return sweep(u, b, nu, residual, self.omega, True)

    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ):
        """Delegate, after putting the operators in the preconditioner's shape.

        Args:
            scheme_pytree: The scheme carrying the parameters.
            dofsl: Linearisation point.
            residual_fn: ``u -> F(u)``, flat, or None.
            matvec: ``v -> J v``, flat, or None.

        Returns:
            The preconditioner's built operator, or a ``(factory, data)`` pair.
        """
        # Read before the shaped operators replace `matvec`: a `BlockMatvec`
        # carries the blocks a block preconditioner reads.
        extra = {}
        if getattr(self.preconditioner, "reads_blocks", False):
            extra["blocks"] = getattr(matvec, "blocks", None)
        if hasattr(type(scheme_pytree), "_make_assembly_fn"):
            cls = type(scheme_pytree)
            assembly = cls._make_assembly_fn()
            jvp = cls._make_jvp_base_fn()
            residual_fn = lambda d: assembly(scheme_pytree, d)  # noqa: E731
            matvec = lambda d, v: jvp(scheme_pytree, d, v)  # noqa: E731
        # `build_data` first (data as children); `getattr`, since any object
        # with a `build` is accepted.
        build_data = getattr(self.preconditioner, "build_data", None)
        built = (
            None
            if build_data is None
            else build_data(scheme_pytree, dofsl, residual_fn, matvec, **extra)
        )
        if built is not None:
            factory, data, sizes = built
            return (factory, data) if sizes is None else (factory, data, sizes)
        return self.preconditioner.build(
            scheme_pytree, dofsl, residual_fn, matvec, **extra
        )


class DampedJacobiSmoother(AbstractSmoother):
    """Damped point Jacobi, the exact diagonal obtained by colouring.

    One diagonal per level, built at that level's setup.

    Args:
        omega: Damping factor (``2/3``, the 1-D optimum, by default).
        nonlinear: Whether to sweep on ``F(u)`` rather than ``J v``.
        fuse_residual: Return the sweeps' final residual from the same traced
            operator (see :meth:`AbstractSmoother.smooth_and_residual`).
        l1: Divide by the l1 norms of the rows instead of the diagonal
            (``omega=1``): every row sets its own damping, never an
            over-relaxation, what a convection of unknown strength needs (the
            velocity block of a Navier-Stokes time step). Needs an operator
            with element matrices.
    """

    def __init__(
        self,
        omega: float = 2.0 / 3.0,
        nonlinear: bool = False,
        fuse_residual: bool = True,
        l1: bool = False,
    ):
        self.omega = omega
        self.nonlinear = nonlinear
        self.fuse_residual = fuse_residual
        self.l1 = bool(l1)

    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ):
        """Probe this level's diagonal by colouring, then invert it.

        Args:
            scheme_pytree: The scheme of this level (a scheme object, not a traced
                pytree: the colouring reads the mesh and connectivity).
            dofsl: The point at which the diagonal is probed.
            residual_fn: Unused.
            matvec: The operator the cycle sweeps, probed as is.

        Returns:
            ``r -> r / diag(A)``, or ``r -> r / sum_j |A_ij|`` (``l1``).

        Raises:
            ValueError: With ``l1``, if the operator has no triplets.
        """
        if self.l1:
            coo = getattr(matvec, "coo", lambda: None)()
            if coo is None:
                raise ValueError("l1=True reads the rows off the element matrices.")
            # Duplicates not summed: the norms of the element rows, an upper bound.
            values, rows, _ = coo
            n_dofs = int(np.prod(scimba.xp.shape(dofsl)))
            norms = scimba.at(scimba.xp.zeros(n_dofs, dtype=values.dtype))[
                np.asarray(rows)
            ].add(scimba.xp.abs(values))
            return _scale_apply, 1.0 / norms
        return _scale_apply, coloured_jacobi(scheme_pytree, dofsl, matvec).inverse


def _node_blocks_apply(
    inverse: scimba.xp.ndarray, r: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``r`` (flat, node-major) times one ``(n_fields, n_fields)`` block per node."""
    return scimba.xp.einsum(
        "nij,nj->ni", inverse, r.reshape(inverse.shape[:2])
    ).reshape(-1)


def _hiptmair_apply(data: tuple):
    """``r -> D_f^-1 r + omega_a G D_a^-1 G^T r``, a module-level factory."""
    fine_inverse, gradient, aux_inverse, omega_aux = data

    def apply(r):
        correction = _node_blocks_apply(aux_inverse, gradient.rmatvec(r))
        return _node_blocks_apply(fine_inverse, r) + omega_aux * (gradient @ correction)

    return apply


def node_colours(space: Any, colours: Any = None) -> "NodeColours":
    """The probing colours of a space's nodes (host, structure only).

    Args:
        space: The space whose connectivity gives the nodal graph.
        colours: ``(n_nodes,)`` colours for an operator that couples beyond
            the cells; ``None`` colours the cells.

    Returns:
        The :class:`NodeColours`.
    """
    n_nodes = int(space.dofsl.shape[0])
    if colours is None:
        colours = greedy_colours(n_nodes, *clique_pairs(np.asarray(space.connectivity)))
    distinct = np.unique(colours)
    return NodeColours(np.searchsorted(distinct, colours), distinct.size)


class NodeColours(ScimbaPytree):
    """Each node's colour rank (a child) and the number of colours (static).

    Args:
        rank: ``(n_nodes,)`` colour ranks.
        n_colours: Number of colours.
    """

    rank: Any = None
    n_colours: int = static(0)

    def __init__(self, rank: Any, n_colours: int):
        self.rank = scimba.xp.asarray(rank)
        self.n_colours = int(n_colours)


def node_block_inverse(
    space: Any, n_fields: int, operator: Callable, colours: Any = None
) -> scimba.xp.ndarray:
    """The inverses of the ``(n_fields, n_fields)`` blocks of each node, probed.

    Probes are coloured on the nodal graph (two nodes of one cell never share
    a colour; a conforming operator couples nothing else) and taken one field
    at a time, so probe
    ``(field f, colour of node n)`` holds column ``(n, f)`` and its rows
    ``(n, f')`` are the node's block. A node the operator does not see (an
    empty block) gets a zero inverse.

    Args:
        space: The space whose connectivity gives the nodal graph.
        n_fields: Fields per node.
        operator: ``v -> A v``, flat and node-major (``n_nodes * n_fields``).
        colours: ``(n_nodes,)`` colours to probe with, for an operator that
            couples beyond the cells; ``None`` colours the cells.

    Returns:
        ``(n_nodes, n_fields, n_fields)``.
    """
    return probed_node_blocks(node_colours(space, colours), n_fields, operator)


def probed_node_blocks(
    colours: NodeColours, n_fields: int, operator: Callable
) -> scimba.xp.ndarray:
    """:func:`node_block_inverse` on given colours: array operations only.

    Args:
        colours: The nodes' :class:`NodeColours`.
        n_fields: Fields per node.
        operator: ``v -> A v``, flat and node-major.

    Returns:
        ``(n_nodes, n_fields, n_fields)``.
    """
    xp = scimba.xp
    rank, n_colours = colours.rank, colours.n_colours
    # the probes' tables in numpy at a set-up (no eager op), traced in a refresh
    if not scimba.is_tracing(rank):
        rank, m = np.asarray(rank), np
    else:
        m = xp
    n_nodes = int(rank.shape[0])
    by_colour = (rank[None, :] == m.arange(n_colours)[:, None]).astype(float)
    eye = m.eye(n_fields)
    # probe (field f, colour c): the indicator of colour c on field f
    probes = (by_colour[None, :, :, None] * eye[:, None, None, :]).reshape(
        n_fields * n_colours, n_nodes * n_fields
    )
    probed = scimba.jit(scimba.vmap(operator))(xp.asarray(probes))
    probe_of = m.arange(n_fields)[None, :] * n_colours + rank[:, None]
    entry_of = m.arange(n_nodes)[:, None] * n_fields + m.arange(n_fields)[None, :]
    blocks = probed[
        xp.asarray(probe_of)[:, None, :], xp.asarray(entry_of)[:, :, None]
    ]  # (n_nodes, f', f)
    empty = xp.all(blocks == 0.0, axis=(1, 2))[:, None, None]
    identity = xp.eye(n_fields, dtype=blocks.dtype)
    inverse = xp.linalg.inv(xp.where(empty, identity, blocks))
    return scimba.block_until_ready(xp.where(empty, 0.0, inverse))


def _sandwich_colours(gradient: Any, edges: tuple) -> np.ndarray:
    """A colouring of the nodes of ``G^T J G``, from ``G`` and ``J``'s couplings."""
    n_rows, n_cols = gradient.shape
    rows, cols = edges
    pattern = scipy.sparse.coo_matrix(
        (np.ones(len(gradient.rows)), (gradient.rows, gradient.cols)),
        shape=(n_rows, n_cols),
    )
    coupled = scipy.sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), (n_rows,) * 2)
    return pattern_colours(pattern, coupled)


class HiptmairSmoother(AbstractSmoother):
    """The H(div) and H(curl) smoother: point relaxation plus a potential-space one.

    The potential space is given by a factory, called once per level.

    Args:
        potential_factory: ``mesh -> space``, called once per level: the
            potential of the element of order ``k`` on the level's mesh,
            ``Q_{k+1}`` (scalar ``VariablesFE``) for Nedelec and for 2-D RT,
            ``N_k`` (``VariablesVectorElement``) for 3-D RT, where the kernel
            of the divergence is the image of the curl. The fields of a vector
            space share its discrete derivative.
        omega: Damping of the point relaxation; must stay below
            ``2 / lambda_max(D^-1 A)``.
        omega_aux: Relative weight of the auxiliary relaxation (the auxiliary
            correction is ``omega * omega_aux``).
        nonlinear: Whether to sweep on ``F(u)`` rather than ``J v``.
        fuse_residual: See :meth:`AbstractSmoother.smooth_and_residual`.
    """

    def __init__(
        self,
        potential_factory: Any,
        omega: float = 0.25,
        omega_aux: float = 0.5,
        nonlinear: bool = False,
        fuse_residual: bool = True,
    ):
        self.potential_factory = potential_factory
        self.omega = omega
        self.omega_aux = omega_aux
        self.nonlinear = nonlinear
        self.fuse_residual = fuse_residual

    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ):
        """Build this level's two relaxations and the bridge between them.

        Args:
            scheme_pytree: The level's scheme.
            dofsl: The linearisation point.
            residual_fn: Unused.
            matvec: The level's ``v -> J v``; needed to probe the diagonal of the
                auxiliary operator ``G^T J G`` (``G`` the discrete gradient,
                rot or curl into the level's space).

        Returns:
            ``(factory, data)``.

        Raises:
            ValueError: If ``matvec`` is missing.
        """
        if matvec is None:
            raise ValueError(
                "HiptmairSmoother needs the level's matvec: the auxiliary "
                "operator is G^T J G and its diagonal cannot be probed without J."
            )
        gradient, colours = self._structure(scheme_pytree)
        return _hiptmair_apply, self._values(
            colours, gradient, scheme_pytree, dofsl, matvec
        )

    def _structure(self, scheme_pytree: Any) -> tuple:
        """``(gradient, (fine colours, auxiliary colours))``, on the host."""
        aux_colours = None
        extraction = getattr(scheme_pytree, "extraction", None)
        if extraction is not None and not extraction.is_permutation:
            raise NotImplementedError(
                "HiptmairSmoother on a weighted extraction: its auxiliary space "
                "is the discrete gradient (rot, curl) between the glued field "
                "and potential spaces, built from their block DOF tables "
                "(block_discrete_derivative). A weighted E glues scalar C^k "
                "spaces (C^1 gluing, vertex frames), whose smoothers are the "
                "scalar ones (Jacobi, Chebyshev, cell closures, the patchwise "
                "fast diagonalisation); H(div) and H(curl) elements are glued "
                "by signed permutations, and smooth H(div) / H(curl) multipatch "
                "spaces are out of the plan's scope (gk_multipatch_plan.md, "
                "section 7)."
            )
        if extraction is not None:
            # A C0 block container: one potential per patch, glued like the
            # field (the factory still takes a mesh, here each patch's).
            targets = [patch.variables for patch in scheme_pytree.schemes]
            gradient, _, potential = block_discrete_derivative(
                scheme_pytree.block_mesh,
                [self.potential_factory(space.mesh) for space in targets],
                targets,
                scheme_pytree.dof_table,
            )
            vector_space = GluedSpace(scheme_pytree.dof_table, targets)
            constrained = np.asarray(scheme_pytree._boundary_node_indices)
        elif hasattr(scheme_pytree, "block_mesh"):
            # A Nitsche container: the field is broken across the interfaces,
            # the potential is glued (its gradients are the kernel the penalty
            # leaves alone); the face terms couple cells of two patches, so the
            # auxiliary probes are coloured on the sandwich's own graph.
            targets = [patch.variables for patch in scheme_pytree.schemes]
            table = concatenated_dof_table(targets)
            gradient, _, potential = block_discrete_derivative(
                scheme_pytree.block_mesh,
                [self.potential_factory(space.mesh) for space in targets],
                targets,
                table,
            )
            vector_space = GluedSpace(table, targets)
            constrained = np.asarray(scheme_pytree._boundary_node_indices)
            aux_colours = _sandwich_colours(gradient, coupling_edges(scheme_pytree))
        else:
            vector_space = scheme_pytree.variables
            potential = self.potential_factory(vector_space.mesh)
            gradient, _ = local_discrete_gradient(potential, vector_space)
            # The potential vanishes where the field is imposed (a PEC wall):
            # the operator's constrained columns are eliminated, so a gradient
            # reaching them is not curl-free as the operator sees it.
            from scimba_jax.linear_approximation.transfer.hierarchy import (
                _dirichlet_nodes,
            )

            constrained = _dirichlet_nodes(scheme_pytree)
        if constrained is not None and len(constrained):
            gradient = gradient.without_columns_touching(constrained)
        n_fields = int(scimba.xp.size(vector_space.dofsl)) // gradient.shape[0]
        fine = None if n_fields == 1 else node_colours(vector_space)
        # `G^T J G`'s nodal graph is a superset of the auxiliary operator's.
        return gradient, (fine, node_colours(potential, aux_colours))

    def _values(
        self, colours: tuple, gradient: Any, scheme_pytree: Any, dofsl: Any, matvec
    ) -> tuple:
        """The state's data on the structure (array operations: a refresh)."""
        fine, aux = colours
        n_fields = int(scimba.xp.size(dofsl)) // gradient.shape[0]
        if fine is None:
            diagonal = coloured_jacobi(scheme_pytree, dofsl, matvec).inverse
            fine_inverse = diagonal.reshape(-1, 1, 1)
        else:
            fine_inverse = probed_node_blocks(fine, n_fields, matvec)
        aux_inverse = probed_node_blocks(
            aux, n_fields, lambda p: gradient.rmatvec(matvec(gradient @ p))
        )
        # No `self.omega` here: `smooth` already multiplies by it.
        return (
            fine_inverse,
            gradient,
            aux_inverse,
            scimba.xp.asarray(self.omega_aux),
        )

    def refresh_plan(self, scheme_pytree: Any, matvec: Callable, state: Any) -> Any:
        """The colours of both relaxations (the gradient is in the state).

        Args:
            scheme_pytree: The level's scheme.
            matvec: The level's operator.
            state: What :meth:`setup` returned on it.

        Returns:
            ``(fine colours or None, auxiliary colours)``.
        """
        return self._structure(scheme_pytree)[1]

    def refresh(
        self,
        plan: Any,
        state: Any,
        scheme_pytree: Any,
        dofsl: Any,
        matvec: Callable,
    ) -> Any:
        """Both relaxations probed again on the plan's colours (traceable).

        Args:
            plan: What :meth:`refresh_plan` returned.
            state: The current state (its gradient is kept).
            scheme_pytree: The level's scheme, new values.
            dofsl: Its linearisation point.
            matvec: Its operator.

        Returns:
            The new state.
        """
        data = self._values(plan, state.data[1], scheme_pytree, dofsl, matvec)
        return SmootherState(data, state.make_apply)


def _power_norm(
    iterations: int, state: SmootherState, residual: Callable, n_dofs: int
) -> Any:
    """The last norm of ``iterations`` normalised products by ``M^-1 A``."""
    vector = scimba.random.normal(scimba.random.key(0), (n_dofs,))
    vector = vector / scimba.xp.linalg.norm(vector)

    def step(v, _):
        product = state.apply(residual(v))
        norm = scimba.xp.linalg.norm(product)
        return product / norm, norm

    _, norms = scimba.lax.scan(step, vector, None, length=iterations)
    return norms[-1]


_power_norm_jit = scimba.jit(_power_norm, static_argnums=(0, 3))


class ChebyshevSmoother(AbstractSmoother):
    """Jacobi-preconditioned Chebyshev: a polynomial fitted to the spectrum.

    Bounds measured per level by a power iteration on ``M^-1 A``; the ``nu`` of
    :meth:`smooth` is the polynomial degree.

    Args:
        lower_fraction: Lower end of the fitted interval, as a fraction of the
            estimated ``lambda_max``; ``None``: the inner smoother's choice for
            the level (``chebyshev_fraction(state)``), else 0.3.
        safety: Inflation applied to the estimate.
        power_iterations: Iterations of the power method.
        diagonal: ``diag(A)`` when already known (single-level use only);
            probed by colouring when omitted.
        nonlinear: Must stay False.
        fuse_residual: Return the sweeps' final residual from the same traced
            operator (off by default here).
        inner: A smoother whose (linear, symmetric) ``M^-1`` the polynomial
            is taken in instead of the inverted diagonal, e.g. an additive
            Schwarz over cell patches; ``None``: Jacobi.

    Raises:
        NotImplementedError: If ``nonlinear`` is requested.
    """

    lower_fraction: float | None = 0.3
    safety: float = 1.1
    power_iterations: int = 20
    inner: Any = None

    def _eq_key(self) -> tuple:
        """The base key, plus the fitted interval and the inner smoother."""
        return super()._eq_key() + (
            self.lower_fraction,
            self.safety,
            self.power_iterations,
            self.inner,
        )

    def __init__(
        self,
        lower_fraction: float | None = 0.3,
        safety: float = 1.1,
        power_iterations: int = 20,
        diagonal: scimba.xp.ndarray | None = None,
        nonlinear: bool = False,
        fuse_residual: bool = False,
        inner: Any = None,
    ):
        if nonlinear:
            raise NotImplementedError(
                "Chebyshev smoothing is a polynomial in the operator; the FAS "
                "regime has no operator to take a polynomial of. Use a "
                "nonlinear Jacobi or Gauss-Seidel sweep there."
            )
        self.lower_fraction = lower_fraction
        self.safety = safety
        self.power_iterations = power_iterations
        self.diagonal = None if diagonal is None else scimba.xp.asarray(diagonal)
        self.omega = 1.0
        self.nonlinear = False
        self.fuse_residual = fuse_residual
        self.inner = inner

    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ):
        """The same coloured diagonal as :class:`DampedJacobiSmoother`.

        Args:
            scheme_pytree: The scheme carrying the parameters.
            dofsl: Linearisation point.
            residual_fn: Unused.
            matvec: ``v -> J v``, flat: what the diagonal is read from or probed
                with.

        Returns:
            The diagonal action, as a ``(factory, data)`` pair.
        """
        if self.diagonal is not None:
            return _scale_apply, 1.0 / self.diagonal
        # With `matvec` and `dofsl`, as Jacobi does.
        return _scale_apply, coloured_jacobi(scheme_pytree, dofsl, matvec).inverse

    def setup(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ) -> SmootherState:
        """Build ``M^-1``, then measure this level's spectrum.

        Args:
            scheme_pytree: The scheme carrying the parameters.
            dofsl: Linearisation point.
            residual_fn: Unused: the smoother is linear.
            matvec: ``v -> J v``, flat. Required.

        Returns:
            A :class:`SmootherState` whose ``extra`` is ``(lambda_min,
            lambda_max)`` for this level.
        """
        if self.inner is None:
            state = super().setup(scheme_pytree, dofsl, residual_fn, matvec)
        else:
            # the inner smoother's M^-1 (its additive form for a Schwarz sweep)
            state = self.inner.setup(scheme_pytree, dofsl, residual_fn, matvec)
        return self._bounded(state, dofsl, residual_fn if self.nonlinear else matvec)

    def refresh_plan(self, scheme_pytree: Any, matvec: Callable, state: Any) -> Any:
        """The inner smoother's plan (``None`` without one).

        Args:
            scheme_pytree: The level's scheme.
            matvec: The level's operator.
            state: What :meth:`setup` returned on it.

        Returns:
            The plan.
        """
        if self.inner is None:
            return None
        return self.inner.refresh_plan(scheme_pytree, matvec, state)

    def refresh(
        self,
        plan: Any,
        state: Any,
        scheme_pytree: Any,
        dofsl: Any,
        matvec: Callable,
    ) -> Any:
        """The inner smoother refreshed, then this level's spectrum (traceable).

        Args:
            plan: What :meth:`refresh_plan` returned.
            state: The current state.
            scheme_pytree: The level's scheme, new values.
            dofsl: Its linearisation point.
            matvec: Its operator.

        Returns:
            The new state.
        """
        if self.inner is None:
            return self.setup(scheme_pytree, dofsl, matvec=matvec)
        inner = self.inner.refresh(
            plan, state.with_extra(None), scheme_pytree, dofsl, matvec
        )
        return self._bounded(inner, dofsl, matvec)

    def _bounded(self, state: Any, dofsl: Any, operator: Callable) -> Any:
        """``state`` with this level's Chebyshev interval as its ``extra``."""
        # The spectral estimate is eager: it uses the setup's concrete operator.
        lambda_max = self._estimate_lambda_max(
            state, int(scimba.xp.size(dofsl)), operator
        )
        fraction = self.lower_fraction
        if fraction is None:
            choose = getattr(self.inner, "chebyshev_fraction", None)
            fraction = 0.3 if choose is None else choose(state)
        bounds = (fraction * lambda_max, lambda_max)
        return state.with_extra(bounds)

    def _estimate_lambda_max(
        self, state: SmootherState, n_dofs: int, residual: Callable
    ) -> Any:
        """Power iteration on ``M^-1 A`` at setup, an array (traceable)."""
        leaves = scimba.tree_util.tree_leaves((state, residual))
        traced = any(
            scimba.is_tracing(leaf) for leaf in leaves if isinstance(leaf, scimba.Array)
        )
        if traced:
            estimate = _power_norm(self.power_iterations, state, residual, n_dofs)
        elif all(isinstance(leaf, (scimba.Array, np.ndarray)) for leaf in leaves):
            # Eager, on pytrees: their arrays are arguments of one program per
            # structure (a closure made them constants of a new program at
            # every set-up: 1.6 s and 1.5 GB resident for a 3D level).
            estimate = _power_norm_jit(self.power_iterations, state, residual, n_dofs)
        else:
            # a plain function as the operator: closed over
            estimate = scimba.jit(
                lambda: _power_norm(self.power_iterations, state, residual, n_dofs)
            )()
        return estimate * self.safety

    def smooth(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """Apply the degree-``nu`` Chebyshev polynomial.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Polynomial degree (number of matvecs).
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate.
        """
        if nu <= 0:
            return u
        return self._recursion(state, u, b, nu - 1, final=True, residual=residual)[0]

    def smooth_and_residual(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable | None = None,
    ):
        """The polynomial and the residual it ends on, in one traced operator.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Polynomial degree (number of matvecs).
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            ``(u, b - R(u))``, both flat.
        """
        if not self.fuse_residual or nu <= 0:
            smoothed = self.smooth(state, u, b, nu, residual)
            return smoothed, b - residual(smoothed)
        return self._recursion(state, u, b, nu, final=False, residual=residual)

    def _recursion(
        self,
        state: SmootherState,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        steps: int,
        final: bool,
        residual: Callable | None = None,
    ):
        """The Chebyshev three-term recursion, ``steps`` times."""
        lambda_min, lambda_max = state.extra
        theta = 0.5 * (lambda_max + lambda_min)
        delta = 0.5 * (lambda_max - lambda_min)
        sigma = theta / delta

        # `residual` is the operator, `r` the residual vector.
        r = b - residual(u)
        direction = state.apply(r) / theta
        rho = 1.0 / sigma

        def step(carry, _):
            u_cur, r_cur, direction, rho = carry
            u_cur = u_cur + direction
            r_next = r_cur - residual(direction)
            rho_next = 1.0 / (2.0 * sigma - rho)
            direction = rho * rho_next * direction + (
                2.0 * rho_next / delta
            ) * state.apply(r_next)
            return (u_cur, r_next, direction, rho_next), None

        (u, r, direction, _), _ = scimba.lax.scan(
            step, (u, r, direction, rho), None, length=steps
        )
        return (u + direction, r) if final else (u, r)


class BlockGaussSeidelSmoother(PreconditionerSmoother):
    """Cell-block Gauss-Seidel by colours, the DG smoother of the literature.

    Cells of one colour share no face and update together; the colours are
    visited in turn, in reverse after the coarse correction. Elliptic limit
    (orderless). The sweeps are those of :class:`BlockGaussSeidelPreconditioner`
    (one exact block per cell).

    Args:
        omega: Damping factor. 1 is the usual choice for Gauss-Seidel.
        linear_pde: Evaluate the blocks at zero (a linear problem).
    """

    def __init__(self, omega: float = 1.0, linear_pde: bool = False):
        self.omega = omega
        self.linear_pde = linear_pde
        self.nonlinear = False

    @property
    def preconditioner(self) -> BlockGaussSeidelPreconditioner:
        """The preconditioner whose sweeps this smoother runs."""
        return BlockGaussSeidelPreconditioner(
            uniform_mesh=False, linear_pde=self.linear_pde
        )


class BlockJacobiSmoother(PreconditionerSmoother):
    """One dense block per DG cell, inverted at setup (DG only).

    ``uniform_mesh=False`` by default: a replicated block is wrong on boundary
    cells.

    Args:
        omega: Damping factor.
        uniform_mesh: Compute one block and replicate it.
        linear_pde: Evaluate the block at zero, dropping the dependence on the
            DOFs.
        nonlinear: Whether to sweep on ``F(u)`` rather than ``J v``.
        fuse_residual: Return the sweeps' final residual from the same traced
            operator (see :meth:`AbstractSmoother.smooth_and_residual`).
    """

    def __init__(
        self,
        omega: float = 0.8,
        uniform_mesh: bool = False,
        linear_pde: bool = False,
        nonlinear: bool = False,
        fuse_residual: bool = True,
    ):
        super().__init__(
            BlockJacobiPreconditioner(uniform_mesh=uniform_mesh, linear_pde=linear_pde),
            omega=omega,
            nonlinear=nonlinear,
            fuse_residual=fuse_residual,
        )


# ── Schwarz: blocks that span a coupling instead of stopping at it ────────────


def _patch_faces(scheme: Any) -> tuple:
    """Cell DOFs per patch and the ``((patch, cell), (patch, cell))`` faces."""
    patches = getattr(scheme, "schemes", [scheme])
    if getattr(scheme, "extraction", None) is not None:  # a conforming container
        per_patch = _patch_cell_dofs(scheme, patches)
    else:
        sizes = [int(scimba.xp.size(patch._initial_dofs())) for patch in patches]
        offsets = np.cumsum([0] + sizes)
        per_patch = [_cell_dofs(p, o) for p, o in zip(patches, offsets)]
    pairs = []
    for index, patch in enumerate(patches):
        left, right = _face_neighbours(patch.variables.mesh)
        pairs.extend(
            ((index, int(one)), (index, int(two)))
            for one, two in zip(np.asarray(left), np.asarray(right))
        )
    traces = getattr(scheme, "traces", None)
    if traces is not None:
        pairs.extend(
            (
                (int(traces.patch_left[f]), int(traces.cell_left[f])),
                (int(traces.patch_right[f]), int(traces.cell_right[f])),
            )
            for f in range(len(traces.patch_left))
        )
    return per_patch, pairs


def face_patches(scheme: Any) -> tuple:
    """One block per face: the DOFs of the two cells the face separates.

    Patch interfaces of a container are faces too. Blocks overlap (Schwarz).

    Args:
        scheme: A mono-domain scheme or a block-structured container.

    Returns:
        One sorted array of global DOF indices per face.
    """
    per_patch, pairs = _patch_faces(scheme)
    return tuple(
        np.union1d(per_patch[p][c], per_patch[q][d]) for (p, c), (q, d) in pairs
    )


def vanka_star_patches(scheme: Any, centre: int = -1) -> tuple:
    """One block per node of the centre space: the Vanka block of Taylor-Hood.

    The node's own unknown and every unknown of the other spaces in the cells
    sharing it (vertex-star Vanka: Manservisi 2006, Adler et al. 2016).

    Args:
        scheme: A multi-space scheme whose ``centre`` space is nodal (FEM).
        centre: Index of the space whose nodes centre the stars.

    Returns:
        One sorted array of flat DOF indices per node of the centre space.

    Raises:
        ValueError: If the spaces do not share one refinement, or if the centre
            space is not nodal (a DG pressure has no shared node).
    """
    from scimba_jax.linear_approximation.galerkin.galerkin import (
        check_same_refinement,
    )

    spaces = scheme.variables_list
    # One refinement, not one mesh OBJECT: a scheme rebuilt from its pytree (the
    # set-up of a FAS cycle inside a solve) holds one copy of the mesh per space.
    check_same_refinement(spaces)
    centre = centre % len(spaces)
    hub = spaces[centre]
    if not hasattr(hub, "connectivity"):
        raise ValueError(
            "vanka_star_patches centres its blocks on the NODES of a continuous "
            "space; a discontinuous one has none shared."
        )
    offsets = np.cumsum([0] + [int(scimba.xp.size(v.dofsl)) for v in spaces])
    others = np.concatenate(
        [
            _space_cell_dofs(variables, offsets[index])
            for index, variables in enumerate(spaces)
            if index != centre
        ],
        axis=1,
    )  # (n_cells, the other spaces' dofs of a cell)
    width = int(hub.dofsl.shape[-1])

    n_nodes = int(hub.n_nodes_total)
    own = offsets[centre] + np.arange(n_nodes)[:, None] * width + np.arange(width)
    stars = members_of(np.asarray(hub.connectivity), n_nodes)
    return tuple(
        np.unique(np.concatenate([others[star].ravel(), own[n]]))
        for n, star in enumerate(stars)
    )


def cell_patches(scheme: Any) -> tuple:
    """One block per cell: itself and every cell sharing a face with it.

    Args:
        scheme: A mono-domain scheme or a block-structured container.

    Returns:
        One sorted array of global DOF indices per cell.
    """
    per_patch, pairs = _patch_faces(scheme)
    neighbours = {
        (p, c): {(p, c)} for p, dofs in enumerate(per_patch) for c in range(len(dofs))
    }
    for one, two in pairs:
        neighbours[one].add(two)
        neighbours[two].add(one)
    return tuple(
        np.unique(np.concatenate([per_patch[p][c] for p, c in sorted(members)]))
        for members in neighbours.values()
    )


def line_patches(scheme: Any) -> tuple:
    """One block per line of cells, in every direction: rows, then columns.

    For anisotropic operators; with :class:`~.schwarz.Schwarz` it is alternating
    line relaxation.

    Args:
        scheme: A mono-domain scheme on a Cartesian (tensor) mesh, the cells
            numbered ``cell = i * n_y + j`` in 2-D.

    Returns:
        One sorted array of global DOF indices per line: every line along the
        first axis, then every line along the second, and so on.
    """
    dofs = _cell_dofs(scheme, 0)
    return tuple(np.unique(dofs[line].reshape(-1)) for line in cell_lines(scheme))


def cell_closure_patches(scheme: Any) -> tuple:
    """One block per cell: the DOFs of that cell only (its closure).

    Smaller than :func:`cell_patches` (no neighbour), larger than a vertex
    block: on a Hermite-Bezier space it couples the value and derivative
    DOFs of the cell's corners, which point and vertex-block Jacobi leave to
    the coarse levels (see the NOTES). A conforming container's patches are
    read through its ``extraction`` (a cell of a weighted one holds every
    global DOF its local DOFs read).

    Args:
        scheme: A mono-domain scheme or a conforming container.

    Returns:
        One sorted array of global DOF indices per cell.
    """
    if getattr(scheme, "extraction", None) is None:
        return tuple(np.unique(row) for row in _cell_dofs(scheme, 0))
    blocks = []
    for mapped in _patch_cell_dofs(scheme, scheme.schemes):
        blocks.extend(np.unique(row) for row in mapped)
    return tuple(blocks)


def cell_lines(scheme: Any) -> tuple:
    """The cells of every line of a Cartesian mesh, in order along the line.

    Args:
        scheme: A mono-domain scheme on a Cartesian (tensor) mesh, the cells
            numbered ``cell = i * n_y + j`` in 2-D.

    Returns:
        One array of cell indices per line: every line along the first axis,
        then every line along the second, and so on.

    Raises:
        ValueError: On a block-structured container, whose lines would cross
            patches: not implemented.
    """
    if hasattr(scheme, "schemes"):
        raise ValueError("line rules work on one Cartesian patch, not a container.")
    mesh = scheme.variables.mesh
    n_cells = tuple(int(n) for n in np.asarray(mesh.n_cells).reshape(-1))
    grid = np.arange(int(np.prod(n_cells))).reshape(n_cells)
    lines = []
    for axis in range(grid.ndim):
        lines.extend(np.moveaxis(grid, axis, -1).reshape(-1, n_cells[axis]))
    return tuple(lines)


@dataclasses.dataclass(frozen=True)
class StridedCellClosures:
    """The closures of every ``stride``-th cell per axis (and of the last one).

    On a space whose cells share many DOFs (a smooth spline: a function is in
    ``(p + 1)^d`` cell closures), the closures of every cell overlap that many
    times; every ``stride``-th one still covers every DOF, with about half a
    closure of overlap per axis instead of all but one function. ``None``
    picks the stride per axis from the space: half the closure's width in 1D
    functions over the shift of the closure from one cell to the next (2 for
    a cubic C^2 spline, 3 for a quintic C^4 one, 1 for Lagrange and
    Hermite-Bezier spaces). A frozen dataclass: equal by value (it sits in
    the smoother's identity key).

    Args:
        stride: Cells between two patches along an axis; ``None``: chosen.
    """

    stride: int | None = None

    def __call__(self, scheme: Any) -> tuple:
        """One sorted DOF array per kept cell.

        Args:
            scheme: A mono-domain scheme on a Cartesian (tensor) mesh.

        Returns:
            The patches.
        """
        mesh = getattr(getattr(scheme, "variables", None), "mesh", None)
        n_cells = tuple(int(n) for n in np.atleast_1d(getattr(mesh, "n_cells", ())))
        if (
            getattr(scheme, "extraction", None) is not None
            or mesh is None
            or len(n_cells) != int(mesh.dim)
            or getattr(mesh, "wants_unit_cell_points", False)
        ):
            # a container or an unstructured mesh: every cell's closure
            return cell_closure_patches(scheme)
        strides = (
            _closure_strides(scheme, n_cells)
            if self.stride is None
            else (int(self.stride),) * len(n_cells)
        )
        picks = [
            np.unique(np.append(np.arange(0, n, s), n - 1))
            for n, s in zip(n_cells, strides)
        ]
        grid = np.meshgrid(*picks, indexing="ij")
        cells = np.ravel_multi_index(tuple(g.reshape(-1) for g in grid), n_cells)
        table = _cell_dofs(scheme, 0)
        return tuple(np.unique(table[c]) for c in cells)


def _closure_strides(scheme: Any, n_cells: tuple) -> tuple:
    """Per axis, half a closure's width over its shift per cell (at least 1)."""
    from scimba_jax.linear_approximation.basis.tensor_factors import tensor_factor_of
    from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
        _tensor_numbering,
    )

    variables = scheme.variables
    factor = tensor_factor_of(variables.trial_basis)
    dim = len(n_cells)
    if factor is None:
        return (1,) * dim
    n_local = tuple(factor.size(a, dim) for a in range(dim))
    numbering = _tensor_numbering(np.asarray(variables.connectivity), n_cells, n_local)
    if numbering is None:
        return (1,) * dim
    strides = []
    for axis, table in enumerate(numbering[0]):
        if table.shape[0] < 2:
            strides.append(1)
            continue
        shift = max(1, int(table[1].min() - table[0].min()))
        strides.append(max(1, (n_local[axis] // 2) // shift))
    return tuple(strides)


def high_continuity(scheme: Any) -> bool:
    """Whether a scheme's space is a smooth tensor space (C^1 or more across cells).

    A B-spline space of regularity ``r >= 1`` or a Hermite-Bezier space: the
    spaces on which point smoothers are weak (the NOTES).

    Args:
        scheme: A mono-domain scheme.

    Returns:
        True for such a space.
    """
    patches = getattr(scheme, "schemes", None)
    if patches and not hasattr(scheme, "variables_list"):
        # a container: its patches' spaces
        return any(high_continuity(patch) for patch in patches)
    spaces = getattr(scheme, "variables_list", None) or [
        getattr(scheme, "variables", None)
    ]
    for variables in spaces:
        basis = getattr(variables, "trial_basis", None)
        if getattr(basis, "hermite_order", None) is not None:
            return True
        regularity = getattr(basis, "spline_regularity", None)
        if regularity is not None and np.min(np.atleast_1d(regularity)) >= 1:
            return True
    return False


def cell_patch_chebyshev(lower_fraction: float = 0.05) -> "ChebyshevSmoother":
    """Chebyshev over the additive cell-closure Schwarz.

    One block per kept cell (its own DOFs; every cell, or every ``s``-th on a
    smooth spline, :class:`StridedCellClosures`), solved exactly: by fast
    diagonalisation on a factorised Kronecker level, by dense inverses
    otherwise (``local_solver="auto"``); all blocks at once, one product per
    degree, the overlap handled by the polynomial. Bounded counts in ``h`` on
    Hermite-Bezier n = 1, 2 and B-splines, growing with the degree in 3D
    (solvers NOTES); the levels of :func:`fast_diagonalisation_chebyshev`
    without a separable model take it.

    Args:
        lower_fraction: Lower end of the fitted interval (fraction of
            ``lambda_max``).

    Returns:
        The smoother.
    """
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz

    inner = Schwarz(
        patches=StridedCellClosures(), combine="additive", local_solver="auto"
    )
    return ChebyshevSmoother(lower_fraction=lower_fraction, inner=inner)


def _global_fd_factory(data: tuple, sizes: tuple) -> Callable:
    """``r -> M^-1 r`` of a global fast diagonalisation (module level: stable)."""
    from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
        global_fd_apply,
    )

    return global_fd_apply(data, sizes[1:])


class FastDiagonalisationSmoother(AbstractSmoother):
    """``M`` a Kronecker sum standing for the level's operator, inverted exactly.

    On a scalar tensor space (B-splines, Hermite-Bezier, Lagrange ``Q_k`` on
    a structured mesh) the operator of a first-order form is modelled by
    ``c_0 (x)_a M_a + sum_a c_a M_0 (x) .. K_a .. (x) M_{d-1}`` on the 1D
    mass and stiffness matrices of the axes, inverted on the whole grid by
    fast diagonalisation (one small generalised eigenproblem per axis,
    ``2 d`` contractions per application). The model is the operator itself
    for a constant diagonal coefficient on boxes (a factorised Kronecker
    level); otherwise its coefficients are the means of the tangent's
    diagonal (or a least-squares fit of dense element matrices) and a
    diagonal scaling ``S^2 = diag(K) / diag(A)`` puts the operator's own
    diagonal back (``S K^-1 S``). The ratio to the operator is then bounded
    by the variation of the coefficient and of the geometry, independently
    of ``h`` and of the degree. A level where no model applies (no tensor
    layout, a vector field, a second-order form, Dirichlet on part of a
    side, a container) takes ``fallback``. Linear and symmetric: the inner
    preconditioner of a :class:`ChebyshevSmoother`.

    Args:
        fallback: The smoother of the levels without a model (``None``:
            such a level raises).
        scaling: Whether to apply the diagonal scaling on inexact models.
        fallback_fraction: The Chebyshev lower fraction over the fallback.
        patchwise: On a conforming container (no global grid), the
            combination of the per-patch fast diagonalisation and its
            interface closure (``"multiplicative"``, ``"additive"``), or
            ``None`` to go to ``fallback`` directly
            (``solvers/patch_fast_diagonalisation.py``).
        closure: Its closure rule (``"strips"``, ``"interface"``, ``"cells"``).
        model: The per-patch model fitted to dense blocks: ``"constant"``
            coefficients on the 1D matrices, or ``"separable"`` weighted 1D
            matrices (exact on a separable metric, a polar sector).

    Raises:
        ValueError: On an unknown ``model``.
    """

    fallback: Any = None
    scaling: bool = True
    fallback_fraction: float = 0.05
    patchwise: str | None = "multiplicative"
    closure: str = "strips"
    model: str = "constant"

    def __init__(
        self,
        fallback: Any = None,
        scaling: bool = True,
        fallback_fraction: float = 0.05,
        patchwise: str | None = "multiplicative",
        closure: str = "strips",
        model: str = "constant",
    ):
        if model not in ("constant", "separable"):
            raise ValueError(f"model={model!r}: expected 'constant' or 'separable'.")
        self.fallback = fallback
        self.scaling = scaling
        self.fallback_fraction = fallback_fraction
        self.patchwise = patchwise
        self.closure = closure
        self.model = model
        self.omega = 1.0
        self.nonlinear = False
        self.fuse_residual = True
        self.share_trace = True

    def _eq_key(self) -> tuple:
        """The base key, plus the fallback, its fraction and the scaling."""
        return super()._eq_key() + (
            self.fallback,
            self.scaling,
            self.fallback_fraction,
            self.patchwise,
            self.closure,
            self.model,
        )

    def _data(self, matvec: Callable | None, plan: Any = None) -> tuple | None:
        if plan is not None:
            built = matvec.global_fast_diagonalisation_refreshed(plan)
        else:
            method = getattr(matvec, "global_fast_diagonalisation", None)
            if method is None:
                built = None
            elif self.model == "constant":
                built = method()
            else:
                built = method(model=self.model)
        if built is None:
            return None
        data, sizes = built
        if not self.scaling:
            vectors, denominator, free, scale, order = data
            data = (vectors, denominator, free, scimba.xp.ones_like(scale), order)
        return data, ("fd",) + tuple(sizes)

    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ):
        """The fast-diagonalisation data of this level.

        Args:
            scheme_pytree: The scheme of the level.
            dofsl: Linearisation point (unused: the model is the operator's).
            residual_fn: Unused.
            matvec: The level's operator; a ``BlockMatvec`` gives the model.

        Returns:
            ``(factory, data, sizes)``.

        Raises:
            ValueError: If the level has no separable model.
        """
        built = self._data(matvec)
        if built is None:
            raise ValueError(
                "no separable (Kronecker) model of this level: a scalar tensor "
                "space with stored blocks, a first-order form and Dirichlet on "
                "whole sides is needed; give a fallback smoother."
            )
        return _global_fd_factory, built[0], built[1]

    def setup(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ) -> SmootherState:
        """This level's state: the fast diagonalisation, or the fallback's.

        Args:
            scheme_pytree: The scheme of the level.
            dofsl: Linearisation point.
            residual_fn: ``u -> F(u)``, flat (for the fallback).
            matvec: ``v -> J v``, flat.

        Returns:
            The :class:`SmootherState`.
        """
        built = self._data(matvec)
        if built is None and self.patchwise is not None:
            from scimba_jax.linear_approximation.solvers import (
                patch_fast_diagonalisation as patchwise,
            )

            state = patchwise.patch_fd_state(
                scheme_pytree, matvec, self.closure, self.patchwise, self.model
            )
            if state is not None:
                return SmootherState(state[0], patchwise.make_apply, sizes=state[1])
        if built is None:
            if self.fallback is None:
                return super().setup(scheme_pytree, dofsl, residual_fn, matvec)
            return self.fallback.setup(scheme_pytree, dofsl, residual_fn, matvec)
        return SmootherState(built[0], _global_fd_factory, sizes=built[1])

    def refresh_plan(self, scheme_pytree: Any, matvec: Callable, state: Any) -> Any:
        """The structure the state was set up on (host, once).

        The global fast diagonalisation: its held lines, grid order and
        fitted tables (``BlockMatvec.global_fast_diagonalisation_plan``);
        the patchwise one is set up again from the values (its own plan is
        cached on the container); a fallback state: the fallback's plan.

        Args:
            scheme_pytree: The level's scheme.
            matvec: The level's operator.
            state: What :meth:`setup` returned on it.

        Returns:
            The plan, or ``None``.

        Raises:
            NotImplementedError: If the global state's structure cannot be
                read again.
        """
        if state.make_apply is _global_fd_factory:
            plan = (
                matvec.global_fast_diagonalisation_plan()
                if self.model == "constant"
                else matvec.global_fast_diagonalisation_plan(model=self.model)
            )
            if plan is None:
                raise NotImplementedError(
                    "No refresh plan for this fast diagonalisation."
                )
            return plan
        if self._is_patchwise(state) or self.fallback is None:
            return None
        return self.fallback.refresh_plan(scheme_pytree, matvec, state)

    def refresh(
        self,
        plan: Any,
        state: Any,
        scheme_pytree: Any,
        dofsl: Any,
        matvec: Callable,
    ) -> Any:
        """The state for new operator values, on the set-up's layout (traceable).

        Args:
            plan: What :meth:`refresh_plan` returned.
            state: The current state.
            scheme_pytree: The level's scheme, new values.
            dofsl: Its linearisation point.
            matvec: Its operator.

        Returns:
            The new state.
        """
        if state.make_apply is _global_fd_factory:
            data, sizes = self._data(matvec, plan)
            return SmootherState(data, _global_fd_factory, sizes=sizes)
        if self._is_patchwise(state) or self.fallback is None:
            return self.setup(scheme_pytree, dofsl, matvec=matvec)
        return self.fallback.refresh(plan, state, scheme_pytree, dofsl, matvec)

    @staticmethod
    def _is_patchwise(state: Any) -> bool:
        from scimba_jax.linear_approximation.solvers import (
            patch_fast_diagonalisation as patchwise,
        )

        return state.make_apply is patchwise.make_apply

    def chebyshev_fraction(self, state: SmootherState) -> float:
        """The lower end of the Chebyshev interval for this level's state.

        Measured (solvers NOTES): 0.5 over the fast diagonalisation; over
        the fallback :attr:`fallback_fraction` (0.05 for the additive
        cell-closure Schwarz, 0.3 for Jacobi).

        Args:
            state: What :meth:`setup` returned.

        Returns:
            The fraction of ``lambda_max``.
        """
        if state.make_apply is _global_fd_factory:
            return FD_CHEBYSHEV_FRACTION
        if getattr(state.make_apply, "__module__", "").endswith(
            "patch_fast_diagonalisation"
        ):
            return PATCH_FD_CHEBYSHEV_FRACTION[state.sizes[1]]
        return self.fallback_fraction


#: Lower end of the Chebyshev interval over a fast diagonalisation (NOTES).
FD_CHEBYSHEV_FRACTION = 0.5
#: The same over the patchwise one, per combination (NOTES, 2026-10-30).
PATCH_FD_CHEBYSHEV_FRACTION = {"additive": 0.3, "multiplicative": 0.5}


def fast_diagonalisation_chebyshev(
    fallback: str = "cells",
    patchwise: str = "multiplicative",
    model: str = "constant",
    closure: str = "strips",
) -> ChebyshevSmoother:
    """Chebyshev over the global fast diagonalisation, the smoother of tensor spaces.

    :class:`FastDiagonalisationSmoother` on every level that has a separable
    model; on the others the additive cell-closure Schwarz of
    :func:`cell_patch_chebyshev` (``"cells"``, smooth spaces) or point
    Jacobi (``"jacobi"``, the Chebyshev of Lagrange spaces), each level with
    its own Chebyshev interval.

    Args:
        fallback: ``"cells"`` or ``"jacobi"``.
        patchwise: On a container, how the per-patch fast diagonalisation and
            its interface closure combine (``FastDiagonalisationSmoother``):
            ``"multiplicative"`` (two operator products more per application)
            or ``"additive"`` (measured, 9 polar-ring patches of 96^2 cubic
            splines, Poisson: 12 iterations at 17 ms against 11 at 30 ms).
        model: The per-patch model (``FastDiagonalisationSmoother``).
        closure: On a container, the interface closure (``"strips"``,
            ``"interface"``, ``"cells"``; measured on the polar ring above,
            additive: 12, 9 and 10 iterations).

    Returns:
        The smoother.

    Raises:
        ValueError: On another fallback.
    """
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz

    if fallback == "cells":
        inner = FastDiagonalisationSmoother(
            fallback=Schwarz(
                patches=StridedCellClosures(), combine="additive", local_solver="auto"
            ),
            fallback_fraction=0.05,
            patchwise=patchwise,
            model=model,
            closure=closure,
        )
    elif fallback == "jacobi":
        inner = FastDiagonalisationSmoother(
            fallback=DampedJacobiSmoother(),
            fallback_fraction=0.3,
            patchwise=patchwise,
            model=model,
            closure=closure,
        )
    else:
        raise ValueError(f"fallback={fallback!r}: expected 'cells' or 'jacobi'.")
    return ChebyshevSmoother(lower_fraction=None, inner=inner)


def _c1_container(scheme: Any) -> bool:
    """Whether a scheme is a container of C^1 (cubic) Hermite-Bezier patches."""
    patches = getattr(scheme, "schemes", None)
    if not patches or hasattr(scheme, "variables_list"):
        return False
    orders = {
        getattr(getattr(p, "variables", None), "trial_basis", None) for p in patches
    }
    orders = {getattr(basis, "hermite_order", None) for basis in orders}
    return orders == {1}


def _patchwise_applies(scheme: Any) -> bool:
    """Whether a container's patches carry the models of the patchwise smoother."""
    from scimba_jax.linear_approximation.solvers import patch_fast_diagonalisation

    try:
        return patch_fast_diagonalisation.build_plan(scheme) is not None
    except Exception:  # a container the plan cannot read: the fallback
        return False


def _scalar_tensor_plan(scheme: Any, min_local: int = 3) -> bool:
    """Whether a scheme is factorised on a scalar first-order plan of some degree."""
    from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation

    try:
        if not sum_factorisation.applies(scheme):
            return False
    except Exception:  # not a FE scheme with an assembly to prepare
        return False
    plan = scheme._sumfact_plan
    return (
        plan.n_comp == 1 and plan.order == 1 and min(plan.layout.n_local) >= min_local
    )


def _has_pole(scheme: Any) -> bool:
    """Whether a container's block mesh has a polar point (sides collapsed to one)."""
    block = getattr(scheme, "block_mesh", None)
    if block is None or not hasattr(block, "macro"):
        return False
    from scimba_jax.linear_approximation.basis.singular_points import (
        block_singular_points,
    )

    try:
        return bool(block_singular_points(block).poles)
    except Exception:  # a macro-mesh the check cannot read: no pole known
        return False


def default_smoother(scheme: Any) -> AbstractSmoother:
    """The smoother a multigrid uses when none is given.

    :func:`fast_diagonalisation_chebyshev` on a smooth tensor space
    (:func:`high_continuity`; on a container, the fast diagonalisation
    patch by patch with its interface closure, the levels without a model
    taking the cell-closure Schwarz; a container of C^1 Hermite-Bezier
    patches without tensor models, and a container with a polar point,
    keep Jacobi, the faster there) and on a
    factorised scalar Lagrange space of degree 2 or more (its levels without
    a model taking Jacobi; on ``Q1`` Jacobi is the cheaper, NOTES),
    Jacobi-preconditioned Chebyshev elsewhere.

    Args:
        scheme: The finest level's scheme.

    Returns:
        The smoother.
    """
    if high_continuity(scheme):
        if _c1_container(scheme) and not _patchwise_applies(scheme):
            # measured 6-8 iterations against 9 for the cell closures (NOTES)
            return ChebyshevSmoother()
        if _has_pole(scheme):
            # a polar patch's tensor model is poor (1/r): Jacobi-Chebyshev
            # takes more iterations and less time (NOTES, polar disk)
            return ChebyshevSmoother()
        return fast_diagonalisation_chebyshev("cells")
    if _scalar_tensor_plan(scheme):
        return fast_diagonalisation_chebyshev("jacobi")
    return ChebyshevSmoother()


class FastDiagonalisationPreconditioner(ScimbaPytree, AbstractPreconditioner):
    """The fast diagonalisation of a tensor space's operator, set up once on a scheme.

    One tensor patch: the global fast diagonalisation of
    :class:`FastDiagonalisationSmoother` as a Krylov preconditioner. On a
    scalar tensor space (B-splines, Lagrange ``Q_k``) of a structured mesh
    with a constant diagonal coefficient, the operator ``c_0 M + sum_a c_a
    K_a`` (a mass, or the stage operator ``M + a_ii dt K`` of a Runge-Kutta
    step) is inverted exactly (``2 d`` contractions with the 1D eigenvectors
    per application), so a Krylov solve preconditioned by it stops after one
    iteration; elsewhere it is the scaled Kronecker model (bounded ratio, a
    few iterations). A conforming container of tensor patches: the
    fast diagonalisation of each patch and the dense blocks of its interface
    strips (``patch_fast_diagonalisation``), combined additively or as their
    symmetric product. Set up eagerly on the host, frozen afterwards: the
    stages of a time loop at fixed ``dt`` reuse it
    (``time_discrete_fe_scheme.stage_scheme`` builds the reference stage
    scheme).

    ``model="separable"`` fits each patch with weighted 1D matrices instead
    of constant coefficients (``sum_factorisation.separable_kronecker_fit``,
    the separable coefficients of Sangalli and Tani): exact on a separable
    metric, a polar sector whose radial and angular coefficients vary as
    ``r`` and ``1 / r`` (the constant model averages them).

    Args:
        scheme: The reference scheme (its blocks are assembled here).
        model: ``"constant"`` or ``"separable"``.
        combine: On a container, ``"additive"`` or ``"multiplicative"``.
        closure: On a container, the interface closure (``"strips"``,
            ``"interface"``, ``"cells"``).

    Raises:
        ValueError: If the scheme's operator has no separable model.
    """

    data: Any = None

    def __init__(
        self,
        scheme: Any,
        model: str = "constant",
        combine: str = "additive",
        closure: str = "strips",
    ):
        from scimba_jax.linear_approximation.transfer.hierarchy import (
            level_from_scheme,
        )

        matvec = level_from_scheme(scheme).matvec
        built = FastDiagonalisationSmoother(model=model)._data(matvec)
        self.patchwise = False
        if built is None:
            from scimba_jax.linear_approximation.solvers import (
                patch_fast_diagonalisation as patchwise,
            )

            built = patchwise.patch_fd_state(scheme, matvec, closure, combine, model)
            self.patchwise = built is not None
        if built is None:
            raise ValueError(
                "no separable (Kronecker) model of this scheme: a scalar tensor "
                "space (or a container of tensor patches) with stored blocks, a "
                "first-order form and Dirichlet on whole sides is needed."
            )
        self.data, self.sizes = built[0], tuple(built[1])

    def build(
        self, scheme_pytree: Any, dofsl: Any, residual_fn: Any, jvp_fn: Any = None
    ) -> Callable:
        """``r -> M^-1 r`` (flat).

        Args:
            scheme_pytree: Unused (set up once).
            dofsl: Unused.
            residual_fn: Unused.
            jvp_fn: Unused.

        Returns:
            The application.
        """
        if self.patchwise:
            from scimba_jax.linear_approximation.solvers import (
                patch_fast_diagonalisation as patchwise,
            )

            return patchwise.make_apply(self.data, self.sizes)
        return _global_fd_factory(self.data, self.sizes)
