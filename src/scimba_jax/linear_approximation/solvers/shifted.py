"""One API for the shifted operators ``A + sigma M``, whatever the discretisation.

``sigma = -omega^2 + i eps``: time-harmonic Maxwell (``curl curl E - omega^2 E``,
H(curl)), Galbrun acoustics (``-grad(c^2 div u) - omega^2 u``, H(div)),
Helmholtz (H1). The solve receives the problem, the shift and a
preconditioner factory, nothing else::

    u, report = solve_shifted(problem, shift, preconditioner)

* ``problem``: ``sigma -> scheme | ShiftedSystem``, the discrete ``A + sigma M``
  with its boundary conditions. A scheme (Lagrange, Nedelec, a spline
  container) is read as ``J x = -F(0)``; :func:`pencil` builds the problem from
  a stiffness and a mass scheme assembled once, with the essential data
  lifted (:class:`Lifting`).
* ``preconditioner``: ``(problem, sigma_pc) -> preconditioner``, called once
  with ``sigma_pc = shift + i eps``. :func:`multigrid_factory` takes any
  multigrid built at a shift (the complex shifted Laplacian, a Hiptmair cycle
  with Re/Im node blocks); :func:`positive_part` builds an SPD preconditioner
  on ``A + |sigma| M`` (the spline default: :func:`spline_asp_factory`,
  :func:`spline_h1_factory`).

Why this split, and the measurements: solvers notes ``shifted_operators.md``
and doc_math page 11.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.krylov import linear_solve
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class Lifting(ScimbaPytree):
    """Inhomogeneous essential data by lifting: the held DOFs and their values.

    The operator is assembled with NATURAL conditions; the solve is then
    ``free A free x + held x = free (b - A g)`` and the solution ``x + g``,
    ``g`` the values on the held DOFs and zero elsewhere.

    Args:
        n_dofs: Size of the system.
        held: The held (boundary) DOFs, integers.
        values: Their values (``None``: homogeneous).
    """

    free: Any = None
    lift: Any = None

    def __init__(self, n_dofs: int, held: Any, values: Any = None):
        held = np.asarray(held, dtype=int)
        free = np.ones(int(n_dofs))
        free[held] = 0.0
        lift = np.zeros(int(n_dofs))
        if values is not None:
            lift[held] = np.asarray(values, dtype=float).reshape(-1)
        self.free = scimba.xp.asarray(free)
        self.lift = scimba.xp.asarray(lift)


def _rhs_of(level: Any) -> Any:
    """``b = -F(0)`` of a linear level (read off the assembly when it has it)."""
    if level.residual_lin is not None:
        return -scimba.xp.reshape(level.residual_lin, (-1,))
    return -level.residual_fn(scimba.xp.zeros(level.n_dofs))


class ShiftedSystem(ScimbaPytree):
    """``(K + sigma M) x = b``, flat, with an optional lifting; a jit argument.

    ``K`` and ``M`` are hierarchy ``Level`` objects (assembled once); calling
    the object is the operator. ``sigma`` is a traced scalar, so a new shift
    recompiles nothing.

    Args:
        stiffness: The level of ``K`` (it carries the source: ``b = -F_K(0)``).
        mass: The level of ``M``, or ``None`` (the system is ``K``).
        sigma: The shift (real).
        lifting: A :class:`Lifting`, or ``None``.
        rhs: The unlifted right-hand side (computed when ``None``).
        shared: ``K`` and ``M`` are ``MatrixLevel`` objects on one pattern
            (:func:`pencil`): the product is fused.

    Raises:
        ValueError: On a complex shift.
    """

    stiffness: Any = None
    mass: Any = None
    sigma: Any = None
    lifting: Any = None
    base_rhs: Any = None
    shared: bool = False

    def __init__(
        self,
        stiffness: Any,
        mass: Any = None,
        sigma: Any = 0.0,
        lifting: Lifting | None = None,
        rhs: Any = None,
        shared: bool = False,
    ):
        if np.iscomplexobj(np.asarray(sigma)):
            raise ValueError(
                "a ShiftedSystem is real: a complex shift needs a discretisation "
                "holding E_re + i E_im (problem(sigma) -> scheme), or "
                "positive_part(...) for the preconditioner."
            )
        self.stiffness = stiffness
        self.mass = mass
        self.sigma = scimba.xp.asarray(sigma, dtype=float)
        self.lifting = lifting
        self.base_rhs = _rhs_of(stiffness) if rhs is None else rhs
        self.shared = bool(shared)

    @property
    def n_dofs(self) -> int:
        """Size of the system."""
        return int(self.stiffness.n_dofs)

    def unconstrained(self, x: Any) -> Any:
        """``(K + sigma M) x`` without the lifting's masks."""
        if self.shared:
            k, m = self.stiffness.blocks, self.mass.blocks
            return scimba.ops.segment_sum(
                (k.values + self.sigma * m.values) * x[k.cols],
                k.rows,
                num_segments=k.n_dofs,
                indices_are_sorted=True,
            )
        y = self.stiffness.matvec(x)
        if self.mass is not None:
            y = y + self.sigma * self.mass.matvec(x)
        return y

    def __call__(self, x: Any) -> Any:
        """The solved operator (``free A free + held`` with a lifting)."""
        if self.lifting is None:
            return self.unconstrained(x)
        free = self.lifting.free
        return free * self.unconstrained(free * x) + (1.0 - free) * x

    @property
    def rhs(self) -> Any:
        """The solved right-hand side (``free (b - A g)`` with a lifting)."""
        if self.lifting is None:
            return self.base_rhs
        g = self.lifting.lift
        return self.lifting.free * (self.base_rhs - self.unconstrained(g))

    def finish(self, x: Any) -> Any:
        """The solution's DOFs from the Krylov iterate (``x + g``)."""
        return x if self.lifting is None else x + self.lifting.lift

    def at(self, sigma: Any) -> "ShiftedSystem":
        """The same pencil at another shift (nothing reassembled)."""
        return ShiftedSystem(
            self.stiffness, self.mass, sigma, self.lifting, self.base_rhs, self.shared
        )


def system_of(scheme: Any) -> ShiftedSystem:
    """A linear scheme as a flat system ``J x = -F(0)`` (any discretisation).

    Args:
        scheme: A linear ``Galerkin`` scheme (mono-domain or container), its
            boundary conditions included.

    Returns:
        The system (no mass, no lifting).
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    return ShiftedSystem(level_from_scheme(scheme))


def _as_system(value: Any) -> ShiftedSystem:
    return value if isinstance(value, ShiftedSystem) else system_of(value)


def _matrix_pair(k: Any, m: Any, shape: tuple) -> tuple:
    """``K`` and ``M`` (scipy) as ``MatrixLevel`` objects on one union pattern."""
    import scipy.sparse

    from scimba_jax.linear_approximation.transfer.sparse import MatrixLevel

    k, m = k.tocoo(), m.tocoo()
    rows, cols = np.concatenate([k.row, m.row]), np.concatenate([k.col, m.col])
    zeros_k, zeros_m = np.zeros(k.nnz), np.zeros(m.nnz)

    def on_union(values):
        out = scipy.sparse.csr_matrix((values, (rows, cols)), shape=k.shape)
        out.sum_duplicates()  # explicit zeros kept: the same pattern for both
        out.sort_indices()
        return out

    k_csr = on_union(np.concatenate([k.data, zeros_m]))
    m_csr = on_union(np.concatenate([zeros_k, m.data]))
    # the shared product reads the COO arrays of both
    k_out = MatrixLevel(k_csr, shape, layout="coo")
    m_out = MatrixLevel(m_csr, shape, layout="coo")
    m_out.blocks.rows, m_out.blocks.cols = k_out.blocks.rows, k_out.blocks.cols
    for level, matrix in ((k_out, k_csr), (m_out, m_csr)):
        _DIAGONALS[id(level)] = (level, scimba.xp.asarray(matrix.diagonal()))
    return k_out, m_out


def _built(scheme: Any) -> Any:
    """A scheme, or the zero-argument function that builds it."""
    return scheme() if not hasattr(scheme, "_initial_dofs") else scheme


def pencil(
    stiffness: Any,
    mass: Any,
    lifting: Callable | Lifting | None = None,
    matrices: bool = True,
) -> Callable:
    """``sigma -> K + sigma M``: a problem from two schemes assembled once.

    Args:
        stiffness: The scheme of ``A`` (natural conditions when lifted), with
            the source in its linear form, or a zero-argument function that
            builds it (with ``matrices``, each scheme is then built, read and
            released in turn: one container's tables alive at a time).
        mass: The scheme of ``M`` (the same space), or its builder.
        lifting: A :class:`Lifting`, ``n_dofs -> Lifting``, or ``None``.
        matrices: Keep ``K`` and ``M`` as sparse matrices on one pattern
            (COO, read off the element blocks once) and apply ``K + sigma M``
            as one product (JET H(curl) p = 2, 36k DOFs: footprint of the
            first product 2.1 -> 1.1 GB). Schemes without triplets keep their
            blocks.

    Returns:
        The problem, ``sigma -> ShiftedSystem`` (real ``sigma``).
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    k_level = level_from_scheme(_built(stiffness))
    del stiffness  # with a builder, its container goes with the level
    if callable(lifting) and not isinstance(lifting, Lifting):
        lifting = lifting(k_level.n_dofs)
    rhs = _rhs_of(k_level)
    k_csr = k_level.csr() if matrices else None
    if k_csr is not None:
        shape, k_level = k_level.shape, None
    m_level = level_from_scheme(_built(mass))
    del mass
    m_csr = m_level.csr() if k_csr is not None else None
    shared = m_csr is not None
    if shared:
        k_level, m_level = _matrix_pair(k_csr, m_csr, shape)
    elif k_csr is not None:
        from scimba_jax.linear_approximation.transfer.sparse import MatrixLevel

        k_level = MatrixLevel(k_csr, shape)
        _DIAGONALS[id(k_level)] = (k_level, scimba.xp.asarray(k_csr.diagonal()))
    template = ShiftedSystem(k_level, m_level, 0.0, lifting, rhs, shared)

    def problem(sigma: Any) -> ShiftedSystem:
        return template.at(sigma)

    problem.template = template
    return problem


# -- preconditioner factories ---------------------------------------------------------


class multigrid_factory:  # noqa: N801 (a factory, used like a function)
    """A preconditioner factory from ``sigma -> preconditioner`` (any multigrid).

    The CSL cycle (:func:`~.helmholtz.csl_multigrid`), a Hiptmair cycle with
    Re/Im node blocks on ``MaxwellWeakForm(shift=...)``: the user builds it at
    the shift the solve hands over.

    Args:
        make: ``sigma_pc -> preconditioner`` (an ``MG`` or anything with
            ``build()``, or ``r -> e``).
        positive: The preconditioner is symmetric positive definite (MINRES
            is then the default Krylov method for a real problem).
    """

    def __init__(self, make: Callable, positive: bool = False):
        self.make = make
        self.positive = positive

    def __call__(self, problem: Callable, sigma: Any) -> Any:
        """The preconditioner at ``sigma``."""
        return self.make(sigma)


class positive_part:  # noqa: N801
    """Any SPD preconditioner factory, built on ``A + |sigma| M``.

    The default of spaces without a Re/Im-coupled relaxation (splines): the
    positive part is equivalent to ``A + sigma M`` away from resonances, and
    the indefinite remainder costs a few Krylov iterations.

    Args:
        factory: ``(problem, sigma >= 0) -> preconditioner``.
    """

    positive = True

    def __init__(self, factory: Callable):
        self.factory = factory

    def __call__(self, problem: Callable, sigma: Any) -> Any:
        """The inner factory at ``abs(sigma)``."""
        return self.factory(problem, float(abs(complex(sigma))))


class spline_asp_factory:  # noqa: N801
    """The spline ASP of ``alpha d*d + tau``, built at ``tau = |sigma|``.

    The two H1 hierarchies (:func:`~.spline_auxiliary_space.auxiliary_cycles`)
    are built once, at ``tau_ref`` (the first shift by default), and shared by
    every shift: a new shift re-measures only the smoother's bound (one jitted
    power iteration of the same program). It is a positive-part factory
    (``positive = True``): MINRES is the default Krylov method.

    Args:
        layout: ``n -> block mesh``, nested in ``n``.
        degree: H1 degree ``p``.
        kind: ``"hcurl"`` or ``"hdiv"``.
        n_fine: Cells of the finest level.
        levels: Levels of the H1 hierarchies.
        alpha: The coefficient of the derivative term: a number, or the
            field ``x -> (1,)`` itself (Galbrun's ``c^2(x)``), which then
            weights the vector auxiliary stiffness (a mean value instead
            grows with the contrast: solvers notes ``shifted_operators.md``).
        tau_ref: Mass coefficient of the auxiliary cycles (``None``: the
            first shift's ``|sigma|``).
        essential: The problem holds the essential trace on the boundary.
        **kwargs: Passed to :func:`~.spline_auxiliary_space.spline_auxiliary_space`
            (``smoother``, ``combine``, ``chebyshev_degree``, ``h1_smoother``, ``nu``).
    """

    positive = True

    def __init__(
        self,
        layout: Callable,
        degree: int,
        kind: str,
        n_fine: int,
        levels: int,
        alpha: Any = 1.0,
        tau_ref: float | None = None,
        essential: bool = True,
        **kwargs: Any,
    ):
        self.layout = layout
        self.degree = int(degree)
        self.kind = kind
        self.n_fine = int(n_fine)
        self.levels = int(levels)
        self.alpha = alpha if callable(alpha) else float(alpha)
        self.tau_ref = tau_ref
        self.essential = essential
        self.kwargs = kwargs
        self.cycles = None

    def __call__(self, problem: Callable, sigma: Any) -> Any:
        """The ASP on ``problem(|sigma|)``."""
        from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
            auxiliary_cycles,
            spline_auxiliary_space,
        )

        tau = float(abs(complex(sigma)))
        if self.cycles is None:
            reference = tau if self.tau_ref is None else float(self.tau_ref)
            self.cycles = auxiliary_cycles(
                self.layout,
                self.degree,
                self.n_fine,
                self.levels,
                self.alpha,
                max(reference, 1e-12),
                self.essential,
                self.kwargs.get("h1_smoother"),
                self.kwargs.get("nu", 2),
            )
        system = _as_system(problem(tau))
        options = {k: v for k, v in self.kwargs.items() if k not in ("h1_smoother",)}
        return spline_auxiliary_space(
            self.layout,
            self.degree,
            self.kind,
            self.n_fine,
            self.levels,
            None,
            alpha=self.alpha,
            tau=tau,
            essential=self.essential,
            cycles=self.cycles,
            matvec=system,
            diagonal=operator_diagonal(system),
            **options,
        )


#: The diagonals of the assembled levels, read once per level (a new shift
#: combines them: nothing probed again).
_DIAGONALS: dict = {}


def operator_diagonal(system: ShiftedSystem) -> Any:
    """The diagonal of ``K + sigma M`` (read off the assembled blocks).

    Args:
        system: A pencil system.

    Returns:
        The flat diagonal (1 on the held DOFs of a lifting).
    """
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        coloured_jacobi,
    )

    def diagonal(level):
        key = id(level)
        held = _DIAGONALS.get(key)
        if held is None or held[0] is not level:
            inverse = coloured_jacobi(level.scheme, matvec=level.matvec).inverse
            held = (level, 1.0 / inverse)
            _DIAGONALS[key] = held
        return held[1]

    d = diagonal(system.stiffness)
    if system.mass is not None:
        d = d + system.sigma * diagonal(system.mass)
    if system.lifting is not None:
        free = system.lifting.free
        d = free * d + (1.0 - free)
    return d


# -- the solve ------------------------------------------------------------------------


class ShiftedReport(ScimbaPytree):
    """What a shifted solve reports.

    Args:
        n_iter: Krylov iterations.
        residual: Final residual norm (relative to the right-hand side).
        preconditioner: The preconditioner built for this shift (to reuse).
    """

    def __init__(self, n_iter: Any, residual: Any, preconditioner: Any = None):
        self.n_iter = n_iter
        self.residual = residual
        self.preconditioner = preconditioner


def _krylov_closure(
    system: Any, preconditioner: Any, tol: Any, krylov: str, max_iter: int
):
    apply = (
        preconditioner.build() if hasattr(preconditioner, "build") else preconditioner
    )
    b = system.rhs
    norm = scimba.xp.linalg.norm(b)
    x, n_iter, residual = linear_solve(krylov, system, b, tol * norm, apply, max_iter)
    return system.finish(x), n_iter, residual / norm


_krylov = scimba.jit(_krylov_closure, static_argnames=("krylov", "max_iter"))


def solve_shifted(
    problem: Callable,
    shift: Any,
    preconditioner: Callable,
    eps: float = 0.0,
    krylov: str | None = None,
    tol: float = 1e-8,
    max_iter: int = 500,
    built: Any = None,
) -> tuple:
    """Solve ``(A + shift M) u = f`` with a preconditioner built at ``shift + i eps``.

    Args:
        problem: ``sigma -> scheme | ShiftedSystem`` (see the module docstring).
        shift: ``sigma`` of the solved operator (``-omega^2``).
        preconditioner: ``(problem, sigma_pc) -> preconditioner``.
        eps: Imaginary shift of the preconditioner (``sigma_pc = shift + i eps``).
        krylov: A method of :func:`~.krylov.linear_solve`; ``None``: MINRES
            when the factory is ``positive`` and the system real
            (:class:`ShiftedSystem`), BiCGSTAB otherwise.
        tol: Relative tolerance.
        max_iter: Iteration cap.
        built: A preconditioner already built (``report.preconditioner`` of an
            earlier solve), reused as is.

    Returns:
        ``(dofs, ShiftedReport)``: the flat solution DOFs (scheme ordering).
    """
    system = _as_system(problem(shift))
    sigma_pc = shift if eps == 0.0 else complex(shift) + 1j * eps
    pc = preconditioner(problem, sigma_pc) if built is None else built
    if krylov is None:
        real = system.mass is not None or system.lifting is not None
        positive = getattr(preconditioner, "positive", False)
        krylov = "minres" if positive and real else "bicgstab"
    solve = _krylov if _is_pytree_value(pc) else _krylov_closure
    x, n_iter, residual = solve(system, pc, tol, krylov, max_iter)
    return x, ShiftedReport(n_iter, residual, pc)


def _is_pytree_value(obj: Any) -> bool:
    return isinstance(obj, ScimbaPytree)


__all__ = [
    "Lifting",
    "ShiftedReport",
    "ShiftedSystem",
    "multigrid_factory",
    "operator_diagonal",
    "pencil",
    "positive_part",
    "solve_shifted",
    "spline_asp_factory",
    "system_of",
]
