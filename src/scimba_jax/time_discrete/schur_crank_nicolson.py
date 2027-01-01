"""Crank-Nicolson for a linear coupled system, reduced to one unknown.

The system has one unknown with a mass, ``u``, and unknowns ``w_i`` whose
equations carry no mass to invert (they are exact: a strong derivative, a local
projection), possibly with a dissipation ``D_i``:

    M u' = sum_i F_i w_i,        w_i' = K_i u - D_i w_i.

With ``delta = dt / 2`` and ``X_i = (I + delta D_i)^-1`` (the identity without
dissipation) the ``w_i`` are eliminated exactly:

    S u+ = M u + delta sum_i F_i X_i (delta K_i u + 2 w_i),
    S = M - delta^2 sum_i F_i X_i K_i,
    w_i+ = X_i (2 w_i + delta K_i (u+ + u)) - w_i.

Without dissipation this is ``S u+ = (2 M - S) u + 2 delta sum_i F_i w_i`` and
``w_i+ = w_i + delta K_i (u+ + u)``, ``S`` sparse.

When ``F_i = -K_i^T M_i`` (``M_i`` the mass of ``w_i``), ``S`` is symmetric positive
definite and the energy ``(u, M u) + sum_i (w_i, M_i w_i)`` changes over a step by
``-2 dt sum_i (m_i, M_i D_i m_i)``, ``m_i`` the midpoint value of ``w_i``, to the
tolerance of the solves (zero without dissipation).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.mode_operator import LinearMap
from scimba_jax.linear_approximation.solvers.krylov import linear_solve
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class FactoredDissipation(LinearMap):
    """``D = G A^-1 H``, ``A`` symmetric positive definite, and ``(I + delta D)^-1``.

    The shifted inverse is applied through the inner operator ``A + delta H G``
    (Woodbury), with no inverse of ``A``:

        (I + delta D)^-1 r = r - delta G y,    (A + delta H G) y = H r.

    It is the mixed system ``A y = H w``, ``w + delta G y = r`` with ``w``
    eliminated. ``y`` is solved by a Krylov method, preconditioned by
    ``preconditioner`` (built for the ``delta`` of the stepper, one per mode:
    :meth:`with_preconditioner`).

    Args:
        left: ``G``.
        inner: ``A``.
        right: ``H``.
        free: ``(n,)``, 1 on the free unknowns of ``y``, 0 on those held at zero
            (applied to ``H r`` and to the inner operator); ``None``: all free.
        preconditioner: A pytree ``r -> e`` for the inner operator, or ``None``.
        mass_preconditioner: A map per mode (``LinearMap``, e.g.
            ``DiagonalInverse`` of ``A``) preconditioning the Krylov solve of ``A`` in
            :meth:`apply` (``None``: none). A map, not a pytree ``r -> e``:
            :meth:`apply` may run on every mode under ``vmap``.
        solver: The Krylov method of the inner solves (``"lax"``: CG).
        rtol: Their relative tolerance.
        max_iter: Their most iterations.
    """

    def __init__(
        self,
        left: Any,
        inner: Any,
        right: Any,
        free: Any = None,
        preconditioner: Any = None,
        mass_preconditioner: Any = None,
        solver: str = "lax",
        rtol: float = 1e-10,
        max_iter: int = 500,
    ):
        self.left, self.inner, self.right = left, inner, right
        self.free = None if free is None else scimba.xp.asarray(free)
        self.preconditioner = preconditioner
        self.mass_preconditioner = mass_preconditioner
        self.solver, self.rtol, self.max_iter = solver, float(rtol), int(max_iter)
        self.shape = (left.shape[0], right.shape[1])

    def with_preconditioner(self, preconditioner: Any) -> "FactoredDissipation":
        """The same dissipation with another inner preconditioner.

        Args:
            preconditioner: A pytree ``r -> e`` for ``A + delta H G``, or ``None``.

        Returns:
            The copy.
        """
        return FactoredDissipation(
            self.left, self.inner, self.right, self.free, preconditioner,
            self.mass_preconditioner, self.solver, self.rtol, self.max_iter,
        )  # fmt: skip

    def shifted(self, delta: Any) -> LinearMap:
        """``A + delta H G``, held on the unknowns of ``free``.

        Args:
            delta: The shift.

        Returns:
            The map per mode (its ``matrix`` is what a preconditioner reads).
        """
        out = self.inner + delta * (self.right @ self.left)
        return out if self.free is None else out.held(self.free)

    def _solve(self, operator: Any, mode: Any, b: Any, preconditioner: Any) -> tuple:
        if self.free is not None:
            b = self.free * b
        norm = scimba.xp.linalg.norm(b)
        y, n_iter, residual = linear_solve(
            self.solver,
            lambda v: operator.apply(mode, v),
            b,
            self.rtol * norm,
            preconditioner,
            self.max_iter,
        )
        return y, n_iter, residual / scimba.xp.where(norm > 0.0, norm, 1.0)

    def apply(self, mode: Any, w: Any) -> Any:
        """``D w = G A^-1 H w``.

        Args:
            mode: Index of the mode.
            w: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        return self.left.apply(mode, self._inner_solve(mode, self.right.apply(mode, w)))

    def transpose(self, mode: Any, y: Any) -> Any:
        """``D^T y = H^T A^-1 G^T y``.

        Args:
            mode: Index of the mode.
            y: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        return self.right.transpose(
            mode, self._inner_solve(mode, self.left.transpose(mode, y))
        )

    def matrix(self, mode: int) -> Any:
        """Not available: ``D`` holds ``A^-1``.

        Args:
            mode: Index of the mode.

        Returns:
            Nothing.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("D holds A^-1: applied, not assembled.")

    def lumped_matrix(self, mode: int) -> Any:
        """``G diag(A)^-1 H`` of a mode: ``D`` with ``A`` replaced by its diagonal.

        A sparse stand-in for a preconditioner (the operator keeps ``A`` exact). The
        diagonal, not the row sums: the row sums of a mass of high-order or
        vector-valued elements can vanish or change sign (measured on ``H(curl)`` of
        degree 1: a coupled matrix of condition 3e8).

        Args:
            mode: Index of the mode.

        Returns:
            The ``scipy`` matrix.
        """
        inner = self.inner.matrix(mode)
        scale = 1.0 / np.asarray(inner.diagonal()).reshape(-1)
        if self.free is not None:
            scale = scale * np.asarray(self.free)
        lumped = scipy.sparse.diags(scale)
        return (self.left.matrix(mode) @ lumped @ self.right.matrix(mode)).tocsr()

    def _inner_solve(self, mode: Any, b: Any) -> Any:
        operator = self.inner if self.free is None else self.inner.held(self.free)
        pc = self.mass_preconditioner
        y, _, _ = self._solve(
            operator, mode, b, None if pc is None else (lambda r: pc.apply(mode, r))
        )
        return y

    def solve_shifted(self, mode: Any, r: Any, delta: Any) -> tuple:
        """``(I + delta D)^-1 r`` and the report of its inner solve.

        Args:
            mode: Index of the mode.
            r: ``(n,)``.
            delta: The shift.

        Returns:
            ``(w, iterations, residual)``, the residual relative to ``|H r|``.
        """
        operator = self.shifted(delta)
        y, n_iter, residual = self._solve(
            operator, mode, self.right.apply(mode, r), self.preconditioner
        )
        return r - delta * self.left.apply(mode, y), n_iter, residual

    def shifted_inverse(self, mode: Any, r: Any, delta: Any) -> Any:
        """``(I + delta D)^-1 r``.

        Args:
            mode: Index of the mode.
            r: ``(n,)``.
            delta: The shift.

        Returns:
            ``(n,)``.
        """
        return self.solve_shifted(mode, r, delta)[0]


class SchurCrankNicolson(ScimbaPytree):
    """The reduced operator, its right-hand side and the recovery of the rest.

    The operators are :class:`~scimba_jax.linear_approximation.basis.mode_operator.
    LinearMap` objects, kept factored; ``dt`` is a leaf (a new step recompiles
    nothing).

    Args:
        mass: ``M``.
        rates: The ``K_i``.
        forces: The ``F_i``, ``None`` for an unknown without feedback (it is
            carried along).
        dt: The time step.
        free: ``(n,)``, 1 on the free unknowns of ``u``, 0 on the ones held at
            zero; ``None``: all free.
        dissipations: The ``D_i`` (:class:`FactoredDissipation`, or any object
            with ``apply`` and ``shifted_inverse``), ``None`` for none. ``S`` is
            then applied, not assembled (:attr:`operator` has no ``matrix``), and
            :attr:`ideal_operator` is the sparse ``S`` without them.

    Raises:
        ValueError: When ``dissipations`` and ``rates`` differ in length.
    """

    def __init__(
        self,
        mass: Any,
        rates: list,
        forces: list,
        dt: Any,
        free: Any = None,
        dissipations: Any = None,
    ):
        self.mass, self.rates, self.forces = mass, list(rates), list(forces)
        self.dt = scimba.xp.asarray(dt, dtype=float)
        self.free = None if free is None else scimba.xp.asarray(free)
        if dissipations is None or all(d is None for d in dissipations):
            self.dissipations = None
        else:
            if len(dissipations) != len(self.rates):
                raise ValueError(
                    f"{len(dissipations)} dissipations for {len(self.rates)} rates."
                )
            self.dissipations = list(dissipations)

    @property
    def dissipative(self) -> bool:
        """Whether one of the eliminated unknowns has a dissipation."""
        return self.dissipations is not None

    def _dissipations(self) -> list:
        return self.dissipations or [None] * len(self.rates)

    def at(self, dt: Any) -> "SchurCrankNicolson":
        """The same system with another step.

        Args:
            dt: The time step.

        Returns:
            The new stepper.
        """
        return SchurCrankNicolson(
            self.mass, self.rates, self.forces, dt, self.free, self.dissipations
        )

    def with_inner(self, preconditioners: list) -> "SchurCrankNicolson":
        """The same system, the dissipations' inner solves preconditioned.

        Args:
            preconditioners: One per eliminated unknown (``None`` for none); an
                entry is given to the dissipation's ``with_preconditioner``.

        Returns:
            The new stepper (itself without dissipation).
        """
        if not self.dissipative:
            return self
        dissipations = [
            d if d is None or pc is None else d.with_preconditioner(pc)
            for d, pc in zip(self.dissipations, preconditioners)
        ]
        return SchurCrankNicolson(
            self.mass, self.rates, self.forces, self.dt, self.free, dissipations
        )

    @property
    def schur(self) -> Any:
        """``S`` without dissipation and without the essential conditions."""
        scale = -0.25 * self.dt**2
        out = self.mass
        for rate, force in zip(self.rates, self.forces):
            if force is not None:
                out = out + scale * (force @ rate)
        return out

    @property
    def ideal_operator(self) -> Any:
        """``S`` without dissipation, with the held unknowns (sparse, assembled)."""
        return self.schur if self.free is None else self.schur.held(self.free)

    @property
    def operator(self) -> Any:
        """``S`` with the held unknowns (the operator of the solve)."""
        if not self.dissipative:
            return self.ideal_operator
        out = _DissipativeSchur(self)
        return out if self.free is None else out.held(self.free)

    def rhs(self, mode: Any, u: Any, ws: list) -> Any:
        """The right-hand side of the step.

        Args:
            mode: Index of the mode.
            u: The current ``u``.
            ws: The current ``w_i``.

        Returns:
            ``M u + delta sum_i F_i X_i (delta K_i u + 2 w_i)``, zero on the held
            unknowns.
        """
        if not self.dissipative:
            out = 2.0 * self.mass.apply(mode, u) - self.schur.apply(mode, u)
            for force, w in zip(self.forces, ws):
                if force is not None:
                    out = out + self.dt * force.apply(mode, w)
            return out if self.free is None else self.free * out
        delta = 0.5 * self.dt
        out = self.mass.apply(mode, u)
        for rate, force, d, w in zip(self.rates, self.forces, self.dissipations, ws):
            if force is None:
                continue
            source = delta * rate.apply(mode, u) + 2.0 * w
            if d is not None:
                source = d.shifted_inverse(mode, source, delta)
            out = out + delta * force.apply(mode, source)
        return out if self.free is None else self.free * out

    def finish(self, mode: Any, u: Any, new: Any, ws: list) -> list:
        """The other unknowns after the solve.

        Args:
            mode: Index of the mode.
            u: The ``u`` of the start of the step.
            new: The solution of the reduced system.
            ws: The ``w_i`` of the start of the step.

        Returns:
            The new ``w_i``.
        """
        total = 0.5 * self.dt * (u + new)
        if not self.dissipative:
            return [w + k.apply(mode, total) for w, k in zip(ws, self.rates)]
        delta = 0.5 * self.dt
        out = []
        for w, k, d in zip(ws, self.rates, self.dissipations):
            if d is None:
                out.append(w + k.apply(mode, total))
            else:
                source = 2.0 * w + k.apply(mode, total)
                out.append(d.shifted_inverse(mode, source, delta) - w)
        return out

    def dissipated(self, mode: Any, masses: list, old: list, new: list) -> Any:
        """``2 dt sum_i (m_i, M_i D_i m_i)``, ``m_i`` the midpoint of ``w_i``.

        The energy ``(u, M u) + sum_i (w_i, M_i w_i)`` loses this over the step when
        ``F_i = -K_i^T M_i``.

        Args:
            mode: Index of the mode.
            masses: The ``M_i`` (``None`` where there is no dissipation).
            old: The ``w_i`` of the start of the step.
            new: The ``w_i`` of the end.

        Returns:
            The scalar.
        """
        out = scimba.xp.zeros(())
        for d, m, a, b in zip(self._dissipations(), masses, old, new):
            if d is not None:
                middle = 0.5 * (a + b)
                out = out + middle @ m.apply(mode, d.apply(mode, middle))
        return 2.0 * self.dt * out


def coupled_matrix(
    stepper: SchurCrankNicolson, mode: int, index: int, mass: Any
) -> Any:
    """The step's system on ``(u, w_i)`` before the elimination of ``w_i`` (sparse).

    ``[[S_i, -delta F_i], [-delta W K_i, W (I + delta D_i)]]``, ``S_i`` the reduced
    operator without the term of ``w_i``, ``W`` the mass of ``w_i`` (the second
    row multiplied by it), ``D_i`` with its inner operator replaced by its diagonal
    (:meth:`FactoredDissipation.lumped_matrix`). Its Schur complement on ``u`` is
    ``S`` with ``D_i``'s ``A`` diagonal: a sparse matrix whose inverse's leading part
    preconditions the exact ``S`` (``LeadingPart``), robust in ``delta D``.

    Args:
        stepper: The stepper.
        mode: Index of the mode.
        index: The eliminated unknown kept.
        mass: ``W``, a map per mode (``LinearMap``).

    Returns:
        The ``scipy`` matrix, the held unknowns of ``u`` as identity rows.
    """
    delta = 0.5 * float(stepper.dt)
    a = stepper.mass.matrix(mode)
    for j, (rate, force) in enumerate(zip(stepper.rates, stepper.forces)):
        if force is not None and j != index:
            a = a - delta**2 * (force.matrix(mode) @ rate.matrix(mode))
    force = stepper.forces[index].matrix(mode)
    rate = stepper.rates[index].matrix(mode)
    w = mass.matrix(mode)
    dissipation = (stepper.dissipations or [None] * len(stepper.rates))[index]
    block = w
    if dissipation is not None:
        block = w + delta * (w @ dissipation.lumped_matrix(mode))
    if stepper.free is not None:
        free = np.asarray(stepper.free)
        keep = scipy.sparse.diags(free)
        a = keep @ a @ keep + scipy.sparse.diags(1.0 - free)
        force, rate = keep @ force, rate @ keep
    return scipy.sparse.bmat(
        [[a, -delta * force], [-delta * (w @ rate), block]], format="csr"
    )


class _DissipativeSchur(LinearMap):
    """``S = M - delta^2 sum_i F_i X_i K_i``, applied with the inner solves."""

    def __init__(self, stepper: SchurCrankNicolson):
        self.stepper = stepper
        self.shape = stepper.mass.shape

    def apply(self, mode: Any, x: Any) -> Any:
        stepper = self.stepper
        delta = 0.5 * stepper.dt
        out = stepper.mass.apply(mode, x)
        for rate, force, d in zip(stepper.rates, stepper.forces, stepper.dissipations):
            if force is None:
                continue
            y = rate.apply(mode, x)
            if d is not None:
                y = d.shifted_inverse(mode, y, delta)
            out = out - delta**2 * force.apply(mode, y)
        return out

    def transpose(self, mode: Any, y: Any) -> Any:
        raise NotImplementedError("The dissipative S is applied, not transposed.")

    def matrix(self, mode: int) -> Any:
        raise NotImplementedError(
            "The dissipative S is applied, not assembled: precondition with the "
            "matrix of `ideal_operator`."
        )


@scimba.jit
def inner_report(dissipation: Any, mode: Any, r: Any, delta: Any) -> tuple:
    """The iterations and the residual of one shifted inner solve.

    Args:
        dissipation: A :class:`FactoredDissipation`.
        mode: Index of the mode.
        r: The right-hand side.
        delta: The shift.

    Returns:
        ``(iterations, residual)``.
    """
    _, n_iter, residual = dissipation.solve_shifted(mode, r, delta)
    return n_iter, residual


def cayley_eigenvalues(
    stepper: SchurCrankNicolson,
    mode: int,
    solve: Any,
    k: int = 4,
    tol: float = 1e-8,
    start: Any = None,
) -> tuple:
    """The eigenvalues of the continuous operator by Arnoldi on one step (Cayley).

    One Crank-Nicolson step is ``x+ = (I - delta L)^-1 (I + delta L) x`` for the
    operator ``L`` of the system (``u`` and every ``w_i``): an eigenvalue ``lambda`` of
    ``L`` is ``g = (1 + delta lambda) / (1 - delta lambda)`` of the step, and the
    largest ``|g|`` are the ``lambda`` nearest ``1 / delta`` in the right half-plane, a
    growth rate ``gamma`` dominating when ``delta gamma`` is about 1. ARPACK's
    implicitly restarted Arnoldi on the step map, then
    ``lambda = (g - 1) / (delta (g + 1))``.

    Args:
        stepper: The stepper (its ``dt`` sets the shift ``1 / delta``).
        mode: Index of the mode.
        solve: ``rhs -> u+``, the solve of the reduced system of that mode (a
            Krylov solve to a tight tolerance: the step must be linear).
        k: Eigenvalues wanted.
        tol: ARPACK's relative tolerance.
        start: A start vector (``u`` and the ``w_i`` end to end), or None.

    Returns:
        ``(lambda, g, vectors)``, sorted by decreasing ``|g|``; ``vectors`` the
        eigenvectors of the step, ``(n, k)``.
    """
    import scipy.sparse.linalg

    sizes = [int(stepper.mass.shape[0])] + [int(r.shape[0]) for r in stepper.rates]
    cuts = np.cumsum(sizes)[:-1]
    index = scimba.xp.asarray(mode)

    def step(x: Any) -> Any:
        parts = [scimba.xp.asarray(p) for p in np.split(np.asarray(x).real, cuts)]
        u, ws = parts[0], parts[1:]
        new = solve(stepper.rhs(index, u, ws))
        out = [new] + list(stepper.finish(index, u, new, ws))
        return np.concatenate([np.asarray(p) for p in out])

    size = int(sum(sizes))
    operator = scipy.sparse.linalg.LinearOperator((size, size), matvec=step)
    g, vectors = scipy.sparse.linalg.eigs(operator, k=k, which="LM", tol=tol, v0=start)
    order = np.argsort(-np.abs(g))
    g, vectors = g[order], vectors[:, order]
    delta = 0.5 * float(stepper.dt)
    return (g - 1.0) / (delta * (g + 1.0)), g, vectors
