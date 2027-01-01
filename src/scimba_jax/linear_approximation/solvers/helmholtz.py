"""Complex shifted-Laplacian (CSL) preconditioner for Helmholtz, in one call.

BiCGSTAB on ``Δu + k^2 u = f`` (``HelmholtzWeakForm``, ``κ = k^2``),
preconditioned by one two-level V-cycle on the same form with ``κ_im = ε``:
the operator ``Δ + k^2 + i ε``, ``ε = 2 k``. Oosterlee, Vuik, Mulder and
Plessix write the shifted Laplacian ``M = -Δ - (k^2 + i ε)``, for the
problem written ``-Δu - k^2 u = -f``: the same operators times ``-1`` on both
sides, so ``M^-1 A`` and the iteration are the same.

Callables (``kappa``, ``kappa_im``, the shift, the source ``f`` of the weak
form) receive ONE point ``x`` of shape ``(dim,)``: the library vmaps them over
the quadrature points. ``f`` returns ``[f_re, f_im]``; ``kappa`` and the shift
return a scalar.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.utils.scimba_pytree import KeyEquality


class WithShift:
    """``solved scheme -> the same problem shifted``: ``kappa_im = shift``.

    The ``operator_of`` of the CSL multigrid (:class:`~.multigrid.MG`): in a
    batch of solves (``per_solve``), each member's cycle is set up on the
    shifted operator of its own medium. The model must hold one weak form
    with a ``kappa_im`` (``HelmholtzWeakForm``); boundary conditions are
    kept. Equal by value.

    Args:
        shift: ``ε``, a float or ``x -> float``.
    """

    def __init__(self, shift: float | Callable):
        self.shift = shift

    def __call__(self, scheme: Any) -> Any:
        """The shifted copy of ``scheme`` (traceable: only a field changes).

        Args:
            scheme: The solved scheme.

        Returns:
            Its copy with ``kappa_im = shift``.

        Raises:
            ValueError: If the weak form has no ``kappa_im``.
        """
        # Local: schur.py imports the schemes, which import this package.
        from scimba_jax.linear_approximation.solvers.schur import (
            with_weak_form_field,
        )

        forms = scheme.pde.weak_forms
        form = next(iter(forms.values()))
        if len(forms) != 1 or not hasattr(form, "kappa_im"):
            raise ValueError(
                "WithShift shifts a model of one weak form with a kappa_im "
                "(HelmholtzWeakForm); give MG(..., operator_of=f) your own map "
                "from the solved scheme to the shifted one."
            )
        return with_weak_form_field(scheme, "kappa_im", self.shift)

    def __eq__(self, other: object) -> bool:
        """Equal when the shift is."""
        return isinstance(other, WithShift) and _same(self.shift, other.shift)

    def __hash__(self) -> int:
        """Consistent with :meth:`__eq__`."""
        return hash(
            (WithShift, self.shift if callable(self.shift) else float(self.shift))
        )


def _same(a: Any, b: Any) -> bool:
    if callable(a) or callable(b):
        return a is b or a == b
    return float(a) == float(b)


def shifted_laplacian_preconditioner(
    scheme_factory: Callable[[Any, Any], Any],
    n_cells: Any,
    shift: float | Callable,
    n_levels: int = 2,
    omega: float = 0.5,
    nu: tuple[int, int] = (1, 1),
    cycle: str = "V",
    smoother: Any = None,
    precision: str | None = None,
    operator_of: Callable | None = None,
    hierarchy_builder: Callable = build_hierarchy_structured,
    coarse: str = "auto",
    **hierarchy_kwargs: Any,
) -> MG:
    """The multigrid cycle on the shifted operator, as a preconditioner.

    Args:
        scheme_factory: ``(n_cells, shift) -> Galerkin``, the problem with
            ``kappa_im = shift`` in its Helmholtz weak form (0 for the real one).
        n_cells: Cell counts of the finest level, ``(n, n)``.
        shift: ``ε``, a float or ``x -> float`` (``2 k`` or ``2 k(x)``).
        n_levels: Levels of the hierarchy.
        omega: Damping of the point-Jacobi smoother.
        nu: ``(pre, post)`` sweeps.
        cycle: ``"V"`` or ``"W"``.
        smoother: The smoother (None: point Jacobi damped by ``omega``).
        precision: ``"float32"`` runs the cycle in single precision (see
            :class:`~.multigrid.MG`).
        operator_of: ``solved scheme -> shifted scheme``, the setup of each
            solve under ``per_solve`` (a batch over media); :class:`WithShift`
            of ``shift`` by default.
        hierarchy_builder: ``(shifted, n_cells_finest=, n_levels=, **kw) ->
            Hierarchy``; :func:`build_hierarchy_structured` by default.
        coarse: The coarsest level's solve, :class:`~.multigrid.MG`'s
            ``coarse``: ``"auto"`` (dense LU on a small coarse level, sparse
            LU above 2048 DOFs where scimba-native runs, an error beyond
            ~2 GB of dense LU otherwise), ``"lu"``, ``"sparse"``...
        **hierarchy_kwargs: Passed to ``hierarchy_builder``.

    Returns:
        The :class:`~scimba_jax.linear_approximation.solvers.multigrid.MG`.
    """

    def shifted(cells: Any) -> Any:
        return scheme_factory(cells, shift)

    hierarchy = hierarchy_builder(
        shifted, n_cells_finest=n_cells, n_levels=n_levels, **hierarchy_kwargs
    )
    # own_operator: the cycle smooths the shifted operator, not the Krylov's one.
    return MG(
        hierarchy,
        DampedJacobiSmoother(omega) if smoother is None else smoother,
        nu_pre=nu[0],
        nu_post=nu[1],
        cycle=cycle,
        own_operator=True,
        precision=precision,
        operator_of=WithShift(shift) if operator_of is None else operator_of,
        coarse=coarse,
    )


def shifted_laplacian_solver(
    scheme_factory: Callable[[Any, Any], Any],
    n_cells: Any,
    shift: float | Callable,
    tol: float = 1e-8,
    max_iter: int = 200,
    krylov: str = "bicgstab",
    **preconditioner_kwargs: Any,
) -> LinearKrylov:
    """The preconditioned Krylov solver, for ``Galerkin.solve(scheme, solver=...)``.

    Args:
        scheme_factory: See :func:`shifted_laplacian_preconditioner`.
        n_cells: Cell counts of the finest level.
        shift: ``ε``, a float or ``x -> float``.
        tol: Krylov tolerance.
        max_iter: Cap on the Krylov iterations.
        krylov: ``"bicgstab"`` (the default) or ``"gmres"``.
        **preconditioner_kwargs: Passed to :func:`shifted_laplacian_preconditioner`.

    Returns:
        A :class:`~scimba_jax.linear_approximation.solvers.newton.LinearKrylov`
        holding the multigrid as ``preconditioner``.
    """
    mg = shifted_laplacian_preconditioner(
        scheme_factory, n_cells, shift, **preconditioner_kwargs
    )
    # The Helmholtz form is complex symmetric: the adjoint is a forward solve.
    return LinearKrylov(
        tol=tol,
        cg_solver=krylov,
        preconditioner=mg,
        max_iter_linear=max_iter,
        adjoint="complex_symmetric",
    )


class csl_multigrid:  # noqa: N801 (a factory, used like a function)
    """The CSL cycle as a factory of :func:`~.shifted.solve_shifted`.

    ``(problem, sigma_pc) -> MG``: the multigrid of
    :func:`shifted_laplacian_preconditioner` on the Helmholtz form at
    ``sigma_pc``. The contract ``A + sigma M``, ``A = -Laplacian``, reads
    ``kappa = -Re sigma`` in ``HelmholtzWeakForm`` (``Laplacian + kappa +
    i kappa_im``); ``scheme_factory(n_cells, kappa_im)`` receives
    ``kappa_im = |Im sigma_pc|``, the CSL damping of
    :func:`shifted_laplacian_solver` (``2 k``), with the sign of the outgoing
    condition whichever sign the caller gives ``eps``.

    Args:
        scheme_factory: ``(n_cells, kappa_im) -> Galerkin`` (the real part of
            the shift is the factory's own ``kappa``).
        n_cells: Cell counts of the finest level.
        **kwargs: Passed to :func:`shifted_laplacian_preconditioner`
            (``smoother``, ``hierarchy_builder``, ``n_levels``...).
    """

    positive = False

    def __init__(self, scheme_factory: Callable, n_cells: Any, **kwargs: Any):
        self.scheme_factory = scheme_factory
        self.n_cells = n_cells
        self.kwargs = kwargs

    def __call__(self, problem: Any, sigma: Any) -> MG:
        """The cycle at ``sigma`` (its imaginary part is the CSL shift)."""
        shift = abs(float(complex(sigma).imag))
        return shifted_laplacian_preconditioner(
            self.scheme_factory, self.n_cells, shift, **self.kwargs
        )


class RelinearisedShiftedLaplacian(KeyEquality):
    """The CSL multigrid, relinearised for a new medium and frequency.

    The template ``(multigrid, shifted scheme)`` is passed as an argument; the
    object holds only the physics and is compared by it.

    Args:
        make_shifted_model: ``(medium, omega) -> physical model`` of the shifted
            problem, a stable, module-level callable.
    """

    def __init__(self, make_shifted_model: Callable):
        self.make_shifted_model = make_shifted_model

    def __call__(self, template: tuple, medium: Any, omega: Any) -> MG:
        """The multigrid at ``(medium, omega)``."""
        multigrid, shifted = template
        scheme = copy.copy(shifted)
        scheme.pde = self.make_shifted_model(medium, omega)
        return multigrid.relinearise(
            scimba.xp.zeros(scimba.xp.size(scheme._initial_dofs())), scheme=scheme
        )

    def _eq_key(self) -> Any:
        """What equality compares."""
        return self.make_shifted_model


class RefreshedShiftedLaplacian(RelinearisedShiftedLaplacian):
    """The CSL multigrid refreshed for a new medium and frequency, structure kept.

    :meth:`prepare` sets the cycle up once on the host at a medium (its
    smoothers' factors in the layout chosen there: a banded LU of long line
    patches, never available under a trace), and reads its refresh plan; a
    call then refreshes the values only (:meth:`MG.refreshed`: one compiled
    program, the plan's layout kept). :class:`RelinearisedShiftedLaplacian`
    sets the whole cycle up again inside the trace, where a Schwarz smoother
    stores dense inverses of its patches (``w^2`` each: cubic in the mesh
    size for line patches, NOTES).

    Args:
        make_shifted_model: ``(medium, omega) -> physical model`` of the shifted
            problem, a stable, module-level callable.
    """

    def prepare(self, template: tuple, medium: Any, omega: Any) -> tuple:
        """The refresh template: the cycle at ``(medium, omega)`` and its plan.

        Concrete (outside any trace); the media refreshed later must have
        the structure of ``medium`` (the same leaves).

        Args:
            template: ``(multigrid, shifted scheme)``.
            medium: A medium of the structure the refreshes will see.
            omega: A frequency.

        Returns:
            ``(multigrid, plan, shifted scheme)``.
        """
        multigrid, shifted = template
        # an array, as the refreshes see it (a float has no leaf)
        omega = scimba.xp.asarray(omega, dtype=float)
        mg = RelinearisedShiftedLaplacian.__call__(self, template, medium, omega)
        return mg, mg.refresh_plan(), shifted

    def __call__(self, template: tuple, medium: Any, omega: Any) -> MG:
        """The multigrid at ``(medium, omega)``, refreshed on the prepared plan."""
        multigrid, plan, shifted = template
        scheme = copy.copy(shifted)
        scheme.pde = self.make_shifted_model(medium, omega)
        return multigrid.refreshed(plan, scheme=scheme)


__all__ = [
    "RefreshedShiftedLaplacian",
    "RelinearisedShiftedLaplacian",
    "csl_multigrid",
    "WithShift",
    "shifted_laplacian_preconditioner",
    "shifted_laplacian_solver",
]
