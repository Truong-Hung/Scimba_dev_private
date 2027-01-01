"""The reduced model of a linear parametric problem (cases 1 and 2 of the plan).

``R_mu(u) = A(mu) u + r(mu)`` with ``A(mu)`` assembled from the pointwise
tangent ``D(mu)`` and ``r(mu)`` from the flux at the zero DOFs ``N_0(mu)``
(the lifting inside). The reduced Galerkin system ``Phi^T A Phi a + Phi^T r
= 0`` is made independent of ``N`` by a hyper-reduction, an input of
:meth:`LinearROM.build` (``hyperreduction/base.py``):

- ``None``: the exact affine decomposition (refused when ``detect`` does not
  find the problem affine in ``mu``);
- :class:`~scimba_jax.rom.hyperreduction.operator_eim.OperatorEIM`: the
  interpolation of ``D`` and ``N_0`` kind by kind, the terms
  ``A_q^r = Phi^T A(Xi_q) Phi``, ``b_l^r = Phi^T r(Z_l)`` assembled once and
  the coefficients read at the magic points online (the default for a
  problem that is not affine);
- :class:`~scimba_jax.rom.hyperreduction.quadrature.EmpiricalQuadrature`: a
  weighted subset of the cells and faces (ECSW), evaluated online.

Projections: ``"galerkin"`` (test space ``Phi``) and ``"lspg"``
(``min_a ||R(Phi a)||_{X^{-1}}``, ``X`` the L2 mass by default or any
:class:`~scimba_jax.rom.inner_product.InnerProduct`; normal equations
summed from offline Gram tensors, operator interpolation only).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.base import solve_with_implicit_diff
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.hyperreduction.base import HyperReduction, TrainingData
from scimba_jax.rom.hyperreduction.operator_eim import OperatorEIM, l2_product
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.manifold.base import resolve_manifold
from scimba_jax.rom.problem import first_item, pointwise_batch
from scimba_jax.rom.residual_metric import resolve_residual_metric
from scimba_jax.rom.snapshots import _item
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = ["PROJECTIONS", "LinearROM", "l2_product"]

#: The projections a :class:`LinearROM` offers.
PROJECTIONS = ("galerkin", "lspg")

#: ``hyper_reduction`` default: exact when ``detect`` finds the problem
#: affine in ``mu``, an :class:`OperatorEIM` otherwise.
AUTO = "auto"


@scimba.jit
def _liftings(problem: Any, mus: Any) -> Any:
    return scimba.vmap(problem.lifting)(mus)


@scimba.jit
def _free(problem: Any, mu: Any) -> Any:
    return problem.free(mu)


def _hyper_reduction(choice: Any, structure: Any) -> HyperReduction:
    """The hyper-reduction object of a ``build`` argument."""
    if isinstance(choice, str) and choice == AUTO:
        return OperatorEIM(exact=True) if structure.affine else OperatorEIM()
    if choice is None:
        return OperatorEIM(exact=True)
    if not isinstance(choice, HyperReduction):
        raise TypeError(
            f"hyper_reduction={choice!r}: give None, an OperatorEIM, an "
            "EmpiricalQuadrature or another HyperReduction"
        )
    return choice


class LinearROM(ScimbaPytree):
    """A reduced model of a linear parametric problem, solved like a scheme.

    Build it with :meth:`build`. API parallel to a Galerkin scheme:
    :meth:`solve` (a :class:`~scimba_jax.rom.field.ReducedField`),
    :meth:`solve_pure` (coefficients and report, differentiable),
    :meth:`solve_batch` (vmapped), :meth:`residual`, :meth:`jacobian`,
    :meth:`field`. Every value is a child: new parameters, new reduced terms
    or weights, or a new basis of the same sizes reuse the compiled program.

    Args:
        problem: The ``ParametricProblem``.
        basis: The reduced basis (one block or structured).
        hyper_reduction: A fitted ``HyperReduction``.
        projection: ``"galerkin"`` or ``"lspg"``.
        lifting: ``(N,)``, the lifting when it does not move with ``mu``;
            None for a parametric one (computed by the problem).

    Raises:
        ValueError: On an unknown projection.
    """

    def __init__(
        self,
        problem: Any,
        basis: Any,
        hyper_reduction: HyperReduction,
        projection: str = "galerkin",
        lifting: Any = None,
    ):
        if projection not in PROJECTIONS:
            raise ValueError(f"projection={projection!r}: pick one of {PROJECTIONS}")
        self.problem = problem
        self.basis = basis
        self.hyper_reduction = hyper_reduction
        self.projection = projection
        self.lifting_vector = lifting

    # ------------------------------------------------------------------
    # Offline
    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        problem: Any,
        basis: Any,
        mus: Any,
        *,
        hyper_reduction: Any = AUTO,
        projection: str = "galerkin",
        norm: InnerProduct | None = None,
        residual_metric: Any = None,
        residual_norm: bool = False,
        structure: Any = None,
        return_report: bool = False,
        manifold: Any = None,
    ) -> Any:
        """The reduced model from training parameters, no FOM solve (eager).

        Args:
            problem: The ``ParametricProblem`` (linear in ``u``).
            basis: The reduced basis of the homogeneous snapshots (or a
                ``LinearManifold``; None with ``manifold=``).
            mus: Training parameters of the hyper-reduction, stacked.
            hyper_reduction: ``None`` (the exact affine decomposition), an
                unfitted ``HyperReduction`` (``OperatorEIM(m=...)``,
                ``EmpiricalQuadrature(...)``), or ``"auto"`` (exact when the
                problem is affine in ``mu``, ``OperatorEIM()`` otherwise).
            projection: ``"galerkin"`` or ``"lspg"``.
            norm: DEPRECATED alias of ``residual_metric`` (``DeprecationWarning``,
                same behaviour).
            residual_metric: The metric of the residual norm (LSPG and
                :meth:`residual_norm`; the L2 mass of the spaces if None): an
                ``InnerProduct`` (``Y = X^{-1}``) or a
                :class:`~scimba_jax.rom.residual_metric.PreconditionedMetric`
                (``Y = P^T P``), applied offline to the affine terms.
            residual_norm: Keep what the residual norm needs for a Galerkin
                model too.
            structure: A ``ProblemStructure`` (from ``rom.detect.detect``);
                detected on ``mus`` if None.
            return_report: Also return a dict of offline measurements.
            manifold: A ``LinearManifold`` in place of ``basis`` (the shortcut
                ``basis=`` is its basis: the same code path, bitwise).

        Returns:
            The model, or ``(model, report)``.

        Raises:
            NotImplementedError: For a problem that is not linear in ``u``.
            ValueError: On an unknown projection, or a nonlinear manifold (the
                reduced equations are then nonlinear in ``z``: use
                ``NonlinearROM``).

        A basis with zero modes (more modes asked than the numerical rank of
        the snapshots) is refused with a ``ValueError``: the reduced system
        would be singular.
        """
        import time

        from scimba_jax.rom.detect import detect

        norm = resolve_residual_metric(norm, residual_metric)
        basis, manifold = resolve_manifold(basis, manifold)
        if manifold is not None:
            raise ValueError(
                "LinearROM reduces a linear problem on a linear manifold; on "
                f"{type(manifold).__name__} the reduced equations are "
                "nonlinear in z: use NonlinearROM.build(..., manifold=...)"
            )
        start = time.perf_counter()
        problem.prepare(_item(mus, 0))
        batch = pointwise_batch(problem, mus)
        t_data = time.perf_counter() - start
        if structure is None:
            structure = detect(problem, mus, batch=batch)
        if not structure.linear:
            raise NotImplementedError(
                "the problem is not linear in u: LinearROM covers the linear "
                "cases (affine in mu or interpolated); a nonlinear problem "
                "needs the element hyper-reduction (phase B3)"
            )
        if projection not in PROJECTIONS:
            raise ValueError(f"projection={projection!r}: pick one of {PROJECTIONS}")
        hyper = _hyper_reduction(hyper_reduction, structure)
        t_detect = time.perf_counter() - start - t_data
        mu0 = _item(mus, 0)
        template = first_item(batch)
        phi = basis.full_modes()
        _check_no_zero_mode(phi, basis.reduced_mask())
        data = TrainingData(
            problem=problem,
            basis=basis,
            mus=mus,
            structure=structure,
            template=template,
            batch=batch,
            scheme=problem.scheme(mu0),
            phi=phi,
            free=_free(problem, mu0),
            projection=projection,
            norm=norm,
            residual_norm=residual_norm,
        )
        fitted = hyper.fit(data)
        t_fit = time.perf_counter() - start - t_detect - t_data
        liftings = np.asarray(_liftings(problem, mus))
        lifting = None
        if not np.ptp(liftings, axis=0).max() > 0.0:
            lifting = scimba.xp.asarray(liftings[0])
        rom = cls(problem, basis, fitted, projection, lifting)
        if not return_report:
            return rom
        report = {
            "structure": structure,
            **fitted.report(),
            "time_detect": t_detect,
            "time_pointwise": t_data,
            "time_hyper_reduction": t_fit,
            "time_total": time.perf_counter() - start,
        }
        return rom, report

    # ------------------------------------------------------------------
    # Online
    # ------------------------------------------------------------------
    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns.

        Returns:
            ``n``.
        """
        return int(self.basis.n_reduced)

    @property
    def variables(self) -> tuple:
        """The FE/DG spaces the reduced field lives in.

        Returns:
            The basis' spaces.
        """
        return self.basis.spaces

    @property
    def interpolation(self) -> Any:
        """The operator interpolation of an :class:`OperatorEIM` model.

        Returns:
            The ``OperatorInterpolation``.
        """
        return self.hyper_reduction.interpolation

    def coefficients(self, mu: Any) -> tuple:
        """``theta(mu)`` and ``eta(mu)`` of an :class:`OperatorEIM` model.

        Args:
            mu: The parameter.

        Returns:
            ``((J,), (L,))``, the constant parts' 1 first.
        """
        return self.hyper_reduction.coefficients(self.problem, mu)

    def reduced_operator(self, mu: Any) -> tuple:
        """The Galerkin reduced system ``Phi^T A Phi`` and ``Phi^T r``.

        Args:
            mu: The parameter.

        Returns:
            ``((n, n), (n,))``.
        """
        return self.hyper_reduction.linear_system(self.problem, mu)

    def block(self, i: int, j: int, mu: Any) -> scimba.xp.ndarray:
        """``Phi_i^T A_ij Phi_j``: the reduced block of test block ``i``, trial ``j``.

        Args:
            i: Test block (equation space).
            j: Trial block.
            mu: The parameter.

        Returns:
            The block.
        """
        sizes = [b.n_reduced for b in self.basis.blocks]
        starts = np.concatenate([[0], np.cumsum(sizes)])
        a, _ = self.reduced_operator(mu)
        return a[starts[i] : starts[i + 1], starts[j] : starts[j + 1]]

    def system(self, mu: Any) -> tuple:
        """The reduced equations ``K a + f = 0`` of the chosen projection.

        Galerkin: ``K = Phi^T A Phi``, ``f = Phi^T r``. LSPG: the normal
        equations ``K = (A Phi)^T X^{-1} (A Phi)``, ``f = (A Phi)^T X^{-1} r``.

        Args:
            mu: The parameter.

        Returns:
            ``(K, f)``.
        """
        k, f = _system(self.problem, self.hyper_reduction, self.projection, mu)
        return apply_mask(k, f, self.basis.reduced_mask())

    def residual(self, a: scimba.xp.ndarray, mu: Any) -> scimba.xp.ndarray:
        """The reduced residual ``K a + f``.

        Args:
            a: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        k, f = self.system(mu)
        return k @ a + f

    def jacobian(self, a: scimba.xp.ndarray, mu: Any) -> scimba.xp.ndarray:
        """The reduced Jacobian ``K`` (independent of ``a``).

        Args:
            a: ``(n,)`` (unused: the model is linear).
            mu: The parameter.

        Returns:
            ``(n, n)``.
        """
        return self.system(mu)[0]

    def residual_norm(self, a: scimba.xp.ndarray, mu: Any) -> scimba.xp.ndarray:
        """``||R(Phi a)||_{X^{-1}}`` on the free DOFs, from the Gram tensors.

        Args:
            a: ``(n,)``.
            mu: The parameter.

        Returns:
            A scalar.

        The hyper-reduction raises when it was fitted without it.
        """
        return self.hyper_reduction.residual_norm(self.problem, mu, a)

    def solve_pure(self, mu: Any, a0: Any = None) -> tuple:
        """The reduced coefficients, differentiable in ``mu`` and every child.

        ``solve_with_implicit_diff`` with one linear solve; jitted at module
        level (one compilation per sizes).

        Args:
            mu: The parameter.
            a0: Starting coefficients (zero if None).

        Returns:
            ``(a, report)``.
        """
        return _solve_pure(self._online(), mu, a0)

    def solve_batch(self, mus: Any) -> scimba.xp.ndarray:
        """Reduced coefficients of a batch of parameters (``vmap``).

        Args:
            mus: The parameters, stacked on a leading axis.

        Returns:
            ``(B, n)``.
        """
        return _solve_batch(self._online(), mus)

    def _online(self) -> "_OnlineModel":
        """The light pytree the compiled solves take (cached, eager only).

        The basis and the offline data of the hyper-reduction are not read
        by a solve: passing them cost most of a call (their flatten).
        """
        key = (
            id(self.problem),
            id(self.hyper_reduction),
            id(self.basis),
            self.projection,
        )
        cached = self.__dict__.get("_scimba_online")
        if cached is not None and cached[0] == key:
            return cached[1]
        model = _OnlineModel(
            self.problem.without_fom_preconditioner(),
            self.hyper_reduction.online(),
            self.projection,
            self.basis.reduced_mask(),
        )
        tracing = any(
            scimba.is_tracing(x)
            for x in scimba.tree_util.tree_leaves(self.hyper_reduction)
        )
        if not tracing:
            self.__dict__["_scimba_online"] = (key, model)
        return model

    def lifting(self, mu: Any) -> scimba.xp.ndarray:
        """The Dirichlet lifting of ``mu`` (stored, or the problem's when parametric).

        Args:
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        if self.lifting_vector is not None:
            return self.lifting_vector
        return self.problem.lifting(mu)

    def field(self, a: scimba.xp.ndarray, mu: Any) -> ReducedField:
        """``Phi a + lifting(mu)`` in the FE/DG space(s).

        Args:
            a: ``(n,)`` or ``(B, n)``.
            mu: The parameter (one, or stacked like ``a``).

        Returns:
            The :class:`ReducedField`.
        """
        if a.ndim == 2:
            lifting = scimba.vmap(self.lifting)(mu)
        else:
            lifting = self.lifting(mu)
        return ReducedField(self.basis, a, lifting)

    def solve(self, mu: Any) -> ReducedField:
        """The reduced solution of ``mu`` as a field.

        Args:
            mu: The parameter.

        Returns:
            The :class:`ReducedField`.
        """
        a, _ = self.solve_pure(mu)
        return self.field(a, mu)


def apply_mask(k: Any, f: Any, mask: Any) -> tuple:
    """The reduced system with the identity on the masked unknowns, zero rhs there.

    A basis built with ``tol`` and ``r_max`` sets its modes beyond the
    traced rank to zero (their rows and columns of ``K`` are zero): the
    identity makes the system regular and the masked coefficients 0.

    Args:
        k: ``(n, n)``.
        f: ``(n,)``.
        mask: ``(n,)`` (1 kept, 0 masked), or None.

    Returns:
        ``(K, f)``.
    """
    if mask is None:
        return k, f
    kept = mask[:, None] * mask[None, :]
    return k * kept + scimba.xp.diag(1.0 - mask), f * mask


def _check_no_zero_mode(phi: Any, mask: Any = None) -> None:
    """Refuse zero columns of ``Phi`` (eager): they make ``K`` singular.

    Masked modes (``tol`` and ``r_max``) are zero on purpose and skipped.
    """
    norms = np.linalg.norm(np.asarray(scimba.device_get(phi)), axis=0)
    if mask is not None:
        norms = norms[np.asarray(scimba.device_get(mask)) > 0.0]
    if not norms.size:
        raise ValueError("every mode of the basis is masked")
    zero = int(np.sum(norms <= 1e-12 * max(float(norms.max()), 1e-300)))
    if zero:
        raise ValueError(
            f"the basis has {zero} zero mode(s) out of {norms.size}: more modes "
            "were asked than the numerical rank of the snapshots (POD and the "
            "greedy set them to zero); truncate the basis (or build it with "
            "a tolerance)"
        )


def _system(problem: Any, hyper: Any, projection: str, mu: Any) -> tuple:
    if projection == "galerkin":
        return hyper.linear_system(problem, mu)
    return hyper.normal_system(problem, mu)


class _OnlineModel(ScimbaPytree):
    """What a reduced solve reads: the problem, the online hyper-reduction.

    Args:
        problem: The ``ParametricProblem``.
        hyper_reduction: The hyper-reduction's :meth:`online` view.
        projection: ``"galerkin"`` or ``"lspg"``.
        mask: The basis' reduced mask, or None.
    """

    def __init__(
        self, problem: Any, hyper_reduction: Any, projection: str, mask: Any = None
    ):
        self.problem = problem
        self.hyper_reduction = hyper_reduction
        self.projection = projection
        self.mask = mask


def _masked_system(model: _OnlineModel, mu: Any) -> tuple:
    k, f = _system(model.problem, model.hyper_reduction, model.projection, mu)
    return apply_mask(k, f, model.mask)


def _reduced_assembly(sp: tuple, a: scimba.xp.ndarray) -> scimba.xp.ndarray:
    model, mu = sp
    k, f = _masked_system(model, mu)
    return k @ a + f


def _reduced_jacobian(sp: tuple, a: scimba.xp.ndarray) -> scimba.xp.ndarray:
    model, mu = sp
    return _masked_system(model, mu)[0]


def _solve_pure_body(model: _OnlineModel, mu: Any, a0: Any) -> tuple:
    if a0 is None:
        a0 = scimba.xp.zeros(model.hyper_reduction.n_reduced)
    return solve_with_implicit_diff(
        LinearSolve(),
        _reduced_assembly,
        _reduced_jacobian,
        None,
        None,
        (model, mu),
        a0,
    )


_solve_pure = scimba.jit(_solve_pure_body)


@scimba.jit
def _solve_batch(model: _OnlineModel, mus: Any) -> Any:
    return scimba.vmap(lambda mu: _solve_pure_body(model, mu, None)[0])(mus)
