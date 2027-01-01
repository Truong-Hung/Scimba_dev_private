"""The reduced model of a nonlinear parametric problem (case 3b of the plan).

``R_mu(u) = 0`` with ``u = lifting(mu) + Phi a``. The reduced equations are
solved by a reduced Newton iteration whose residual and Jacobian come from a
hyper-reduction, an input of :meth:`NonlinearROM.build`
(``hyperreduction/base.py``):

- :class:`~scimba_jax.rom.hyperreduction.quadrature.EmpiricalQuadrature`
  (ECSW / EQP, the default): nonnegative weights on a few cells and faces,
  fitted by NNLS on the entity contributions to the reduced residual and
  Jacobian at training states; Galerkin only;
- :class:`~scimba_jax.rom.hyperreduction.residual_deim.ResidualDEIM` (DEIM
  or Q-DEIM of the residual at magic DOFs): Galerkin, or LSPG in the norm
  ``X^{-1}`` (the L2 mass by default, any ``InnerProduct``).

Online, every Newton iterate evaluates the sampled entities only, on the
closure state (the rows of ``Phi`` and the Dirichlet data at the cells of
the sample): the cost does not depend on the full size. The training
states are, per training parameter, the projected snapshot and the first
iterates of the unreduced reduced Newton from ``a = 0`` (the states the
online Newton visits). The solve is ``solve_with_implicit_diff``:
differentiable in ``mu`` and in every child of the model.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.base import solve_with_implicit_diff
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.hyperreduction.base import HyperReduction, TrainingData
from scimba_jax.rom.hyperreduction.quadrature import EmpiricalQuadrature
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import apply_mask
from scimba_jax.rom.manifold.base import resolve_manifold
from scimba_jax.rom.manifold.elliptic import (
    FullDecode,
    closure_fit,
    manifold_system,
    manifold_training_states,
)
from scimba_jax.rom.residual_metric import resolve_residual_metric
from scimba_jax.rom.snapshots import _item
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "HYPER_REDUCTIONS",
    "PROJECTIONS",
    "NonlinearROM",
    "ReducedGaussNewton",
    "training_states",
]

#: The projections a :class:`NonlinearROM` offers.
PROJECTIONS = ("galerkin", "lspg")


# ----------------------------------------------------------------------------
# Training states
# ----------------------------------------------------------------------------


@scimba.jit
def _liftings(problem: Any, mus: Any) -> Any:
    return scimba.vmap(problem.lifting)(mus)


@scimba.jit
def _free(problem: Any, mu: Any) -> Any:
    return problem.free(mu)


def _iterates_body(problem: Any, phi: Any, mask: Any, mu: Any, n_iterates: int) -> Any:
    """``(n_iterates, n)``: unreduced reduced Newton from ``a = 0`` (``a_0`` first)."""
    lifting = problem.lifting(mu)
    a = scimba.xp.zeros(phi.shape[1], dtype=phi.dtype)
    out = []
    for k in range(n_iterates):
        out.append(a)
        if k == n_iterates - 1:
            break
        value, jvp = scimba.linearize(
            lambda u: problem.residual(mu, u), lifting + phi @ a
        )
        j_phi = scimba.vmap(jvp, in_axes=1, out_axes=1)(phi)
        k, f = apply_mask(phi.T @ j_phi, phi.T @ value, mask)
        a = a - scimba.xp.linalg.solve(k, f)
    return scimba.xp.stack(out)


_iterates = scimba.jit(
    lambda problem, phi, mask, mus, n: scimba.vmap(
        lambda mu: _iterates_body(problem, phi, mask, mu, n)
    )(mus),
    static_argnums=(4,),
)


def training_states(
    problem: Any,
    basis: Any,
    mus: Any,
    snapshots: Any,
    n_iterates: int = 3,
) -> tuple:
    """The states a hyper-reduction of a nonlinear model is fitted on (eager).

    Per training parameter: the projected snapshot ``Phi Phi^T X u_j`` and
    the first ``n_iterates`` iterates of the unreduced reduced Newton from
    ``a = 0`` (``a = 0`` included, i.e. the lifting), each with its
    parameter's lifting.

    Args:
        problem: The ``ParametricProblem``.
        basis: The reduced basis.
        mus: The training parameters, stacked (``Ns``).
        snapshots: The homogeneous snapshots ``(N, Ns)`` of ``mus`` (a
            ``Snapshots`` or an array).
        n_iterates: Newton iterates per parameter (0: projected snapshots
            only).

    Returns:
        ``(states (S, N), state_mus (S, ...), coefficients (S, n))``,
        ``S = Ns (1 + n_iterates)``.

    Raises:
        ValueError: When the snapshots do not match the parameters.
    """
    values = getattr(snapshots, "values", snapshots)
    phi = basis.full_modes()
    n_mu = int(scimba.tree_util.tree_leaves(mus)[0].shape[0])
    if int(values.shape[1]) != n_mu:
        raise ValueError(f"{values.shape[1]} snapshots for {n_mu} training parameters")
    coefficients = [basis.coefficients(values).T]  # (Ns, n)
    if n_iterates:
        its = _iterates(
            problem, phi, basis.reduced_mask(), mus, int(n_iterates)
        )  # (Ns, k, n)
        coefficients += [its[:, k] for k in range(its.shape[1])]
    a = scimba.xp.concatenate(coefficients)
    copies = len(coefficients)
    state_mus = scimba.tree_util.tree_map(
        lambda x: scimba.xp.concatenate([x] * copies), mus
    )
    liftings = scimba.xp.concatenate([_liftings(problem, mus)] * copies)
    return liftings + a @ phi.T, state_mus, a


# ----------------------------------------------------------------------------
# The solver of the LSPG normal equations
# ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ReducedGaussNewton(NewtonSolver):
    """Gauss-Newton on ``g(a) = J^T W R = 0``, exact adjoint for the gradient.

    The forward loop is :class:`NewtonSolver`'s with the Gauss-Newton matrix
    ``J^T W J`` as ``jacobian_fn``. The implicit gradient needs the exact
    ``dg/da`` (it differs from ``J^T W J`` by the second-derivative term,
    nonzero when the residual is): the adjoint solve takes it by forward
    differentiation of ``g`` (``n`` directions, reduced size).

    Args:
        max_iter: Cap on the number of iterations.
        tol: Stop as soon as ``||g|| <= tol``.
        line_search: As :class:`NewtonSolver`.
    """

    def adjoint_solve(
        self,
        scheme_pytree: Any,
        dofsl_sol: Any,
        rhs: Any,
        assembly_fn: Any,
        jacobian_fn: Any,
        jvp_fn: Any,
        linearize_fn: Any = None,
        lam_init: Any = None,
    ) -> Any:
        """Solve ``(dg/da)^T lam = rhs`` with the exact ``dg/da``.

        Args:
            scheme_pytree: The model and parameter.
            dofsl_sol: The converged coefficients.
            rhs: Right-hand side.
            assembly_fn: ``(sp, a) -> g``.
            jacobian_fn: Unused (Gauss-Newton matrix).
            jvp_fn: Unused.
            linearize_fn: Unused.
            lam_init: Unused.

        Returns:
            ``lam``.
        """
        exact = scimba.jacfwd(lambda a: assembly_fn(scheme_pytree, a))(dofsl_sol)
        return scimba.xp.linalg.solve(exact.T, rhs)


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------


class NonlinearROM(ScimbaPytree):
    """A hyper-reduced model of a nonlinear parametric problem, solved like a scheme.

    Build it with :meth:`build`. API parallel to
    :class:`~scimba_jax.rom.linear.LinearROM`: :meth:`solve`,
    :meth:`solve_pure`, :meth:`solve_batch`, :meth:`residual`,
    :meth:`jacobian`, :meth:`field`. Every value is a child (new
    parameters, weights, maps, a new basis of the same sizes: no
    recompilation); the sampled entities and sizes are static.

    Args:
        problem: The ``ParametricProblem``.
        basis: The reduced basis.
        hyper_reduction: A fitted ``HyperReduction`` (fitted on states).
        projection: ``"galerkin"`` or ``"lspg"``.
        lifting: ``(N,)``, the lifting when it does not move with ``mu``,
            else None.
        solver: The reduced nonlinear solver (``NewtonSolver`` for
            Galerkin, ``ReducedGaussNewton`` for LSPG), its ``tol`` relative
            to ``residual_scale``.
        residual_scale: The reduced residual is divided by it (the median
            norm of the reduced residual at ``a = 0`` over the training
            parameters), so that ``solver.tol`` is relative.
        manifold: A nonlinear trial manifold
            (:class:`~scimba_jax.rom.manifold.base.FeatureManifold`), or None
            for the linear manifold of ``basis``. Then the unknown is the
            manifold's ``z``, the hyper-reduction is fitted on its feature
            basis (on the closure of the sample for ``modes=None``), and the
            Galerkin / LSPG equations are those of the manifold
            (``rom/manifold/elliptic.py``).
        features: The decoded closure of a manifold with ``modes=None`` (a
            :class:`~scimba_jax.rom.manifold.networks.ClosureDecoder` without
            its network, which stays the manifold's), or None.
        mean_coefficients: ``(n,)``, the mean of the reduced coefficients of
            the training snapshots (what ``initial="mean"`` starts from), or
            None.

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
        solver: Any = None,
        residual_scale: Any = 1.0,
        manifold: Any = None,
        features: Any = None,
        mean_coefficients: Any = None,
    ):
        if projection not in PROJECTIONS:
            raise ValueError(f"projection={projection!r}: pick one of {PROJECTIONS}")
        self.mean_coefficients = mean_coefficients
        self.manifold = manifold
        self.features = features
        self.problem = problem
        self.basis = basis
        self.hyper_reduction = hyper_reduction
        self.projection = projection
        self.lifting_vector = lifting
        if solver is None:
            solver = _default_solver(projection, manifold is not None)
        self.solver = solver
        self.residual_scale = scimba.xp.asarray(residual_scale)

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
        snapshots: Any = None,
        hyper_reduction: Any = None,
        projection: str = "galerkin",
        norm: InnerProduct | None = None,
        residual_metric: Any = None,
        n_iterates: int = 3,
        solver: Any = None,
        return_report: bool = False,
        manifold: Any = None,
        proxy_rank: int = 16,
    ) -> Any:
        """The hyper-reduced model from training parameters (eager).

        Args:
            problem: The ``ParametricProblem`` (nonlinear in ``u``, or not).
            basis: The reduced basis of the homogeneous snapshots (or a
                manifold, or None with ``manifold=``).
            mus: Training parameters of the hyper-reduction, stacked.
            snapshots: The homogeneous snapshots of ``mus`` (``Snapshots`` or
                ``(N, Ns)``); FOM solves of ``mus`` if None.
            hyper_reduction: An unfitted ``EmpiricalQuadrature``,
                ``NonlinearTermDEIM`` or ``ResidualDEIM``; or ``"ecsw"`` /
                None (``EmpiricalQuadrature()``, the default: all the
                entities the NNLS needs to reach its tolerance); or
                ``"deim"`` (``NonlinearTermDEIM()`` for Galerkin,
                ``ResidualDEIM(oversampling=2.0)`` for LSPG); or ``"none"``
                (:class:`~scimba_jax.rom.manifold.elliptic.FullDecode`, a
                manifold only: the full decode, an ``O(N)`` online cost the
                report states).
            projection: ``"galerkin"`` or ``"lspg"`` (``ResidualDEIM`` only).
            norm: DEPRECATED alias of ``residual_metric`` (``DeprecationWarning``,
                same behaviour).
            residual_metric: The metric the LSPG residual is measured in (the
                L2 mass of the spaces if None): an ``InnerProduct`` ``X``
                (``Y = X^{-1}``, e.g. ``InnerProduct.energy`` of the linear
                operator) or a
                :class:`~scimba_jax.rom.residual_metric.PreconditionedMetric`
                (``Y = P^T P``, ``P`` the inverse of the linear part, its
                multigrid, the FOM preconditioner). Hyper-reduced, ``P`` is
                applied OFFLINE to the ``m`` residual modes (online unchanged);
                without hyper-reduction (``"none"``) it is applied online, an
                ``O(N)`` cost the report states.
            n_iterates: Unreduced reduced Newton iterates per training
                parameter added to the training states.
            solver: The reduced solver; ``NewtonSolver(max_iter=30,
                tol=1e-12)`` (Galerkin) or ``ReducedGaussNewton(...)``
                (LSPG) if None (with ``line_search="armijo"`` on a nonlinear
                manifold), ``tol`` relative to the residual scale.
            return_report: Also return a dict of offline measurements.
            manifold: A trial manifold in place of ``basis`` (``basis=`` is the
                shortcut of ``LinearManifold(basis)``, which takes the path
                of the basis exactly).
            proxy_rank: A manifold with ``modes=None``: the size of the proxy
                basis the sample of entities is chosen on
                (:func:`~scimba_jax.rom.manifold.elliptic.closure_fit`).

        Returns:
            The model, or ``(model, report)``.

        Raises:
            ValueError: On an unknown projection, or a hyper-reduction plan
                that is not the sample of a ``SampledManifold``.
        """
        from scimba_jax.rom.linear import _check_no_zero_mode
        from scimba_jax.rom.problem import first_item

        if projection not in PROJECTIONS:
            raise ValueError(f"projection={projection!r}: pick one of {PROJECTIONS}")
        norm = resolve_residual_metric(norm, residual_metric)
        basis, manifold = resolve_manifold(basis, manifold)
        start = time.perf_counter()
        mu0 = _item(mus, 0)
        n_train = int(scimba.tree_util.tree_leaves(mus)[0].shape[0])
        problem.prepare(mu0)
        if snapshots is None:
            snapshots = problem.snapshots(mus)
        stored = manifold is None or manifold.has_stored_modes
        phi = basis.full_modes() if stored else None
        if stored:
            _check_no_zero_mode(phi, basis.reduced_mask())
        if manifold is None:
            states, state_mus, coefficients = training_states(
                problem, basis, mus, snapshots, n_iterates
            )
            data_basis, n_unknowns = basis, None
        else:
            states, state_mus, coefficients = manifold_training_states(
                problem, manifold, mus, snapshots, n_iterates
            )
            if stored:
                phi, data_basis = manifold.feature_modes(), manifold.feature_basis()
            else:
                phi, data_basis = None, basis
            n_unknowns = manifold.n_reduced
        batch = _pointwise_states(problem, state_mus, states)
        t_data = time.perf_counter() - start
        hyper = _hyper_reduction(hyper_reduction, projection, manifold is not None)
        if manifold is not None:
            _check_manifold_hyper_reduction(hyper)
            if not manifold.decode_is_exact:
                _check_sampled_manifold(manifold, hyper, projection)
        data = TrainingData(
            problem=problem,
            basis=data_basis,
            mus=mus,
            structure=None,
            template=first_item(batch),
            batch=batch,
            scheme=problem.scheme(mu0),
            phi=phi,
            free=_free(problem, mu0),
            projection=projection,
            norm=norm,
            linear=False,
            states=states,
            state_mus=state_mus,
            coefficients=coefficients,
            snapshots=getattr(snapshots, "values", snapshots),
            n_unknowns=n_unknowns,
            manifold=manifold,
        )
        features = None
        if manifold is not None and not stored and not isinstance(hyper, FullDecode):
            fitted, features, _ = closure_fit(hyper, data, manifold, proxy_rank)
        else:
            fitted = hyper.fit(data)
        if manifold is not None and not manifold.decode_is_exact:
            if not fitted.uses_sample(manifold.sample):
                raise ValueError(
                    "the hyper-reduction's plan is not the SampledManifold's sample"
                )
        t_fit = time.perf_counter() - start - t_data
        liftings = np.asarray(_liftings(problem, mus))
        lifting = None
        if not np.ptp(liftings, axis=0).max() > 0.0:
            lifting = scimba.xp.asarray(liftings[0])
        rom = cls(
            problem,
            basis,
            fitted,
            projection,
            lifting,
            solver,
            manifold=manifold,
            features=features,
            mean_coefficients=scimba.xp.mean(coefficients[:n_train], axis=0),
        )
        # The residual scale: the median reduced residual at a = 0.
        zero = _residuals_at_zero(rom._online(unscaled=True), mus)
        norms = np.linalg.norm(np.asarray(zero), axis=1)
        scale = float(np.median(norms)) if np.median(norms) > 0 else 1.0
        rom.residual_scale = scimba.xp.asarray(scale)
        rom.__dict__.pop("_scimba_online", None)
        if not return_report:
            return rom
        report = {
            **rom.report(),
            "training_states": int(states.shape[0]),
            "residual_scale": scale,
            "time_states": t_data,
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
        if self.manifold is not None:
            return int(self.manifold.n_reduced)
        return int(self.basis.n_reduced)

    @property
    def variables(self) -> tuple:
        """The FE/DG spaces the reduced field lives in.

        Returns:
            The basis' spaces.
        """
        return self.basis.spaces

    def residual(self, a: Any, mu: Any) -> Any:
        """The hyper-reduced reduced residual (unscaled).

        Galerkin: ``Phi^T R(lifting + Phi a)``; LSPG: the gradient
        ``J^T W R`` of the hyper-reduced residual norm.

        Args:
            a: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return _system(self._online(unscaled=True), mu, a)[0]

    def jacobian(self, a: Any, mu: Any) -> Any:
        """Its Jacobian (Gauss-Newton matrix for LSPG).

        Args:
            a: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n, n)``.
        """
        return _system(self._online(unscaled=True), mu, a)[1]

    def initial_guess(
        self, mus: Any, initial: Any = None, batched: bool = False
    ) -> Any:
        """The starting coefficients of a solve (``None`` is the zero start).

        Args:
            mus: The parameter (one, or stacked if ``batched``).
            initial: None or ``"zero"`` (the zero start, unchanged);
                ``"mean"`` (the mean of the training coefficients); an
                ``(n,)`` array (every parameter); a ``(B, n)`` array (batched,
                one start per member); or a function ``mu -> (n,)``.
            batched: ``mus`` is a batch (the result is ``(B, n)``).

        Returns:
            ``(n,)``, ``(B, n)`` if ``batched``, or None for the zero start.

        Raises:
            ValueError: On an unknown string, a missing mean, or a wrong shape.
        """
        if initial is None or (isinstance(initial, str) and initial == "zero"):
            return None
        n = self.n_reduced
        if isinstance(initial, str):
            if initial != "mean":
                raise ValueError(
                    f"initial={initial!r}: give 'zero', 'mean', an array or a function"
                )
            if self.mean_coefficients is None:
                raise ValueError("this model stores no training mean: give an array")
            a0 = self.mean_coefficients
        elif callable(initial):
            a0 = scimba.vmap(initial)(mus) if batched else initial(mus)
        else:
            a0 = scimba.xp.asarray(initial)
        if a0.shape[-1] != n or a0.ndim > 1 + int(batched):
            raise ValueError(f"initial has shape {a0.shape}, expected (n,) with n={n}")
        if batched and a0.ndim == 1:
            size = int(scimba.tree_util.tree_leaves(mus)[0].shape[0])
            a0 = scimba.xp.broadcast_to(a0, (size, n))
        return a0

    def solve_pure(self, mu: Any, a0: Any = None, *, initial: Any = None) -> tuple:
        """The reduced coefficients, differentiable in ``mu`` and every child.

        Args:
            mu: The parameter.
            a0: Starting coefficients (zero if None).
            initial: The start, alternatively to ``a0`` (not both):
                see :meth:`initial_guess` (``"zero"``, ``"mean"``, an array or
                a function of ``mu``).

        Returns:
            ``(a, report)``.

        Raises:
            ValueError: When both ``a0`` and ``initial`` are given.
        """
        if initial is not None:
            if a0 is not None:
                raise ValueError("give a0= or initial=, not both")
            a0 = self.initial_guess(mu, initial)
        return _solve_pure(self._online(), mu, a0)

    def solve_batch(
        self, mus: Any, return_report: bool = False, *, initial: Any = None
    ) -> Any:
        """Reduced coefficients of a batch of parameters (``vmap``).

        Under ``vmap`` the Newton loop runs until every member converges;
        the report is per member.

        Args:
            mus: The parameters, stacked on a leading axis.
            return_report: Also return the batched report.
            initial: The start: ``"zero"`` (the default), ``"mean"``, an
                ``(n,)`` or ``(B, n)`` array, or a function ``mu -> (n,)``
                (see :meth:`initial_guess`).

        Returns:
            ``(B, n)``, or ``((B, n), report)``.
        """
        a0 = self.initial_guess(mus, initial, batched=True)
        if a0 is None:
            a, report = _solve_batch(self._online(), mus)
        else:
            a, report = _solve_batch_from(self._online(), mus, a0)
        return (a, report) if return_report else a

    def _online(self, unscaled: bool = False) -> "_OnlineModel":
        """The light pytree the compiled solves take (cached, eager only)."""
        scale = scimba.xp.asarray(1.0) if unscaled else self.residual_scale
        tracing = any(
            scimba.is_tracing(x)
            for x in scimba.tree_util.tree_leaves((self.hyper_reduction, scale))
        )
        key = None
        if not tracing:
            key = (
                id(self.problem),
                id(self.hyper_reduction),
                id(self.basis),
                id(self.manifold),
                id(self.features),
                self.projection,
                self.solver,
                unscaled,
                None if unscaled else float(np.asarray(self.residual_scale)),
            )
            cached = self.__dict__.get("_scimba_online")
            if cached is not None and cached[0] == key:
                return cached[1]
        model = _OnlineModel(
            self.problem.without_fom_preconditioner(),
            self.hyper_reduction.online(),
            self.projection,
            self.solver,
            scale,
            self.basis.reduced_mask(),
            self._online_features(),
            None if self.manifold is None else int(self.manifold.n_reduced),
        )
        if not tracing:
            self.__dict__["_scimba_online"] = (key, model)
        return model

    def _online_features(self) -> Any:
        """The feature map the online programs read (None for a basis)."""
        if self.manifold is None:
            return None
        if isinstance(self.hyper_reduction, FullDecode):
            return self.manifold  # the full decode reads the manifold itself
        if self.features is not None:
            return self.features.with_features(self.manifold.feature_map())
        return self.manifold.feature_map()

    def report(self) -> dict:
        """What the hyper-reduction chose and what an online solve costs.

        Returns:
            A dict: the hyper-reduction's report and ``online_cost``; for a
            manifold whose decode is a reconstruction (``decode_is_exact``
            False), its ``decode`` and ``output_cost``.
        """
        out = dict(self.hyper_reduction.report())
        if self.manifold is not None and not self.manifold.decode_is_exact:
            out.update(self.manifold.report())
        if "online_cost" not in out:
            out["online_cost"] = (
                "O(N): the decoder evaluates every DOF (no masked last layer)"
                if self._decodes_in_full()
                else "independent of N: the sampled entities and their closure only"
            )
        return out

    def _decodes_in_full(self) -> bool:
        """Whether a sampled solve still evaluates ``phi`` at all ``N`` DOFs."""
        return decodes_in_full(self.manifold)

    def lifting(self, mu: Any) -> Any:
        """The Dirichlet lifting of ``mu`` (stored, or the problem's when parametric).

        Args:
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        if self.lifting_vector is not None:
            return self.lifting_vector
        return self.problem.lifting(mu)

    def field(self, a: Any, mu: Any) -> ReducedField:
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
        return ReducedField(
            self.basis if self.manifold is None else self.manifold, a, lifting
        )

    def solve(self, mu: Any, *, initial: Any = None) -> ReducedField:
        """The reduced solution of ``mu`` as a field.

        Args:
            mu: The parameter.
            initial: The start (see :meth:`initial_guess`); zero by default.

        Returns:
            The :class:`ReducedField`.
        """
        a, _ = self.solve_pure(mu, initial=initial)
        return self.field(a, mu)


def decodes_in_full(manifold: Any) -> bool:
    """Whether a sampled model still evaluates ``phi`` at all ``N`` DOFs.

    Args:
        manifold: A trial manifold, or None (a basis).

    Returns:
        True for a manifold without stored modes whose ``phi`` cannot read
        single rows (no masked last layer, no ``at``).
    """
    if manifold is None or manifold.has_stored_modes:
        return False
    from scimba_jax.rom.manifold.base import FeatureMap
    from scimba_jax.rom.manifold.networks import NetworkFeatures, masked_rows

    phi = manifold.feature_map()
    if isinstance(phi, NetworkFeatures):
        return not masked_rows(phi.network)
    return type(phi).at is FeatureMap.at


#: The shortcuts of ``NonlinearROM.build(hyper_reduction=...)``.
HYPER_REDUCTIONS = ("ecsw", "deim", "none")


def _hyper_reduction(
    choice: Any, projection: str, manifold: bool = False
) -> HyperReduction:
    """The hyper-reduction of a ``build`` argument (defaults, user 2026-11-01).

    None or ``"ecsw"``: ``EmpiricalQuadrature()`` (the default). ``"deim"``:
    ``NonlinearTermDEIM()`` for Galerkin (no spurious root seen, any ``m``),
    ``ResidualDEIM(oversampling=2.0)`` for LSPG (the norm of the whole
    residual; oversampled points against the spurious roots).

    Args:
        choice: The ``hyper_reduction`` argument of ``build``.
        projection: ``"galerkin"`` or ``"lspg"``.
        manifold: Whether the model is on a trial manifold (``"none"`` is then
            the full decode, :class:`~scimba_jax.rom.manifold.elliptic.FullDecode`).

    Returns:
        An unfitted ``HyperReduction``.

    Raises:
        ValueError: ``"none"`` without a manifold.
        TypeError: When ``choice`` is neither a shortcut nor a
            ``HyperReduction``.
    """
    from scimba_jax.rom.hyperreduction.residual_deim import (
        NonlinearTermDEIM,
        ResidualDEIM,
    )

    if isinstance(choice, str) and choice == "none":
        if not manifold:
            raise ValueError('hyper_reduction="none" is for a manifold')
        return FullDecode()
    if choice is None or (isinstance(choice, str) and choice == "ecsw"):
        return EmpiricalQuadrature()
    if isinstance(choice, str) and choice == "deim":
        if projection == "lspg":
            return ResidualDEIM(oversampling=2.0)
        return NonlinearTermDEIM()
    if not isinstance(choice, HyperReduction):
        raise TypeError(
            f"hyper_reduction={choice!r}: give one of {HYPER_REDUCTIONS}, None, "
            "or a HyperReduction (EmpiricalQuadrature, NonlinearTermDEIM, "
            "ResidualDEIM)"
        )
    return choice


def _default_solver(projection: str, nonlinear_manifold: bool = False) -> Any:
    """The reduced solver; a nonlinear manifold gets an Armijo line search.

    The Galerkin and LSPG equations on a quadratic manifold are not convex in
    ``z``: the full step from ``z = 0`` can land on a spurious root (measured
    on the moving pulse: relative errors of 1 to 5e3 with the plain step).
    """
    search = "armijo" if nonlinear_manifold else "none"
    if projection == "lspg":
        return ReducedGaussNewton(max_iter=30, tol=1e-12, line_search=search)
    return NewtonSolver(max_iter=30, tol=1e-12, line_search=search)


@scimba.jit
def _pointwise_states(problem: Any, mus: Any, states: Any) -> Any:
    """The pointwise data at every training state (one program)."""
    return scimba.vmap(problem.pointwise)(mus, states)


class _OnlineModel(ScimbaPytree):
    """What a reduced solve reads: the problem, the online hyper-reduction.

    Args:
        problem: The ``ParametricProblem``.
        hyper_reduction: The hyper-reduction's ``online()`` view.
        projection: ``"galerkin"`` or ``"lspg"``.
        solver: The reduced nonlinear solver (static, a frozen dataclass).
        scale: The residual scale (a child).
        mask: The basis' reduced mask, or None.
        features: The manifold's ``FeatureMap`` for a nonlinear manifold, or
            None (a basis).
        n_unknowns: The manifold's ``r`` (static), or None.
    """

    def __init__(
        self,
        problem: Any,
        hyper_reduction: Any,
        projection: str,
        solver: Any,
        scale: Any,
        mask: Any = None,
        features: Any = None,
        n_unknowns: int | None = None,
    ):
        self.features = features
        self.n_unknowns = n_unknowns
        self.problem = problem
        self.hyper_reduction = hyper_reduction
        self.projection = projection
        self.solver = solver
        self.scale = scale
        self.mask = mask


def _check_manifold_hyper_reduction(hyper: Any) -> None:
    """A nonlinear manifold is fitted with ECSW or the residual DEIM only."""
    from scimba_jax.rom.hyperreduction.residual_deim import NonlinearTermDEIM

    if isinstance(hyper, NonlinearTermDEIM) or not isinstance(
        hyper, (EmpiricalQuadrature, _residual_deim(), FullDecode)
    ):
        raise NotImplementedError(
            f"{type(hyper).__name__} on a nonlinear manifold: use "
            "EmpiricalQuadrature (Galerkin), ResidualDEIM (Galerkin, LSPG) or "
            '"none" (the full decode)'
        )


def _check_sampled_manifold(manifold: Any, hyper: Any, projection: str) -> None:
    """A decoder known on its sample only: collocated LSPG on that sample.

    Args:
        manifold: The ``SampledManifold``.
        hyper: The unfitted hyper-reduction.
        projection: ``"galerkin"`` or ``"lspg"``.

    Raises:
        ValueError: On another hyper-reduction, other points, or Galerkin.
    """
    from scimba_jax.rom.hyperreduction.collocation import CollocatedResidual
    from scimba_jax.rom.hyperreduction.points import GivenPoints

    use = "CollocatedResidual(points=GivenPoints(manifold.sample))"
    if not isinstance(hyper, CollocatedResidual):
        raise ValueError(
            f"{type(hyper).__name__} on a SampledManifold: the full decode of a "
            "SampledManifold is a reconstruction, not the model; use " + use
        )
    if not isinstance(hyper.points, GivenPoints) or not np.array_equal(
        hyper.points.indices, manifold.sample.indices
    ):
        raise ValueError(f"the points are not the SampledManifold's sample: use {use}")
    if projection != "lspg":
        raise ValueError(
            "a SampledManifold is solved by collocation, a least-squares "
            "projection: projection='lspg'"
        )


def _residual_deim() -> type:
    from scimba_jax.rom.hyperreduction.residual_deim import ResidualDEIM

    return ResidualDEIM


def _system(model: _OnlineModel, mu: Any, a: Any) -> tuple:
    if model.features is not None:
        r, j = manifold_system(
            model.hyper_reduction,
            model.problem,
            model.features,
            model.projection,
            mu,
            a,
        )
        return r / model.scale, j / model.scale
    if model.projection == "galerkin":
        r, j = model.hyper_reduction.galerkin(model.problem, mu, a)
    else:
        r, j = model.hyper_reduction.lspg(model.problem, mu, a)
    j, r = apply_mask(j / model.scale, r / model.scale, model.mask)
    return r, j


def _assembly(sp: tuple, a: Any) -> Any:
    model, mu = sp
    return _system(model, mu, a)[0]


def _jacobian(sp: tuple, a: Any) -> Any:
    model, mu = sp
    return _system(model, mu, a)[1]


def _solve_pure_body(model: _OnlineModel, mu: Any, a0: Any) -> tuple:
    if a0 is None:
        a0 = scimba.xp.zeros(_n_unknowns(model))
    return solve_with_implicit_diff(
        model.solver, _assembly, _jacobian, None, None, (model, mu), a0
    )


_solve_pure = scimba.jit(_solve_pure_body)


@scimba.jit
def _solve_batch(model: _OnlineModel, mus: Any) -> Any:
    return scimba.vmap(lambda mu: _solve_pure_body(model, mu, None))(mus)


@scimba.jit
def _solve_batch_from(model: _OnlineModel, mus: Any, a0s: Any) -> Any:
    return scimba.vmap(lambda mu, a0: _solve_pure_body(model, mu, a0))(mus, a0s)


def _n_unknowns(model: _OnlineModel) -> int:
    """The size of the reduced unknown: the manifold's ``r``, else the basis'."""
    if model.n_unknowns is not None:
        return int(model.n_unknowns)
    return int(model.hyper_reduction.n_reduced)


@scimba.jit
def _residuals_at_zero(model: _OnlineModel, mus: Any) -> Any:
    zero = scimba.xp.zeros(_n_unknowns(model))
    return scimba.vmap(lambda mu: _system(model, mu, zero)[0])(mus)
