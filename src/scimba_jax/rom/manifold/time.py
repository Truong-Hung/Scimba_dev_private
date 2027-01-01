"""Time models on a nonlinear trial manifold (phase M4).

``u = lifting(mu) + B phi(z)``. The time term of the FOM residual is linear in
the decoded state, hence in the features ``c = phi(z)``: ``X (u(z) - u(z_n))
= X B (c - c_n)``. Every time algebra of a basis (the Galerkin field, the
Galerkin / LSPG / collocation steps of ``ReducedTimeScheme``) runs on ``(c, c -
c_base)`` with the feature basis ``B`` the hyper-reduction was fitted on, and
the result is pulled back by ``T = d phi / dz`` (the M1 chain rule ``J = B
T``):

- the field ``z' = -(T^T M_B T)^{-1} T^T rho(c)``, ``M_B = B^T X B``;
- a Galerkin step: ``T^T F_c`` and the exact Newton matrix ``T^T K_c T +
  sum_s F_c,s d^2 phi_s / dz^2``, ``T^T K_c T`` assembled by the
  hyper-reduction on the tangent columns (``galerkin_tangent``); an LSPG or
  collocation step: ``T^T g_c``, ``T^T H_c T`` (Gauss-Newton).

Route A (stored modes ``B``): every hyper-reduction fitted on ``B``. Route B
(``modes=None``): the closure DOFs as features, collocation only
(``CollocatedResidual``); Galerkin then needs the full decode (``FullDecode``,
``O(N)``). Plan: ``notes/rom_time_and_manifold_plan.md``, "M4 design".
"""

from __future__ import annotations

import time
from typing import Any

import scimba
from scimba_jax.rom.manifold.elliptic import (
    FullDecode,
    closure_fit,
    manifold_galerkin_residual,
    pull_back,
    second_order,
)
from scimba_jax.rom.time_snapshots import extend
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "INITIAL",
    "PROJECT_ITERATIONS",
    "ManifoldMetric",
    "ManifoldVectorField",
    "fit_manifold_time",
    "manifold_time_system",
    "project_initial",
]

#: The structures of a time model on a nonlinear manifold.
MANIFOLD_STRUCTURES = ("generic", "gradient_flow")

#: The named initial states (``initial=`` of ``ReducedModel``).
INITIAL = ("encode", "project")

#: Gauss-Newton steps of ``initial="project"``.
PROJECT_ITERATIONS = 4


class ManifoldVectorField(ScimbaPytree):
    """``(t, z, mu) -> -(T^T M_B T)^{-1} T^T rho(phi(z))``, hyper-reduced.

    The interface of :class:`~scimba_jax.rom.dynamics.ReducedVectorField`
    (``residual``, ``__call__``, ``n_entity_programs``). It holds the manifold
    (the model reads it here: its network is held once).

    Args:
        problem: The ``ParametricProblem`` (inner one, no FOM preconditioner).
        hyper_reduction: The fitted hyper-reduction (online view).
        manifold: The trial manifold.
        feature_mass: ``(m, m)``, ``B^T X B`` (route A), or None.
        closure: The ``ClosureDecoder`` of route B (without its network), or None.
    """

    #: No masked unknowns on a manifold (read by ``ReducedTimeScheme``).
    mask = None

    def __init__(
        self,
        problem: Any,
        hyper_reduction: Any,
        manifold: Any,
        feature_mass: Any = None,
        closure: Any = None,
    ):
        self.problem = problem
        self.hyper_reduction = hyper_reduction
        self.manifold = manifold
        self.feature_mass = feature_mass
        self.closure = closure

    @property
    def full_decode(self) -> bool:
        """Whether the model decodes in full (``FullDecode``, ``O(N)``).

        Returns:
            True for the full decode.
        """
        return isinstance(self.hyper_reduction, FullDecode)

    def feature_map(self) -> Any:
        """``phi``: the manifold's feature map, or the closure decoder (route B).

        Returns:
            A :class:`~scimba_jax.rom.manifold.base.FeatureMap`.
        """
        if self.closure is not None:
            return self.closure.with_features(self.manifold.feature_map())
        return self.manifold.feature_map()

    def coordinates(self, z: Any) -> Any:
        """The coordinates the time term is linear in.

        Args:
            z: ``(r,)``.

        Returns:
            ``c = phi(z)`` (``(m,)``), or ``decode(z)`` (``(N,)``) for the full
            decode.
        """
        if self.full_decode:
            return self.manifold.decode(z)
        return self.feature_map()(z)

    def features_and_tangent(self, z: Any) -> tuple:
        """``(c, T)`` at ``z``.

        Args:
            z: ``(r,)``.

        Returns:
            ``((m,), (m, r))``.
        """
        # two calls: measured faster than one jacfwd with has_aux (notes)
        features = self.feature_map()
        return features(z), features.jacobian(z)

    def residual(self, t: Any, z: Any, mu: Any) -> Any:
        """The Galerkin residual ``J^T R = T^T rho(phi(z))``.

        Args:
            t: The time (a scalar or a one-entry array).
            z: ``(r,)``.
            mu: The parameter.

        Returns:
            ``(r,)``.
        """
        p = extend(mu, t)
        if self.full_decode:
            galerkin = manifold_galerkin_residual(
                lambda u: self.problem.residual(p, u),
                self.manifold,
                self.problem.lifting(p),
            )
            return galerkin(z)
        c, tj = self.features_and_tangent(z)
        rho, _ = self.hyper_reduction.galerkin(self.problem, p, c)
        return tj.T @ rho

    def lspg_gradient(self, t: Any, z: Any, mu: Any) -> Any:
        """``T^T g_c``: the gradient of the stationary LSPG problem at ``z``.

        Args:
            t: The time.
            z: ``(r,)``.
            mu: The parameter.

        Returns:
            ``(r,)``.
        """
        p = extend(mu, t)
        if self.full_decode:
            return self.hyper_reduction.system(
                self.problem, "lspg", p, z, self.manifold
            )[0]
        c, tj = self.features_and_tangent(z)
        return tj.T @ self.hyper_reduction.lspg(self.problem, p, c)[0]

    def reduced_mass(self, z: Any) -> Any:
        """``J^T X J = T^T M_B T`` (the full ``J`` for the full decode).

        Args:
            z: ``(r,)``.

        Returns:
            ``(r, r)``.
        """
        if self.full_decode:
            jac = self.manifold.tangent(z).matrix()
            return jac.T @ self.manifold.full_inner_product().apply(jac)
        tj = self.feature_map().jacobian(z)
        return tj.T @ self.feature_mass @ tj

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The reduced right-hand side ``z'``.

        Args:
            t: The time (a scalar or a one-entry array).
            z: ``(r,)``.
            mu: The parameter.

        Returns:
            ``(r,)``.
        """
        p = extend(mu, t)
        if self.full_decode:
            tangent = self.manifold.tangent(z)
            lifting = self.problem.lifting(p)
            u = lifting + self.manifold.decode(z)
            g = tangent.vjp(self.problem.residual(p, u))
            jac = tangent.matrix()
            mass = jac.T @ self.manifold.full_inner_product().apply(jac)
            return -scimba.xp.linalg.solve(mass, g)
        c, tj = self.features_and_tangent(z)
        rho, _ = self.hyper_reduction.galerkin(self.problem, p, c)
        mass = tj.T @ self.feature_mass @ tj
        return -scimba.xp.linalg.solve(mass, tj.T @ rho)

    def n_entity_programs(self) -> int:
        """Entity programs per evaluation (the hyper-reduction's).

        Returns:
            The count.
        """
        return int(self.hyper_reduction.n_entity_programs())


class ManifoldMetric(ScimbaPytree):
    """``(t, z, mu) -> (T^T M_B T)^{-1}``, the metric of a gradient flow on a manifold.

    Args:
        field: The :class:`ManifoldVectorField`.
    """

    def __init__(self, field: ManifoldVectorField):
        self.field = field

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The inverse reduced mass, flattened row-major.

        Args:
            t: The time.
            z: ``(r,)``.
            mu: The parameter.

        Returns:
            ``(r^2,)``.
        """
        return scimba.xp.linalg.inv(self.field.reduced_mass(z)).reshape(-1)


def manifold_time_system(
    field: ManifoldVectorField, projection: str, p: Any, z: Any, base: Any, dt: Any
) -> tuple:
    """One Newton (Galerkin) or Gauss-Newton (LSPG) system of an implicit step in ``z``.

    Args:
        field: The :class:`ManifoldVectorField`.
        projection: ``"galerkin"`` or ``"lspg"``.
        p: The parameter with the time of the step.
        z: ``(r,)``, the iterate.
        base: The base point in :meth:`ManifoldVectorField.coordinates`.
        dt: The time step.

    Returns:
        ``(F (r,), J (r, r))``.
    """
    from scimba_jax.rom.time_scheme import time_system

    hyper = field.hyper_reduction
    if field.full_decode:
        return hyper.system(field.problem, projection, p, z, field.manifold, base, dt)
    c, tj = field.features_and_tangent(z)
    if projection == "galerkin":
        # T^T K_c T assembled on each entity's tangent columns (ECSW, notes)
        rho, k = hyper.galerkin_tangent(field.problem, p, c, tj)
        mass = field.feature_mass
        residual = mass @ (c - base) / dt + rho
        matrix = tj.T @ mass @ tj / dt + k
        return tj.T @ residual, matrix + second_order(field.feature_map(), z, residual)
    residual, matrix = time_system(
        hyper, field.problem, p, c, c - base, dt, field.feature_mass, projection
    )
    return pull_back(field.feature_map(), z, tj, residual, matrix, exact=False)


def project_initial(field: ManifoldVectorField, v: Any, z: Any, n_iter: int) -> Any:
    """``n_iter`` Gauss-Newton steps on ``min_z ||decode(z) - v||_X`` from ``z``.

    Route A: ``w = B^T X v`` once (``O(N)``), then ``T^T (M_B c - w)`` and
    ``T^T M_B T`` (``O(m r^2)`` per step); otherwise the full tangent.

    Args:
        field: The :class:`ManifoldVectorField`.
        v: ``(N,)``, the homogeneous state ``u - lifting``.
        z: ``(r,)``, the start (the encoding).
        n_iter: Number of steps (static).

    Returns:
        ``(r,)``.
    """
    manifold = field.manifold
    x = manifold.full_inner_product()
    if field.feature_mass is not None:
        modes = manifold.feature_modes()
        w = modes.T @ x.apply(v)
        for _ in range(n_iter):
            c, tj = field.features_and_tangent(z)
            gradient = tj.T @ (field.feature_mass @ c - w)
            z = z - scimba.xp.linalg.solve(tj.T @ field.feature_mass @ tj, gradient)
        return z
    for _ in range(n_iter):
        jac = manifold.tangent(z).matrix()
        x_jac = x.apply(jac)
        z = z - scimba.xp.linalg.solve(
            jac.T @ x_jac, x_jac.T @ (manifold.decode(z) - v)
        )
    return z


def check_structure(structure: str) -> None:
    """Refuse the structures a nonlinear manifold does not carry (with the alternative).

    Args:
        structure: The ``structure`` of ``ReducedModel.build``.

    Raises:
        ValueError: For ``hamiltonian``, ``noncanonical`` and ``semilinear``.
    """
    if structure in MANIFOLD_STRUCTURES:
        return
    alternative = {
        "hamiltonian": "a SymplecticPOD basis (basis=), or structure='generic' on "
        "the manifold",
        "noncanonical": "a SymplecticPOD basis (basis=) with theta=, or "
        "structure='generic' on the manifold",
        "semilinear": "structure='generic' on the manifold (the linear part and the "
        "reaction hyper-reduced together), or a basis for the split flows",
    }.get(structure, "structure='generic'")
    raise ValueError(
        f"structure={structure!r} on a nonlinear manifold is not available (the "
        f"pulled-back structure is after M4): use {alternative}"
    )


@scimba.jit
def _training_pieces(manifold: Any, values: Any, lifting: Any) -> tuple:
    """``(z, states, snapshots)``: the encoded snapshots, the states, ``values^T``."""
    return scimba.vmap(manifold.encode)(values), lifting + values, values.T


@scimba.jit
def _feature_mass(manifold: Any) -> Any:
    modes = manifold.feature_modes()
    mass = modes.T @ manifold.full_inner_product().apply(modes)
    return 0.5 * (mass + mass.T)


def fit_manifold_time(
    inner: Any,
    manifold: Any,
    pairs: Any,
    values: Any,
    lifting: Any,
    hyper_reduction: Any,
    projection: str,
    residual_metric: Any,
    proxy_rank: int,
    start: float,
) -> tuple:
    """The field of a time model on a nonlinear manifold, fitted (eager).

    The training states are the true snapshots ``u_jk`` with ``z_jk =
    encode(u_jk)`` (the T1 idiom; the ECSW reads the tangent at ``z_jk``).

    Args:
        inner: The inner ``ParametricProblem``.
        manifold: The nonlinear trial manifold.
        pairs: The ``(mu, t)`` training pairs.
        values: ``(S, N)``, the homogeneous snapshots of the pairs.
        lifting: ``(S, N)``, their liftings.
        hyper_reduction: The ``build`` argument (``"auto"``, ``"ecsw"``,
            ``"deim"``, ``"none"`` or a ``HyperReduction``).
        projection: ``"galerkin"`` or ``"lspg"``.
        residual_metric: The LSPG metric, or None.
        proxy_rank: Route B: the size of the proxy basis of ``closure_fit``.
        start: The ``perf_counter`` of the build.

    Returns:
        ``(field, fitted, t_data, t_fit, z)``, ``z`` the encoded training states.

    Raises:
        ValueError: On a route the manifold does not offer in time (route B
            Galerkin without the full decode, route B ``ResidualDEIM``).
    """
    from scimba_jax.rom.hyperreduction.base import TrainingData
    from scimba_jax.rom.hyperreduction.collocation import CollocatedResidual
    from scimba_jax.rom.nonlinear import (
        _check_manifold_hyper_reduction,
        _check_sampled_manifold,
        _free,
        _hyper_reduction,
        _pointwise_states,
    )
    from scimba_jax.rom.problem import first_item
    from scimba_jax.rom.snapshots import _item

    choice = (
        None
        if isinstance(hyper_reduction, str) and hyper_reduction == "auto"
        else (hyper_reduction)
    )
    hyper = _hyper_reduction(choice, projection, manifold=True)
    _check_manifold_hyper_reduction(hyper)
    if not manifold.decode_is_exact:
        _check_sampled_manifold(manifold, hyper, projection)
    stored = manifold.has_stored_modes
    full = isinstance(hyper, FullDecode)
    if not stored and not full and not isinstance(hyper, CollocatedResidual):
        raise ValueError(
            f"{type(hyper).__name__} on a manifold without stored modes in time: "
            "use projection='lspg' with CollocatedResidual(...) (collocation), or "
            "hyper_reduction='none' (FullDecode, O(N)); the hyper-reduced "
            "Galerkin of this route is after M4"
        )
    z, states, snapshots = _training_pieces(manifold, values, lifting)
    batch = _pointwise_states(inner, pairs, states)
    t_data = time.perf_counter() - start
    if stored:
        data_basis, phi = manifold.feature_basis(), manifold.feature_modes()
    else:
        data_basis, phi = manifold.basis, None
    p0 = _item(pairs, 0)
    data = TrainingData(
        problem=inner,
        basis=data_basis,
        mus=pairs,
        structure=None,
        template=first_item(batch),
        batch=batch,
        scheme=inner.scheme(p0),
        phi=phi,
        free=_free(inner, p0),
        projection=projection,
        norm=residual_metric,
        linear=False,
        states=states,
        state_mus=pairs,
        coefficients=z,
        snapshots=snapshots,
        n_unknowns=manifold.n_reduced,
        manifold=manifold,
        time_mass=None if residual_metric is None else data_basis.full_inner_product(),
    )
    closure = None
    if full or stored:
        fitted = hyper.fit(data)
    else:
        fitted, closure, _ = closure_fit(hyper, data, manifold, proxy_rank)
    if not manifold.decode_is_exact and not fitted.uses_sample(manifold.sample):
        raise ValueError(
            "the hyper-reduction's plan is not the SampledManifold's sample"
        )
    t_fit = time.perf_counter() - start - t_data
    mass = _feature_mass(manifold) if stored and not full else None
    field = ManifoldVectorField(
        inner.without_fom_preconditioner(), fitted.online(), manifold, mass, closure
    )
    return field, fitted, t_data, t_fit, z
