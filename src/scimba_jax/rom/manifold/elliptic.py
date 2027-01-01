"""Elliptic reduced models on a trial manifold: the pieces the model reads.

``u = lifting(mu) + decode(z)``; the Galerkin projection onto the tangent
space is ``J(z)^T R(u) = 0`` and LSPG is ``min_z ||R(u(z))||_{X^{-1}}``.
For a feature manifold ``J = B T(z)``, so ``J^T R = T^T (B^T R)``: the
hyper-reductions fitted on the feature basis ``B`` give ``B^T R`` and its
Jacobian at the feature vector ``phi(z)``, and the chain rule is done here
(:func:`manifold_system`). The unreduced references (full residual, exact
``J``) are :func:`manifold_galerkin_coefficients` and
:func:`manifold_training_states`.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.rom.hyperreduction.base import HyperReduction

__all__ = [
    "FullDecode",
    "closure_fit",
    "manifold_galerkin_residual",
    "manifold_galerkin_coefficients",
    "manifold_system",
    "manifold_training_states",
    "pull_back",
    "second_order",
]


def manifold_galerkin_residual(
    residual: Callable, manifold: Any, offset: Any = None
) -> Callable:
    """``z -> J(z)^T R(offset + decode(z))``, the unreduced Galerkin map ``(r,)``.

    Args:
        residual: ``(N,) -> (N,)``, the FOM residual.
        manifold: The :class:`~scimba_jax.rom.manifold.base.TrialManifold`.
        offset: ``(N,)``, the lifting; zero if None.

    Returns:
        The function.
    """

    def galerkin(x):
        base = 0.0 if offset is None else offset
        u = base + manifold.decode(x)
        return manifold.tangent(x).vjp(residual(u))

    return galerkin


def manifold_galerkin_coefficients(
    residual: Callable,
    manifold: Any,
    offset: Any = None,
    n_newton: int = 1,
    z0: Any = None,
) -> Any:
    """``n_newton`` Newton steps on ``J(z)^T R(offset + decode(z)) = 0`` (unreduced).

    The manifold counterpart of
    :func:`~scimba_jax.rom.reduced_solve.reduced_galerkin_coefficients`: the
    full residual, the exact reduced Jacobian by forward differentiation of
    the ``r``-dimensional map ``z -> J^T R`` (reverse sweep through the
    tangent).

    Args:
        residual: ``(N,) -> (N,)``, the FOM residual.
        manifold: The :class:`~scimba_jax.rom.manifold.base.TrialManifold`.
        offset: ``(N,)``, the lifting; zero if None.
        n_newton: Number of Newton steps (static).
        z0: Starting state; zero if None.

    Returns:
        ``(r,)``.
    """
    r = manifold.n_reduced
    z = scimba.xp.zeros(r) if z0 is None else z0
    galerkin = manifold_galerkin_residual(residual, manifold, offset)
    for _ in range(n_newton):
        z = z - scimba.xp.linalg.solve(scimba.jacfwd(galerkin)(z), galerkin(z))
    return z


def _iterates_body(problem: Any, manifold: Any, mu: Any, n_iterates: int) -> Any:
    """``(n_iterates, r)``: unreduced manifold Newton from ``z = 0`` (``z_0`` first)."""
    lifting = problem.lifting(mu)
    out = [scimba.xp.zeros(manifold.n_reduced, dtype=lifting.dtype)]
    for _ in range(n_iterates - 1):
        out.append(
            manifold_galerkin_coefficients(
                lambda u: problem.residual(mu, u), manifold, lifting, 1, out[-1]
            )
        )
    return scimba.xp.stack(out)


_iterates = scimba.jit(
    lambda problem, manifold, mus, n: scimba.vmap(
        lambda mu: _iterates_body(problem, manifold, mu, n)
    )(mus),
    static_argnums=(3,),
)


@scimba.jit
def _decoded(problem: Any, manifold: Any, mus: Any, z: Any) -> Any:
    return scimba.vmap(lambda mu, x: problem.lifting(mu) + manifold.decode(x, mu))(
        mus, z
    )


def manifold_training_states(
    problem: Any,
    manifold: Any,
    mus: Any,
    snapshots: Any,
    n_iterates: int = 3,
) -> tuple:
    """The states a hyper-reduction is fitted on, for a manifold (eager).

    Per training parameter: the encoded then decoded snapshot
    ``decode(encode(u_j))`` and the first ``n_iterates`` iterates of the
    unreduced manifold Galerkin Newton from ``z = 0`` (the lifting included).

    Args:
        problem: The ``ParametricProblem``.
        manifold: The trial manifold.
        mus: The training parameters, stacked (``Ns``).
        snapshots: The homogeneous snapshots ``(N, Ns)`` (``Snapshots`` or array).
        n_iterates: Newton iterates per parameter (0: encoded snapshots only).

    Returns:
        ``(states (S, N), state_mus (S, ...), coefficients (S, r))``,
        ``S = Ns (1 + n_iterates)``.

    Raises:
        ValueError: When the snapshots do not match the parameters.
    """
    values = getattr(snapshots, "values", snapshots)
    n_mu = int(scimba.tree_util.tree_leaves(mus)[0].shape[0])
    if int(values.shape[1]) != n_mu:
        raise ValueError(f"{values.shape[1]} snapshots for {n_mu} training parameters")
    pieces = [manifold.coefficients(values).T]
    if n_iterates:
        its = _iterates(problem, manifold, mus, int(n_iterates))
        pieces += [its[:, k] for k in range(its.shape[1])]
    z = scimba.xp.concatenate(pieces)
    copies = len(pieces)
    state_mus = scimba.tree_util.tree_map(
        lambda x: scimba.xp.concatenate([x] * copies), mus
    )
    return _decoded(problem, manifold, state_mus, z), state_mus, z


def manifold_system(
    hyper_reduction: Any, problem: Any, features: Any, projection: str, mu: Any, z: Any
) -> tuple:
    """The reduced residual and its (Gauss-Newton) Jacobian in ``z`` (unscaled).

    Galerkin: ``F(z) = T^T rho(phi(z))`` with ``(rho, K) = B^T R, B^T A B``
    from the hyper-reduction at the features, and the exact
    ``dF/dz = T^T K T + sum_s rho_s d^2 phi_s / dz^2``. LSPG: ``g = T^T g_c``,
    ``H = T^T H_c T`` from the hyper-reduction's Gauss-Newton system.

    Args:
        hyper_reduction: A hyper-reduction fitted on the feature basis.
        problem: The ``ParametricProblem``.
        features: The :class:`~scimba_jax.rom.manifold.base.FeatureMap`.
        projection: ``"galerkin"`` or ``"lspg"``.
        mu: The parameter.
        z: ``(r,)``.

    Returns:
        ``(F (r,), J (r, r))``.
    """
    if isinstance(hyper_reduction, FullDecode):
        return hyper_reduction.system(problem, projection, mu, z, features)
    c = features(z)
    t = features.jacobian(z)
    if projection == "galerkin":
        rho, k = hyper_reduction.galerkin_tangent(problem, mu, c, t)
        return t.T @ rho, k + second_order(features, z, rho)
    g, h = hyper_reduction.lspg(problem, mu, c)
    return pull_back(features, z, t, g, h, exact=False)


def pull_back(
    features: Any, z: Any, tangent: Any, residual: Any, matrix: Any, exact: bool
) -> tuple:
    """A system in the features pulled back to ``z`` by ``T = d phi / dz``.

    ``(T^T F_c, T^T K_c T [+ sum_s F_c,s d^2 phi_s / dz^2])``.

    Args:
        features: The :class:`~scimba_jax.rom.manifold.base.FeatureMap` ``phi``.
        z: ``(r,)``.
        tangent: ``T = d phi / dz`` at ``z``, ``(m, r)``.
        residual: ``F_c``, ``(m,)``: the residual (or gradient) in the features.
        matrix: ``K_c``, ``(m, m)``: its Jacobian (or Gauss-Newton matrix).
        exact: Add the second-order term (the exact Newton matrix of a
            Galerkin residual); False for a Gauss-Newton matrix.

    Returns:
        ``(F (r,), J (r, r))``.
    """
    out = tangent.T @ matrix @ tangent
    if exact:
        out = out + second_order(features, z, residual)
    return tangent.T @ residual, out


def second_order(features: Any, z: Any, residual: Any) -> Any:
    """``sum_s F_c,s d^2 phi_s / dz^2``: the second-order term of the exact Newton.

    Args:
        features: The :class:`~scimba_jax.rom.manifold.base.FeatureMap` ``phi``.
        z: ``(r,)``.
        residual: ``F_c``, ``(m,)``.

    Returns:
        ``(r, r)``.
    """
    return scimba.jacfwd(lambda x: features.jacobian(x).T @ residual)(z)


class FullDecode(HyperReduction):
    """No hyper-reduction: the full decode and the full residual at every iteration.

    Allowed on every manifold, never refused: the online cost is ``O(N)`` (the
    decoded field, the FOM residual and the tangent, all of the full size), and
    the model report says so. It is the reference the sampled routes are
    measured against, and the only option for a decoder that cannot evaluate
    single DOFs.

    The Galerkin system is the exact ``J^T R`` and its Jacobian by forward
    differentiation; LSPG is the Gauss-Newton system of ``||R||_{X^{-1}}``.

    Args:
        norm: The LSPG residual metric: an ``InnerProduct`` ``X`` (``Y = X^{-1}``) or a
            ``PreconditionedMetric`` (``Y = P^T P``); the L2 mass of the spaces if None.
    """

    def __init__(self, norm: Any = None):
        self.norm = norm
        self._fitted = False

    def fit(self, data: Any) -> "FullDecode":
        """Nothing to fit (the manifold is read online, once, from the model).

        Args:
            data: The training data.

        Returns:
            The fitted copy.
        """
        out = FullDecode(data.norm if data.norm is not None else self.norm)
        out._fitted = True
        return out

    def system(
        self,
        problem: Any,
        projection: str,
        mu: Any,
        z: Any,
        manifold: Any,
        base: Any = None,
        dt: Any = None,
    ) -> tuple:
        """``(F (r,), J (r, r))`` of the full-size residual (unscaled).

        Args:
            problem: The ``ParametricProblem``.
            projection: ``"galerkin"`` or ``"lspg"``.
            mu: The parameter.
            z: ``(r,)``.
            manifold: The trial manifold (the online model carries it in the
                place of the feature map).
            base: ``(N,)``, the homogeneous base point of an implicit time step
                (then the residual is ``X (v - base) / dt + R(lifting + v)``,
                ``v = decode(z)``), or None (stationary).
            dt: The time step of ``base``.

        Returns:
            The reduced residual (the gradient, for LSPG) and its (Gauss-Newton)
            Jacobian.
        """
        lifting = problem.lifting(mu)

        if base is None:

            def residual(u):
                return problem.residual(mu, u)

        else:
            mass = manifold.full_inner_product()

            def residual(u):
                return mass.apply(u - lifting - base) / dt + problem.residual(mu, u)

        if projection == "galerkin":
            galerkin = manifold_galerkin_residual(residual, manifold, lifting)
            return galerkin(z), scimba.jacfwd(galerkin)(z)
        from scimba_jax.rom.hyperreduction.operator_eim import l2_product

        norm = l2_product(manifold.spaces) if self.norm is None else self.norm
        value, jvp = scimba.linearize(residual, lifting + manifold.decode(z))
        tangent = manifold.tangent(z).matrix()
        a_j = scimba.vmap(jvp, in_axes=1, out_axes=1)(tangent)
        # A^T Y B = dual_right(A)^T dual_left(B): the solve for an inner
        # product (left = identity), one application of P for a preconditioner.
        left_aj, w_aj = norm.dual_pair(a_j)
        return w_aj.T @ norm.dual_left(value), w_aj.T @ left_aj

    def n_entity_programs(self) -> int:
        """Not a sampled count: every entity is read.

        Returns:
            -1.
        """
        return -1

    def report(self) -> dict:
        """What the model report says of the cost.

        Returns:
            A dict.
        """
        out = {
            "hyper_reduction": "none (full decode)",
            "online_cost": "O(N): the full decode, residual and tangent",
        }
        if self.norm is not None:
            out["residual_metric"] = self.norm.describe()
            out["online_cost"] += (
                "; the residual metric is applied online at every iteration "
                f"({self.norm.describe()}: to the residual and the r tangent columns)"
            )
        return out


def _proxy_basis(manifold: Any, coefficients: Any, rank: int) -> Any:
    """A POD of the decoded training states and of the tangents there (eager)."""
    from scimba_jax.rom.basis import POD

    decoded = manifold.reconstruct(coefficients.T)  # (N, S)
    tangents = scimba.vmap(lambda x: manifold.tangent(x).matrix())(coefficients)
    columns = scimba.xp.concatenate(
        [decoded, tangents.transpose(1, 0, 2).reshape(decoded.shape[0], -1)], axis=1
    )
    spaces = manifold.spaces
    k = min(int(rank), int(columns.shape[1]))
    return POD(r=k, space=spaces[0] if len(spaces) == 1 else list(spaces)).build(
        columns
    )


def closure_fit(hyper: Any, data: Any, manifold: Any, proxy_rank: int = 16) -> tuple:
    """A hyper-reduction fitted for a manifold with ``modes=None`` (eager).

    ``B = Id``: a sample of entities is chosen by the existing fitter on a
    *proxy basis* (a POD of the decoded training states and of the tangents
    ``J(z_k)``, the span a Galerkin test function lives in), then re-read on
    the selection ``E_C`` of the sample's closure DOFs (``hyper.retarget``).
    ``J^T R = sum_e J^T R_e`` and ``R_e`` lives on the closure of ``e``, so the
    quadrature ``sum_{e in E} w_e E_C^T R_e`` with the decoded closure
    ``E_C^T u(z)`` as features is the hyper-reduced ``J^T R``: the
    :class:`~scimba_jax.rom.manifold.base.FeatureMap` is
    :class:`~scimba_jax.rom.manifold.networks.ClosureDecoder` (``decode_at``;
    the model completes it with the manifold's own network).

    Args:
        hyper: An unfitted ``EmpiricalQuadrature`` or ``ResidualDEIM``.
        data: The training data (``coefficients`` hold the training ``z``).
        manifold: The manifold with ``modes=None``.
        proxy_rank: Number of modes of the proxy basis.

    Returns:
        ``(fitted hyper-reduction, ClosureDecoder, proxy basis)``.
    """
    import dataclasses

    from scimba_jax.rom.manifold.base import closure_indices
    from scimba_jax.rom.manifold.networks import ClosureDecoder

    proxy = _proxy_basis(manifold, data.coefficients, proxy_rank)
    proxy_data = dataclasses.replace(
        data, basis=proxy, phi=proxy.full_modes(), n_unknowns=manifold.n_reduced
    )
    first = hyper.fit(proxy_data)
    rows = closure_indices(data.scheme, first.plan, manifold.n)
    index = np.unique(np.concatenate([r.reshape(-1) for r in rows]))
    selection = np.zeros((manifold.n, index.size))
    selection[index, np.arange(index.size)] = 1.0
    closure_data = dataclasses.replace(proxy_data, phi=scimba.xp.asarray(selection))
    fitted = first.retarget(closure_data)
    scale = None if manifold.free is None else manifold.free[index]
    return fitted, ClosureDecoder(None, index, scale), proxy
