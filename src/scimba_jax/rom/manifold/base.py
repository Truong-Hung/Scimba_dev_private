"""The trial manifold: a map ``z -> u`` and what a reduced model reads of it.

A reduced model searches ``u = lifting(mu) + decode(z, mu)``. The interface
of the plan (3.1) is ``decode``, ``encode``, ``tangent`` (``J(z) = d decode /
dz``, an operator with ``r`` columns) and ``decode_at`` (the DOFs of the
sampled entities only).

Every manifold of phase M1 is a *feature manifold*: ``decode(z) = B phi(z)``
with fixed modes ``B`` (``N x m``) and a feature map ``phi : R^r -> R^m``
(identity for a basis, ``[x; x_i x_j]`` for the quadratic closure; the last
layer of an autoencoder in phase M2). The reduced Galerkin residual then is
``J(z)^T R = T(z)^T (B^T R)`` with ``T = d phi / dz``: the existing
hyper-reductions, fitted on the *feature basis* ``B``, give ``B^T R`` and its
Jacobian, and only the small algebra with ``T`` is new.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.rom.basis import ReducedBasis
from scimba_jax.rom.hyperreduction.base import closure_state, sampled_modes
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef

__all__ = [
    "FeatureManifold",
    "FeatureMap",
    "IdentityFeatures",
    "SpaceBasis",
    "FeatureTangent",
    "ManifoldTangent",
    "TrialManifold",
    "resolve_manifold",
]


class ManifoldTangent:
    """The tangent operator ``J(z)`` of a map, by forward and reverse differentiation.

    Args:
        fun: ``z -> u``.
        z: ``(r,)``, the point.
    """

    def __init__(self, fun: Callable, z: Any):
        self.value, self._jvp = scimba.linearize(fun, z)
        self._pull = scimba.vjp(fun, z)[1]
        self.n_reduced = int(z.shape[0])

    def jvp(self, dz: Any) -> Any:
        """``J dz``.

        Args:
            dz: ``(r,)``.

        Returns:
            ``(N,)``.
        """
        return self._jvp(dz)

    def vjp(self, w: Any) -> Any:
        """``J^T w``.

        Args:
            w: ``(N,)``.

        Returns:
            ``(r,)``.
        """
        return self._pull(w)[0]

    def matrix(self) -> Any:
        """The ``r`` columns, ``(N, r)``.

        Returns:
            ``J``.
        """
        eye = scimba.xp.eye(self.n_reduced, dtype=self.value.dtype)
        return scimba.vmap(self._jvp, in_axes=0, out_axes=1)(eye)


class FeatureTangent:
    """``J = B T(z)``: the tangent of a feature manifold, from its small ``T``.

    Args:
        modes: ``(N, m)``, ``B``.
        jac: ``(m, r)``, ``d phi / dz``.
    """

    def __init__(self, modes: Any, jac: Any):
        self.modes, self.jac = modes, jac
        self.n_reduced = int(jac.shape[1])

    def jvp(self, dz: Any) -> Any:
        """``B T dz``.

        Args:
            dz: ``(r,)``.

        Returns:
            ``(N,)``.
        """
        return self.modes @ (self.jac @ dz)

    def vjp(self, w: Any) -> Any:
        """``T^T B^T w``.

        Args:
            w: ``(N,)``.

        Returns:
            ``(r,)``.
        """
        return self.jac.T @ (self.modes.T @ w)

    def matrix(self) -> Any:
        """``B T``.

        Returns:
            ``(N, r)``.
        """
        return self.modes @ self.jac


class TrialManifold(ScimbaPytree):
    """Base class of the trial manifolds (see the module docstring).

    A manifold also answers the questions a reduced basis answers
    (``spaces``, ``n``, ``reconstruct``, ``coefficients``,
    ``full_inner_product``), so that a
    :class:`~scimba_jax.rom.field.ReducedField` can be built on it.

    Subclasses hold ``basis`` (the reduced basis that gives the FE/DG spaces
    and the inner product) and implement :meth:`decode` and :meth:`encode`.
    """

    basis: Any

    #: Whether :meth:`decode` is the model itself (False: a reconstruction of
    #: a decoder known on a sample only, ``SampledManifold``; the builders
    #: refuse the routes that would solve with it).
    decode_is_exact = True

    # -- sizes ----------------------------------------------------------------
    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns ``r``.

        Returns:
            ``r``.
        """
        return int(self.basis.n_reduced)

    @property
    def n(self) -> int:
        """Number of full DOFs ``N``.

        Returns:
            ``N``.
        """
        return int(self.basis.n)

    @property
    def spaces(self) -> tuple:
        """The FE/DG spaces the field lives in.

        Returns:
            A tuple.
        """
        return self.basis.spaces

    def full_inner_product(self) -> Any:
        """The ``X`` on the full DOFs (the basis').

        Returns:
            The inner product.
        """
        return self.basis.full_inner_product()

    def reduced_mask(self) -> Any:
        """The mask of the reduced unknowns (the basis'), or None.

        Returns:
            ``(r,)`` or None.
        """
        return self.basis.reduced_mask()

    # -- the map --------------------------------------------------------------
    def decode(self, z: Any, mu: Any = None) -> Any:
        """The homogeneous part ``u - lifting`` for the reduced state ``z``.

        Args:
            z: ``(r,)``.
            mu: The parameter (unused by the manifolds of phase M1).

        Returns:
            ``(N,)``.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def encode(self, u: Any, mu: Any = None) -> Any:
        """The reduced state of a homogeneous field.

        Args:
            u: ``(N,)``, ``u - lifting``.
            mu: The parameter (unused by the manifolds of phase M1).

        Returns:
            ``(r,)``.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def tangent(self, z: Any, mu: Any = None) -> Any:
        """``J(z) = d decode / dz`` as an operator (``jvp``, ``vjp``, ``matrix``).

        Args:
            z: ``(r,)``.
            mu: The parameter.

        Returns:
            A :class:`ManifoldTangent`.
        """
        return ManifoldTangent(lambda x: self.decode(x, mu), z)

    def decode_at(self, z: Any, rows: Any, mu: Any = None) -> Any:
        """The decoded DOFs of the sampled closure only.

        Args:
            z: ``(r,)``.
            rows: What :meth:`sample_rows` returned.
            mu: The parameter.

        Returns:
            Per space ``(c, k, o)`` (the layout of ``pointwise.sampled_state``).

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def sample_rows(self, scheme: Any, plan: Any) -> Any:
        """The decoder rows :meth:`decode_at` needs on a sample's closure (offline).

        Args:
            scheme: A concrete scheme of the problem.
            plan: The ``SamplePlan`` of the sample.

        Returns:
            Opaque rows of the decoder.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def project(self, u: Any, mu: Any = None) -> Any:
        """``decode(encode(u))``.

        Args:
            u: ``(N,)``.
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        return self.decode(self.encode(u, mu), mu)

    # -- what a ReducedField reads of a basis ---------------------------------
    def reconstruct(self, a: Any) -> Any:
        """``decode`` of one state ``(r,)`` or of the columns of ``(r, m)``.

        Args:
            a: ``(r,)`` or ``(r, m)``.

        Returns:
            ``(N,)`` or ``(N, m)``.
        """
        if a.ndim == 1:
            return self.decode(a)
        return scimba.vmap(self.decode, in_axes=1, out_axes=1)(a)

    def coefficients(self, u: Any) -> Any:
        """``encode`` of one field ``(N,)`` or of the columns of ``(N, m)``.

        Args:
            u: ``(N,)`` or ``(N, m)``.

        Returns:
            ``(r,)`` or ``(r, m)``.
        """
        if u.ndim == 1:
            return self.encode(u)
        return scimba.vmap(self.encode, in_axes=1, out_axes=1)(u)

    def projection_error(self, u: Any, relative: bool = False) -> Any:
        """``||u - decode(encode(u))||_X`` (divided by ``||u||_X`` if relative).

        Args:
            u: ``(N,)`` or ``(N, m)``.
            relative: Divide by ``||u||_X``.

        Returns:
            A scalar, or ``(m,)``.
        """
        ip = self.full_inner_product()
        error = ip.norm(u - self.reconstruct(self.coefficients(u)))
        return error / ip.norm(u) if relative else error


class FeatureMap(ScimbaPytree):
    """A feature map ``phi : R^r -> R^m`` (subclasses implement ``__call__``)."""

    def __call__(self, z: Any) -> Any:
        """``phi(z)``.

        Args:
            z: ``(r,)``.

        Returns:
            ``(m,)``.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def jacobian(self, z: Any) -> Any:
        """``T(z) = d phi / dz`` by forward differentiation.

        Args:
            z: ``(r,)``.

        Returns:
            ``(m, r)``.
        """
        return scimba.jacfwd(self)(z)

    def at(self, z: Any, index: Any) -> Any:
        """``phi(z)`` at the entries ``index`` (the full ``phi`` then a gather here).

        A map that can evaluate only these entries (an MLP: the rows of its
        last layer) overrides this method; this default costs ``O(n)``.

        Args:
            z: ``(r,)``.
            index: ``(q,)`` integer entries of ``phi``.

        Returns:
            ``(q,)``.
        """
        return self(z)[index]


class IdentityFeatures(FeatureMap):
    """``phi(z) = z``."""

    def __call__(self, z: Any) -> Any:
        """The identity.

        Args:
            z: ``(r,)``.

        Returns:
            ``z``.
        """
        return z

    def jacobian(self, z: Any) -> Any:
        """The identity matrix.

        Args:
            z: ``(r,)``.

        Returns:
            ``(r, r)``.
        """
        return scimba.xp.eye(z.shape[0], dtype=z.dtype)


class SpaceBasis(ScimbaPytree):
    """The spaces and the inner product of a manifold that stores no modes.

    What a :class:`FeatureManifold` with ``modes=None`` (``B = Id``) puts in
    its ``basis`` slot: the FE/DG spaces, ``X`` and the number of DOFs, never
    an ``(N, N)`` matrix.

    Args:
        space: The FE/DG variables, or the list of a multi-space scheme.
        inner_product: ``X`` on the full DOFs; the L2 mass of the spaces if None.
    """

    def __init__(self, space: Any, inner_product: Any = None):
        spaces = tuple(space) if isinstance(space, (list, tuple)) else (space,)
        self.space_ref = StaticRef(spaces)
        if inner_product is None:
            from scimba_jax.rom.hyperreduction.operator_eim import l2_product

            inner_product = l2_product(spaces)
        self.inner_product = inner_product

    @property
    def spaces(self) -> tuple:
        """The FE/DG spaces.

        Returns:
            A tuple.
        """
        return self.space_ref.value

    @property
    def n(self) -> int:
        """Number of full DOFs ``N``.

        Returns:
            ``N``.
        """
        return int(sum(int(np.prod(s.dofsl.shape)) for s in self.spaces))

    def full_inner_product(self) -> Any:
        """``X``.

        Returns:
            The inner product.
        """
        return self.inner_product

    def reduced_mask(self) -> Any:
        """No mask.

        Returns:
            None.
        """
        return None


class FeatureManifold(TrialManifold):
    """``decode(z) = B phi(z)``: ONE class for every manifold of the phase.

    ``phi : R^r -> R^n`` is a feature map, or any scimba network (wrapped in
    :class:`~scimba_jax.rom.manifold.networks.NetworkFeatures`), and ``B`` the
    fixed modes:

    - ``modes`` a reduced basis, or an ``(N, n)`` array with ``space=``: POD
      (``phi`` the identity), POD + closure, POD + network. The
      hyper-reductions are fitted on ``B`` (the M1 route).
    - ``modes=None``: ``B = Id``, ``n = N``, never materialised. ``phi`` maps
      to the FE DOFs (a full autoencoder). Hyper-reduction goes through
      :meth:`decode_at`, which evaluates only the sampled DOFs when ``phi``
      can (an MLP: the rows of its last layer); otherwise through the full
      decode, an ``O(N)`` online cost the model report states.

    Writing rule: put in ``B`` everything linear and fixed at the end of the
    decoder (a closure ``Phi z + Phibar g(z)`` is ``B = [Phi | Phibar]``,
    ``phi = [z; g(z)]``), keep ``phi`` small. ``B = Id`` and ``phi = Phi z +
    Phibar g(z)`` decodes the same field but makes ``phi`` of size ``N`` and
    loses the hyper-reduction on ``B``.

    Subclasses (:class:`~scimba_jax.rom.manifold.linear.LinearManifold`,
    :class:`~scimba_jax.rom.manifold.closure.PODClosureManifold`) are thin
    constructors that fix ``phi`` and ``B``.

    Args:
        phi: A :class:`FeatureMap`, or a network ``z -> phi(z)``.
        modes: A reduced basis, an ``(N, n)`` array (then ``space`` is
            required), or None for ``B = Id``.
        space: The FE/DG variables (required with an array or None ``modes``).
        inner_product: ``X`` on the full DOFs; the L2 mass if None.
        r: Number of reduced unknowns; the number of modes for an identity
            ``phi``, required otherwise.
        encoder: A network ``E_theta`` (input: ``Phi^T X u`` with modes, ``u``
            without), or None for the exact linear encoder ``Phi^T X u``.
        free: ``(N,)``, 1 on the free DOFs, for ``modes=None`` (the decoded
            field is zero on the Dirichlet DOFs); None leaves it to ``phi``.

    Raises:
        ValueError: On missing ``space`` or ``r``, or a ``free`` with modes.
    """

    encoder: Any = None
    free: Any = None
    n_unknowns: Any = None

    def __init__(
        self,
        phi: Any,
        modes: Any = None,
        *,
        space: Any = None,
        inner_product: Any = None,
        r: int | None = None,
        encoder: Any = None,
        free: Any = None,
    ):
        from scimba_jax.rom.basis import StructuredReducedBasis

        self.phi = as_feature_map(phi, r)
        if modes is None:
            if space is None:
                raise ValueError("FeatureManifold(modes=None) needs space=")
            self.basis = SpaceBasis(space, inner_product)
        elif isinstance(modes, (ReducedBasis, StructuredReducedBasis)):
            self.basis = modes
        else:
            if space is None:
                raise ValueError("FeatureManifold(modes=array) needs space=")
            spaces = tuple(space) if isinstance(space, (list, tuple)) else (space,)
            if inner_product is None:
                from scimba_jax.rom.hyperreduction.operator_eim import l2_product

                inner_product = l2_product(spaces)
            self.basis = ReducedBasis(
                modes, inner_product, space=spaces[0] if len(spaces) == 1 else spaces
            )
        if modes is not None and free is not None:
            raise ValueError("free= is for modes=None (the modes carry the zeros)")
        if r is None:
            if not isinstance(self.phi, IdentityFeatures):
                raise ValueError("give r= (the size of z) with this phi")
            r = int(self.basis.n_reduced)
        self.n_unknowns = int(r)
        self.encoder = encoder
        self.free = free
        self.has_modes = modes is not None

    # -- sizes ----------------------------------------------------------------
    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns ``r``.

        Returns:
            ``r``.
        """
        if self.n_unknowns is not None:
            return int(self.n_unknowns)
        return super().n_reduced

    @property
    def has_stored_modes(self) -> bool:
        """Whether ``B`` is a stored matrix (False: ``B = Id``, never built).

        Returns:
            True for a stored ``B``.
        """
        return bool(getattr(self, "has_modes", True))

    def feature_map(self) -> "FeatureMap":
        """``phi`` as a small pytree callable (no array of the full size).

        The online programs take this object, not the manifold: it holds what
        ``phi`` reads (nothing for the quadratic features, the weights of a
        network) and never the modes ``B``.

        Returns:
            A :class:`FeatureMap`.
        """
        return self.phi

    def features(self, z: Any) -> Any:
        """``phi(z)``, ``(n,)``.

        Args:
            z: ``(r,)``.

        Returns:
            The features.
        """
        return self.feature_map()(z)

    def feature_modes(self) -> Any:
        """``B``, ``(N, n)``.

        Returns:
            The modes of the features.

        Raises:
            ValueError: When ``modes=None`` (``B = Id`` is never built).
        """
        if not self.has_stored_modes:
            raise ValueError("modes=None: B = Id is never materialised")
        return self.basis.full_modes()

    @property
    def n_features(self) -> int:
        """``n``: the size of ``phi(z)`` (``N`` for ``modes=None``).

        Returns:
            The number of features.
        """
        if not self.has_stored_modes:
            return self.n
        return int(self.feature_modes().shape[1])

    def feature_jacobian(self, z: Any) -> Any:
        """``T(z) = d phi / dz``, ``(n, r)``.

        Args:
            z: ``(r,)``.

        Returns:
            The Jacobian of the features.
        """
        return self.feature_map().jacobian(z)

    def decode(self, z: Any, mu: Any = None) -> Any:
        """``B phi(z)`` (``free * phi(z)`` for ``modes=None``).

        Args:
            z: ``(r,)``.
            mu: Unused.

        Returns:
            ``(N,)``.
        """
        if not self.has_stored_modes:
            out = self.features(z)
            return out if self.free is None else self.free * out
        return self.feature_modes() @ self.features(z)

    def encode(self, u: Any, mu: Any = None) -> Any:
        """``E_theta(Phi^T X u)`` (``E_theta(u)`` without modes), or ``Phi^T X u``.

        Args:
            u: ``(N,)``, ``u - lifting``.
            mu: Unused.

        Returns:
            ``(r,)``.

        Raises:
            ValueError: Without an encoder when ``modes=None``, or when the
                exact linear encoder does not give ``r`` entries.
        """
        if not self.has_stored_modes:
            if self.encoder is None:
                raise ValueError("modes=None: give an encoder (E_theta: u -> z)")
            return self.encoder(u)
        c = self.basis.coefficients(u)
        if self.encoder is not None:
            return self.encoder(c)
        if int(c.shape[0]) != self.n_reduced:
            raise ValueError(
                f"the linear encoder gives {c.shape[0]} coefficients for "
                f"r={self.n_reduced}: give an encoder"
            )
        return c

    def tangent(self, z: Any, mu: Any = None) -> Any:
        """``J = B T(z)`` (a :class:`FeatureTangent`); by autodiff without modes.

        Args:
            z: ``(r,)``.
            mu: Unused.

        Returns:
            A :class:`FeatureTangent` or a :class:`ManifoldTangent`.
        """
        if not self.has_stored_modes:
            return super().tangent(z, mu)
        return FeatureTangent(self.feature_modes(), self.feature_jacobian(z))

    def sample_rows(self, scheme: Any, plan: Any) -> Any:
        """The rows of ``B`` on the closure of the sample (flat DOFs without modes).

        Args:
            scheme: A concrete scheme.
            plan: The ``SamplePlan``.

        Returns:
            One ``(c, k, o, n)`` array per space; without modes one ``(c, k,
            o)`` integer array of flat DOF indices.
        """
        if self.has_stored_modes:
            return sampled_modes(scheme, plan, self.feature_modes())
        return closure_indices(scheme, plan, self.n)

    def decode_at(self, z: Any, rows: Any, mu: Any = None) -> Any:
        """``B phi(z)`` on the closure of the sample.

        With modes: the rows of ``B`` only. Without: ``phi`` evaluated at the
        sampled DOFs (``phi.at``: the rows of the last layer of an MLP).

        Args:
            z: ``(r,)``.
            rows: What :meth:`sample_rows` returned.
            mu: Unused.

        Returns:
            Per space ``(c, k, o)``.
        """
        if self.has_stored_modes:
            return closure_state(rows, self.features(z))
        out = []
        for idx in rows:
            flat = np.asarray(idx).reshape(-1)
            values = self.phi.at(z, flat)
            if self.free is not None:
                values = values * self.free[flat]
            out.append(values.reshape(idx.shape))
        return tuple(out)

    def feature_basis(self) -> ReducedBasis:
        """``B`` as a reduced basis (the object a hyper-reduction is fitted on).

        Its columns are not orthonormal: only ``full_modes()``, ``spaces`` and
        the inner product are read by the hyper-reductions.

        Returns:
            A :class:`~scimba_jax.rom.basis.ReducedBasis` of ``n`` modes.
        """
        spaces = self.spaces
        return ReducedBasis(
            self.feature_modes(),
            self.full_inner_product(),
            space=spaces[0] if len(spaces) == 1 else spaces,
        )

    @property
    def is_linear(self) -> bool:
        """Whether this is exactly a reduced basis (identity ``phi``, no encoder).

        Returns:
            True for the linear manifold of a basis.
        """
        return (
            self.has_stored_modes
            and isinstance(self.phi, IdentityFeatures)
            and self.encoder is None
            and isinstance(self.basis, ReducedBasis | _structured())
        )


def _structured() -> type:
    from scimba_jax.rom.basis import StructuredReducedBasis

    return StructuredReducedBasis


def as_feature_map(phi: Any, r: int | None = None) -> FeatureMap:
    """``phi`` itself if it is a feature map, else wrapped as a network's.

    Args:
        phi: A :class:`FeatureMap` or a callable pytree ``z -> phi(z)``.
        r: The size of ``z`` (recorded by the wrapper).

    Returns:
        A :class:`FeatureMap`.
    """
    if isinstance(phi, FeatureMap):
        return phi
    from scimba_jax.rom.manifold.networks import NetworkFeatures

    return NetworkFeatures(phi, r)


def closure_indices(scheme: Any, plan: Any, n: int) -> tuple:
    """The flat DOF index of every closure entry of a sample, per space ``(c, k, o)``.

    Args:
        scheme: A concrete scheme.
        plan: The ``SamplePlan``.
        n: Number of full DOFs.

    Returns:
        One integer numpy array ``(c, k, o)`` per space.
    """
    flat = np.arange(n, dtype=float)[:, None]
    return tuple(
        np.rint(np.asarray(m)[..., 0]).astype(int)
        for m in sampled_modes(scheme, plan, scimba.xp.asarray(flat))
    )


def resolve_manifold(basis: Any, manifold: Any) -> tuple:
    """``(basis, manifold)`` of a model's ``basis=`` / ``manifold=`` arguments.

    ``basis=`` is the shortcut of ``LinearManifold(basis)``: a linear
    manifold (given as ``manifold=`` or in the ``basis`` slot) is replaced by
    its basis, so the model takes exactly the path of a basis (bitwise
    unchanged); a nonlinear manifold is kept and its ``basis`` is the one
    that gives the spaces.

    Args:
        basis: A reduced basis, a manifold, or None.
        manifold: A manifold, or None.

    Returns:
        ``(basis, manifold)``, ``manifold`` None for the linear case.

    Raises:
        ValueError: When both are given, or none.
    """
    if isinstance(basis, TrialManifold):
        basis, manifold = None, basis if manifold is None else manifold
    if basis is not None and manifold is not None:
        raise ValueError("give a basis or a manifold, not both")
    if manifold is None:
        if basis is None:
            raise ValueError("give a basis or a manifold")
        return basis, None
    from scimba_jax.rom.manifold.linear import LinearManifold

    if isinstance(manifold, LinearManifold) or (
        type(manifold) is FeatureManifold and manifold.is_linear
    ):
        return manifold.basis, None
    return manifold.basis, manifold
