"""What a parametric problem is: linear in ``u`` or not, where ``mu`` enters.

:func:`detect` decides from probes (random states, the given parameters)
and verifies every decision exactly:

- linear in ``u``: the tangents ``D`` at random DOFs equal those at zero;
  verified by ``R(u) = r(N_0) + A(D_0) u`` on the free DOFs at a random ``u``;
- the operator assembled from ``D`` is the scheme's Jacobian (a random
  direction), the residual assembled from ``N`` is the scheme's residual;
- ``mu`` in the operator (``D`` moves), in the right-hand side (``N`` at the
  zero DOFs moves: the source, the boundary data or the operator acting on
  the lifting), in the lifting;
- the constant part: the entries of ``D`` and ``N`` that do not move;
- affine in ``mu``: the spectrum of the moving part over the parameters
  drops to round-off, and a held-out parameter is interpolated exactly (a
  spectrum that drops while the held-out parameter is missed is a training
  set too small for a non-affine coefficient: not affine).

A structural decision whose verification fails raises :class:`DetectionError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.pointwise import (
    KINDS,
    assemble_from_flux,
    assemble_from_tangents,
)
from scimba_jax.rom.hyperreduction.collateral import CollateralBasis
from scimba_jax.rom.hyperreduction.operator_eim import (
    CONSTANT_RTOL,
    EXACT_RTOL,
    PARTS,
    kind_vector,
    segments,
)
from scimba_jax.rom.problem import pointwise_batch
from scimba_jax.rom.snapshots import _item

#: Relative error below which an exact identity is accepted.
CHECK_RTOL = 1e-9

#: Relative interpolation error of the held-out parameter of an affine kind.
HOLDOUT_RTOL = 1e-8


class DetectionError(RuntimeError):
    """A structural decision of :func:`detect` failed its exact verification."""


@dataclass
class KindStructure:
    """What one kind and part of the pointwise data does with ``mu``.

    Args:
        kind: The entity kind.
        part: ``"D"`` or ``"N"``.
        size: Number of entries.
        n_varying: Entries that move with ``mu``.
        rank: Numerical rank of the moving part over the parameters.
        affine: Whether the spectrum dropped to round-off and the held-out
            parameter was interpolated exactly.
        singular_values: The relative singular values of the moving part.
        holdout_error: Relative interpolation error of the held-out
            parameter, or None.
    """

    kind: str
    part: str
    size: int
    n_varying: int
    rank: int
    affine: bool
    singular_values: tuple = ()
    holdout_error: float | None = None


@dataclass
class ProblemStructure:
    """The structure :func:`detect` found, with its measured checks.

    Args:
        linear: ``R`` is affine in ``u``.
        operator_parametric: ``D`` moves with ``mu``.
        rhs_parametric: ``N`` at the zero DOFs moves with ``mu``.
        lifting_parametric: The Dirichlet lifting moves with ``mu``.
        kinds: One :class:`KindStructure` per kind and part present.
        checks: Measured relative errors of the exact verifications.
    """

    linear: bool
    operator_parametric: bool
    rhs_parametric: bool
    lifting_parametric: bool
    kinds: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    @property
    def affine(self) -> bool:
        """Whether every moving kind is affine in ``mu``.

        Returns:
            True when each spectrum dropped to round-off.
        """
        return all(k.affine for k in self.kinds if k.n_varying)

    def kind(self, kind: str, part: str) -> KindStructure | None:
        """The structure of one kind and part.

        Args:
            kind: The entity kind.
            part: ``"D"`` or ``"N"``.

        Returns:
            The :class:`KindStructure`, or None if absent.
        """
        for k in self.kinds:
            if (k.kind, k.part) == (kind, part):
                return k
        return None


def _relative(a: Any, b: Any) -> float:
    a, b = np.asarray(a), np.asarray(b)
    scale = max(float(np.max(np.abs(b))), float(np.max(np.abs(a))), 1e-300)
    return float(np.max(np.abs(a - b))) / scale


def _vectors(tangents: Any, part: str, batched: bool = False) -> list:
    out = []
    for kind in KINDS:
        segs = segments(tangents if not batched else _first(tangents), kind, part)
        if segs:
            out.append((kind, segs, kind_vector(tangents.values, segs, batched)))
    return out


def _first(batch: Any) -> Any:
    return batch.with_values(scimba.tree_util.tree_map(lambda x: x[0], batch.values))


@scimba.jit
def _pointwise_at(problem: Any, mu: Any, dofs: Any) -> Any:
    return problem.pointwise(mu, dofs)


@scimba.jit
def _checks(problem: Any, mu: Any, u: Any, v: Any, at_u: Any, at_zero: Any) -> tuple:
    scheme = problem.scheme(mu)
    residual = problem.residual(mu, u)
    value, jvp = scimba.linearize(lambda w: problem.residual(mu, w), u)
    operator_u = assemble_from_tangents(scheme, at_u)
    flux_u = assemble_from_flux(scheme, at_u, u)
    affine = assemble_from_flux(scheme, at_zero, u) + assemble_from_tangents(
        scheme, at_zero
    )(u)
    free = problem.free(mu)
    return (
        jvp(v),
        operator_u(v),
        residual,
        flux_u,
        free * residual,
        free * affine,
        problem.lifting(mu),
    )


def detect(
    problem: Any,
    mus: Any,
    seed: int = 0,
    rtol: float = CHECK_RTOL,
    batch: Any = None,
) -> Any:
    """The structure of a parametric problem, every decision verified.

    Give more parameters than the expected number of affine terms plus one
    (the last one is held out to verify an affine decomposition).

    Args:
        problem: The ``ParametricProblem``.
        mus: Parameters, stacked on a leading axis (at least 3).
        seed: Seed of the random states.
        rtol: Relative tolerance of the exact verifications.
        batch: The pointwise data over ``mus`` when already computed
            (``rom.problem.pointwise_batch``).

    Returns:
        The :class:`ProblemStructure`.

    Raises:
        DetectionError: When a verification contradicts a decision (the
            assembly from ``D`` or ``N`` disagrees with the scheme, a
            "linear" problem is not).
        ValueError: With fewer than 3 parameters.
    """
    n_mu = int(scimba.tree_util.tree_leaves(mus)[0].shape[0])
    if n_mu < 3:
        raise ValueError("detect needs at least 3 parameters")
    mu0 = _item(mus, 0)
    problem.prepare(mu0)
    if batch is None:
        batch = pointwise_batch(problem, mus)
    n_dofs = int(problem.lifting(mu0).shape[0])
    rng = np.random.default_rng(seed)
    checks = {}

    linear = True
    for j in (0, 1):
        mu = _item(mus, j)
        u = scimba.xp.asarray(rng.normal(size=n_dofs))
        v = scimba.xp.asarray(rng.normal(size=n_dofs))
        at_u = _pointwise_at(problem, mu, u)
        at_zero = batch.with_values(
            scimba.tree_util.tree_map(lambda x, _j=j: x[_j], batch.values)
        )
        jv, av, res, flux, free_res, free_affine, _ = _checks(
            problem, mu, u, v, at_u, at_zero
        )
        checks[f"operator_from_D[{j}]"] = _relative(av, jv)
        checks[f"residual_from_N[{j}]"] = _relative(flux, res)
        if (
            checks[f"operator_from_D[{j}]"] > rtol
            or checks[f"residual_from_N[{j}]"] > rtol
        ):
            raise DetectionError(
                "the operator (or residual) assembled from the pointwise tangents "
                f"differs from the scheme's: {checks}"
            )
        moved = max(
            _relative(a, b)
            for (_, _, a), (_, _, b) in zip(_vectors(at_u, "D"), _vectors(at_zero, "D"))
        )
        checks[f"D_moves_with_u[{j}]"] = moved
        is_linear = moved <= CONSTANT_RTOL * 1e2
        if is_linear:
            checks[f"affine_in_u[{j}]"] = _relative(free_affine, free_res)
            if checks[f"affine_in_u[{j}]"] > rtol:
                raise DetectionError(
                    "D does not move with u, but R(u) != r(N_0) + A u: "
                    f"{checks[f'affine_in_u[{j}]']:.2e}"
                )
        linear = linear and is_linear

    liftings = scimba.vmap(problem.lifting)(mus)
    lifting_parametric = bool(np.ptp(np.asarray(liftings), axis=0).max() > 0.0)

    kinds = []
    moving = {}
    for part in PARTS:
        moving[part] = False
        for kind, segs, kappa in _vectors(batch, part, batched=True):
            kinds.append(_kind_structure(kind, part, segs, kappa))
            moving[part] = moving[part] or kinds[-1].n_varying > 0
    return ProblemStructure(
        linear=linear,
        operator_parametric=moving["D"],
        rhs_parametric=moving["N"],
        lifting_parametric=lifting_parametric,
        kinds=kinds,
        checks=checks,
    )


def _kind_structure(kind: str, part: str, segs: tuple, kappa: Any) -> KindStructure:
    """Constant entries, rank and affinity of one kind, the last parameter held out."""
    k = np.asarray(scimba.device_get(kappa))
    scale = max(float(np.max(np.abs(k))), 1e-300)
    varying = np.ptp(k, axis=0) > CONSTANT_RTOL * scale
    n_var = int(varying.sum())
    if not n_var:
        return KindStructure(kind, part, k.shape[1], 0, 0, True)
    var = np.where(varying[None, :], k, 0.0)
    train, held = var[:-1], var[-1]
    s = np.linalg.svd(train, compute_uv=False)
    rel = s / s[0]
    rank = int(np.sum(rel > EXACT_RTOL))
    affine = rank < s.size
    holdout = None
    if affine:
        basis = CollateralBasis(r=rank).build(scimba.xp.asarray(train.T))
        interpolated = basis.interpolate(basis.sample(scimba.xp.asarray(held)))
        holdout = _relative(np.asarray(interpolated), held)
        # The spectrum of a finite training set can reach round-off for a
        # coefficient that is not affine (the parameters nearly dependent):
        # the held-out parameter decides.
        affine = holdout <= HOLDOUT_RTOL
    return KindStructure(
        kind,
        part,
        k.shape[1],
        n_var,
        rank,
        affine,
        tuple(float(x) for x in rel),
        holdout,
    )
