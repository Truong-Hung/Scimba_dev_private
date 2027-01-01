"""Diagnostics of an adapted model: parameter counts and the gauge of its Gram.

``adapter_summary`` is static (counts per layer, nominal gauge of every family).
``spectrum_report`` and ``gram_report`` MEASURE the numerical rank, the kernel
dimension and the condition number of a Jacobian on a sample, for a small
``n_theta`` only (a dense SVD). See ``doc_math/04_second_order.html``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.api import (
    _collect,
    _collect_spectral,
    _is_layer,
)
from scimba_jax.nonlinear_approximation.fine_tuning.lokr import LoKr
from scimba_jax.nonlinear_approximation.fine_tuning.low_rank import LowRankAdapter
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_lora import SpectralLoRA
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_tucker import (
    SpectralTucker,
)
from scimba_jax.nonlinear_approximation.fine_tuning.vera import VeRA
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
    n_trainable,
)

#: Default dense limit of :func:`gram_report` (a ``(rows, n_theta)`` SVD).
MAX_DENSE_PARAMS = 3000


def expected_gauge(adapter: Any) -> int | None:
    """Nominal dimension of the exact kernel of the Gram, per adapter.

    Low-rank pairs ``(A, B) -> (G A, B G^-1)``: ``r^2``; LoKr: ``r^2 + 1`` (the
    scale between ``W1`` and ``B2 A2``); VeRA: 1; spectral LoRA: ``P r^2`` (``P``
    = 2 for a Fourier spectrum), times the number of modes with ``per_mode``;
    spectral Tucker: the sum of the ``r_j^2`` of its factors. The other
    families have no gauge (0). These are nominal counts for a generic point
    (the layer may add more, e.g. a rank clipped by a tiny layer).

    Args:
        adapter: An adapter of :mod:`scimba_jax.nonlinear_approximation.fine_tuning`.

    Returns:
        The nominal kernel dimension of the whole (stacked) adapter.
    """
    if isinstance(adapter, LowRankAdapter):
        return prod(adapter.A.shape[:-2]) * adapter.A.shape[-2] ** 2
    if isinstance(adapter, LoKr):
        r = adapter.A2.shape[-2]
        return prod(adapter.A2.shape[:-2]) * (r**2 + 1)
    if isinstance(adapter, VeRA):
        return prod(adapter.d.shape[:-1]) if adapter.d.ndim > 1 else 1
    if isinstance(adapter, SpectralLoRA):
        r = adapter.U.shape[-1]
        modes = prod(adapter.U.shape[1 : 1 + adapter.n_mode_axes])
        return adapter.U.shape[0] * r * r * (modes if adapter.per_mode else 1)
    if isinstance(adapter, SpectralTucker):
        return sum(f.shape[-1] ** 2 for f in adapter.factors)
    return 0


@dataclass
class LayerInfo:
    """One adapted layer: its path, adapter family, parameter count and gauge."""

    path: str
    family: str
    n_params: int
    gauge: int | None


@dataclass
class AdapterSummary:
    """Counts of an adapted model (see :func:`adapter_summary`)."""

    n_theta: int
    n_total: int
    layers: list[LayerInfo] = field(default_factory=list)

    @property
    def nominal_gauge(self) -> int:
        """Sum of the nominal gauge dimensions of the layers."""
        return sum(layer.gauge or 0 for layer in self.layers)

    def __str__(self) -> str:
        """Readable counts, one line per adapted layer."""
        lines = [
            f"n_theta (active) = {self.n_theta} of {self.n_total} reals, "
            f"{len(self.layers)} adapted layer(s), nominal gauge "
            f"{self.nominal_gauge}"
        ]
        for lay in self.layers:
            lines.append(
                f"  {lay.path or '<root>':<28s} {lay.family:<16s} "
                f"params {lay.n_params:6d}  gauge {lay.gauge}"
            )
        return "\n".join(lines)


def adapter_summary(model: Any) -> AdapterSummary:
    """Parameter counts of a model and of each of its adapters.

    Args:
        model: Any pytree, adapted by ``fine_tune`` or not.

    Returns:
        The number of active parameters (the ``n_theta`` of the optimizers), the
        total number of reals, and one :class:`LayerInfo` per adapter.
    """
    layers: list[LayerInfo] = []
    entries: list[tuple[str, Any]] = []
    _collect(model, "", entries)
    for path, node in entries:
        ad = getattr(node, "adapter", None)
        if _is_layer(node) and ad is not None:
            layers.append(
                LayerInfo(path, type(ad).__name__, n_trainable(ad), expected_gauge(ad))
            )
    spectral: list[tuple[str, Any]] = []
    _collect_spectral(model, "", spectral)
    for path, node in spectral:
        ad = node.adapter
        if ad is not None:
            layers.append(
                LayerInfo(path, type(ad).__name__, n_trainable(ad), expected_gauge(ad))
            )
    leaves = scimba.tree_util.tree_leaves(model)
    n_total = int(sum(scimba.xp.size(x) for x in leaves if hasattr(x, "shape")))
    return AdapterSummary(int(n_trainable(model)), n_total, layers)


@dataclass
class SpectrumReport:
    """Numerical spectrum of a Jacobian ``J`` (rows x n_theta)."""

    n_theta: int
    n_rows: int
    rank: int
    kernel_dim: int
    sigma_max: float
    sigma_min_nonzero: float
    #: ``sigma_max / sigma_min_nonzero`` of the Jacobian (the Gram's is its square).
    cond: float
    #: ``sigma_rank / sigma_(rank+1)`` at the cut (large: the kernel is clean).
    gap: float
    singular_values: np.ndarray

    def __str__(self) -> str:
        """One line: rank, kernel, extreme singular values, condition number."""
        return (
            f"n_theta {self.n_theta}, rows {self.n_rows}: rank {self.rank}, "
            f"kernel {self.kernel_dim}, sigma in [{self.sigma_min_nonzero:.2e}, "
            f"{self.sigma_max:.2e}], cond(J) {self.cond:.2e} "
            f"(cond(Gram) {self.cond**2:.2e}), gap at the cut {self.gap:.1e}"
        )


def spectrum_report(jac: Any, tol: float = 1e-10) -> SpectrumReport:
    """Rank, kernel and condition number of a (rows, n_theta) Jacobian.

    The rank counts the singular values above ``tol * sigma_max``.

    Args:
        jac: The Jacobian ``J``, 2D.
        tol: Relative cut of the singular values.

    Returns:
        The :class:`SpectrumReport`.
    """
    mat = np.asarray(jac, dtype=np.float64)
    sing = np.linalg.svd(mat, compute_uv=False)
    top = float(sing[0]) if sing.size else 0.0
    rank = int((sing > tol * top).sum()) if top > 0 else 0
    low = float(sing[rank - 1]) if rank else 0.0
    nxt = float(sing[rank]) if rank < sing.size else 0.0
    return SpectrumReport(
        n_theta=mat.shape[1],
        n_rows=mat.shape[0],
        rank=rank,
        kernel_dim=mat.shape[1] - rank,
        sigma_max=top,
        sigma_min_nonzero=low,
        cond=top / low if low > 0 else float("inf"),
        gap=low / nxt if nxt > 0 else float("inf"),
        singular_values=sing,
    )


def gram_report(
    model: Any,
    fn: Callable[[Any], Any],
    *,
    tol: float = 1e-10,
    max_params: int = MAX_DENSE_PARAMS,
) -> SpectrumReport:
    """Measured gauge of a model: spectrum of ``d fn(model) / d theta``.

    ``theta`` is the flat vector of the active parameters (the one the
    optimizers use), so the kernel dimension is the one of their Gram matrix
    ``J^T J`` for the sample hidden in ``fn``.

    Args:
        model: An adapted model (or any pytree with trainable leaves).
        fn: ``model -> array`` evaluated on a sample, e.g.
            ``lambda m: m.evaluate(points)`` for an approximation space, or
            ``lambda m: jax.vmap(m)(inputs)`` for a network. Use the residual of
            the PDE to get the Gram of ENG.
        tol: Relative singular value cut of the rank.
        max_params: Refuse a dense Jacobian above this many parameters.

    Returns:
        The :class:`SpectrumReport`.

    Raises:
        ValueError: if ``n_theta`` exceeds ``max_params``.
    """
    active, frozen = auto_partition(model)
    theta, unravel = scimba.ravel(active)
    if theta.shape[0] > max_params:
        raise ValueError(
            f"n_theta = {theta.shape[0]} > max_params = {max_params}: the dense "
            "Jacobian would be too large, diagnose a smaller adapter"
        )

    def flat(vec: Any) -> Any:
        return scimba.xp.ravel(fn(auto_combine(unravel(vec), frozen)))

    return spectrum_report(scimba.jacfwd(flat)(theta), tol)


def projector_gram_report(
    projector: Any,
    key: Any,
    n: int = 1000,
    n_bc: int = 1000,
    *,
    tol: float = 1e-10,
    max_params: int = MAX_DENSE_PARAMS,
) -> SpectrumReport:
    """Measured gauge of the loss-scaled residual Jacobian of a ``Projector``.

    It is the matrix ``A`` whose ``A^T A`` is the Gram of the natural-gradient
    optimizers (ENG, ANaGRAM), at the current parameters of the projector's space.

    Args:
        projector: A :class:`Projector` built on the adapted space.
        key: Random key of the collocation sample.
        n: Number of interior collocation points.
        n_bc: Number of boundary collocation points.
        tol: Relative singular value cut of the rank.
        max_params: Refuse a dense Jacobian above this many parameters.

    Returns:
        The :class:`SpectrumReport`.

    Raises:
        ValueError: if ``n_theta`` exceeds ``max_params``.
    """
    from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
        scaled_system,
    )

    opt = projector.optimizer
    if opt.n_theta > max_params:
        raise ValueError(
            f"n_theta = {opt.n_theta} > max_params = {max_params}: too large"
        )
    _, sample = projector.sample_all_vars(key, n, n_bc)
    rows, _ = scaled_system(opt, projector.space, sample)
    return spectrum_report(rows, tol)


__all__ = [
    "AdapterSummary",
    "LayerInfo",
    "SpectrumReport",
    "adapter_summary",
    "expected_gauge",
    "gram_report",
    "projector_gram_report",
    "spectrum_report",
]
