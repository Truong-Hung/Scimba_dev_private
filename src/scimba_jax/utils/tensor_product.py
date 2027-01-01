"""Tensor-product helpers: row-wise Kronecker products and per-axis contractions."""

from __future__ import annotations

import functools
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

import scimba


def row_kron(a: Any, b: Any) -> Any:
    """The row-wise Kronecker product: row ``i`` is ``kron(a[i], b[i])``.

    Args:
        a: ``(m, p)`` array (numpy or traced).
        b: ``(m, q)`` array.

    Returns:
        ``(m, p q)``, columns in C order (``a``'s index slower).
    """
    return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)


def row_kron_all(factors: Sequence[Any]) -> Any:
    """:func:`row_kron` of several factors, the first slowest.

    Args:
        factors: ``(m, p_a)`` arrays.

    Returns:
        ``(m, prod p_a)``.
    """
    return functools.reduce(row_kron, factors)


def outer_table(factors: Sequence[Any], out_dim: int | None = None) -> Any:
    """``kron`` of 1D vectors, the first slowest; repeated in ``out_dim`` columns.

    Args:
        factors: 1D arrays (numpy or traced), or a ``(dim, k)`` array.
        out_dim: If given, the table is repeated along a new last axis.

    Returns:
        ``(prod k_a,)``, or ``(prod k_a, out_dim)``.
    """
    phi = factors[0]
    for d in range(1, len(factors)):
        phi = (phi[:, None] * factors[d][None, :]).reshape(-1)
    if out_dim is None:
        return phi
    return scimba.xp.repeat(phi[:, None], out_dim, axis=-1)


def kron_all(factors: Sequence[Any]) -> Any:
    """The Kronecker product of several matrices, as scipy CSR.

    Args:
        factors: Dense or scipy matrices, the first slowest.

    Returns:
        A CSR matrix.
    """
    out = sp.csr_matrix(np.ones((1, 1)))
    for factor in factors:
        out = sp.kron(out, sp.csr_matrix(factor), format="csr")
    return out


def mode_products(mats: Sequence[Any], t: Any, transpose: bool = False) -> Any:
    """``mats[a]`` applied along axis ``1 + a`` of ``t``, batched over axis 0.

    Args:
        mats: Per axis ``(B, m_a, k_a)`` (``(B, k_a, m_a)`` if ``transpose``).
        t: ``(B, k_0, ..., k_{d-1}, ...)``; trailing axes are carried.
        transpose: Apply ``mats[a]^T`` instead.

    Returns:
        ``(B, m_0, ..., m_{d-1}, ...)``.
    """
    letters = "abcdef"[: len(mats)]
    for axis, mat in enumerate(mats):
        src = "p" + letters + "..."
        spec = f"p{letters[axis]}z" if transpose else f"pz{letters[axis]}"
        dst = src.replace(letters[axis], "z")
        t = scimba.xp.einsum(f"{spec},{src}->{dst}", mat, t)
    return t
