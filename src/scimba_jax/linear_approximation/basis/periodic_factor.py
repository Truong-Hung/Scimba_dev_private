"""The periodic 1D complex ``S -d-> D`` of a product sequence, mode by mode.

Every operator of a product space whose weights do not depend on the periodic
coordinate is a sum of ``A_2D x B_1D``, and the ``B_1D`` are block-circulant:
a Fourier mode turns each of them into an ``m x m`` complex block. The factor
holds these blocks (its symbols), and the analysis and synthesis of functions
of the coordinate.

A real field is ``f(phi) = sum_n Re(sum_a c_{n,a} psi_{n,a}(phi))``; the
coefficient ``c`` is stored as the pair ``(Re c, Im c)``, so a block ``B``
becomes the real ``2m x 2m`` matrix of ``B kron [[1, 0], [0, 1]]`` (real part)
and ``[[0, -1], [1, 0]]`` (imaginary part). A derivative, antisymmetric, couples
the two members of a pair.

* :class:`FourierFactor`: ``psi_n = exp(i n kappa phi)``, ``m = 1``, both
  members;
* :class:`LagrangeDGFactor`: continuous ``Q_{k+1}`` and broken ``P_k`` on
  uniform periodic cells, ``m = k + 1``, one block per Bloch phase.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scimba_jax import lagrange

_TURN = np.array([[0.0, -1.0], [1.0, 0.0]])


class PeriodicFactor:
    """What the product sequence reads of a factor (see the module docstring).

    Attributes:
        labels: One integer per mode.
        width: ``m``, the functions per mode.
        length: The period.
        points: Sampling points of the analysis.
        norms: ``int f^2 = norm |c|^2`` up to the mass symbol, per mode.
        symbols: ``{name: (n_modes, m, m)}`` complex: ``"mass_s"``, ``"mass_d"``,
            ``"mass_ds"`` (test ``D``, trial ``S``), ``"derivative"``
            (``S -> D``), ``"average"`` (the projection ``D -> S``), ``"restrict"``
            (the L2 projection ``S -> D``), ``"identity"``.
    """

    labels: tuple = ()
    width: int = 1
    length: float = 2.0 * np.pi
    points: Any = None
    norms: Any = None

    def __init__(self):
        self.symbols = {}

    @property
    def n_modes(self) -> int:
        """Number of independent modes."""
        return len(self.labels)

    @property
    def n_fields(self) -> int:
        """Real fields per mode, ``2 m``."""
        return 2 * self.width

    def real_symbol(self, name: str) -> np.ndarray:
        """A symbol on the ``(Re, Im)`` pairs.

        Args:
            name: A key of :attr:`symbols`, or ``"mass_sd"``, the adjoint of
                ``"mass_ds"``.

        Returns:
            ``(n_modes, 2 m, 2 m)``.
        """
        if name == "mass_sd":
            return np.swapaxes(self.real_symbol("mass_ds"), 1, 2)
        block = np.asarray(self.symbols[name], dtype=complex)
        return np.stack(
            [np.kron(b.real, np.eye(2)) + np.kron(b.imag, _TURN) for b in block]
        )

    def analyse(self, samples: np.ndarray, member: str) -> np.ndarray:
        """The coefficients of sampled functions of the coordinate.

        Args:
            samples: ``(..., n_points)`` values at :attr:`points`.
            member: ``"s"`` (interpolation) or ``"d"`` (histopolation).

        Returns:
            ``(n_modes, ..., 2 m)``: the fields, ``(Re, Im)`` per function.
        """
        c = np.einsum("nap,...p->n...a", self._analysis(member), np.asarray(samples))
        return np.stack([c.real, c.imag], axis=-1).reshape(c.shape[:-1] + (-1,))

    def synthesis(self, phi: Any, member: str) -> np.ndarray:
        """The real functions of the fields at points of the coordinate.

        Args:
            phi: ``(n_phi,)``.
            member: ``"s"`` or ``"d"``.

        Returns:
            ``(n_modes, 2 m, n_phi)``: ``f = sum fields * functions``.
        """
        psi = self._functions(np.asarray(phi, dtype=float), member)
        pair = np.stack([psi.real, -psi.imag], axis=2)  # (n, m, 2, n_phi)
        return pair.reshape(self.n_modes, self.n_fields, -1)

    def _analysis(self, member: str) -> np.ndarray:
        raise NotImplementedError

    def _functions(self, phi: np.ndarray, member: str) -> np.ndarray:
        raise NotImplementedError


class FourierFactor(PeriodicFactor):
    """Fourier modes: both members are ``exp(i n kappa phi)``, the mass is 1.

    Args:
        modes: Non-negative mode numbers, each once.
        length: The period ``L``; ``kappa = 2 pi / L``.
        n_points: Sampling points of the analysis (default: no aliasing up to
            four times the largest mode).

    Raises:
        ValueError: On repeated or negative modes.
    """

    def __init__(
        self, modes: Any, length: float = 2.0 * np.pi, n_points: int | None = None
    ):
        super().__init__()
        self.labels = tuple(int(n) for n in modes)
        if len(set(self.labels)) != len(self.labels) or min(self.labels) < 0:
            raise ValueError(f"modes must be distinct and non-negative: {modes}.")
        self.width, self.length = 1, float(length)
        self.kappa = 2.0 * np.pi / self.length
        count = 8 * (max(self.labels) + 1) if n_points is None else int(n_points)
        self.points = np.arange(count) * self.length / count
        n = np.array(self.labels, dtype=float)
        one = np.ones((len(n), 1, 1), dtype=complex)
        self.symbols = {
            name: one
            for name in (
                "mass_s",
                "mass_d",
                "mass_ds",
                "average",
                "restrict",
                "identity",
            )
        }
        self.symbols["derivative"] = 1j * self.kappa * n[:, None, None] * one
        self.norms = np.where(n == 0, self.length, 0.5 * self.length)

    def _functions(self, phi: np.ndarray, member: str) -> np.ndarray:
        n = np.array(self.labels)
        return np.exp(1j * self.kappa * n[:, None, None] * phi[None, None, :])

    def _analysis(self, member: str) -> np.ndarray:
        weight = np.where(np.array(self.labels) == 0, 1.0, 2.0) / len(self.points)
        return weight[:, None, None] * np.conj(self._functions(self.points, member))


class LagrangeDGFactor(PeriodicFactor):
    """Uniform periodic cells: ``S = Q_{k+1}`` continuous, ``D = P_k`` broken.

    Args:
        n_cells: Cells of the period.
        order: ``k``.
        length: The period.
        modes: Bloch indices kept, all (``0 .. n_cells // 2``) by default.
        n_gauss: Gauss points per cell.
    """

    def __init__(
        self,
        n_cells: int,
        order: int,
        length: float = 2.0 * np.pi,
        modes: Any = None,
        n_gauss: int | None = None,
    ):
        super().__init__()
        self.n_cells, self.order, self.length = int(n_cells), int(order), float(length)
        every = range(self.n_cells // 2 + 1) if modes is None else modes
        self.labels = tuple(int(x) for x in every)
        self.width = m = self.order + 1
        self.h = h = self.length / self.n_cells
        x, w = np.polynomial.legendre.leggauss(
            self.order + 4 if n_gauss is None else n_gauss
        )
        self._x, self._w = 0.5 * (x + 1.0), 0.5 * w
        starts = h * np.arange(self.n_cells)
        self._local = np.concatenate([[0.0], self._x])
        self.points = (starts[:, None] + h * self._local).reshape(-1)
        theta = 2.0 * np.pi * np.array(self.labels) / self.n_cells
        self._phase = np.exp(1j * theta)
        n_s = lagrange.rows(m, self._x)  # (q, k + 2)
        slopes = lagrange.rows(m, self._x, 1)
        p = self._legendre(self._x)  # (q, k + 1)
        # local functions of a cell in terms of the mode's: the right end is the
        # left end of the next cell
        glue = np.zeros((len(theta), m + 1, m), dtype=complex)
        glue[:, np.arange(m), np.arange(m)] = 1.0
        glue[:, m, 0] = self._phase
        glue_h = np.conj(np.swapaxes(glue, 1, 2))
        gram = lambda a, b: np.einsum("q,qi,qj->ij", self._w, a, b)  # noqa: E731
        odd = 2.0 * np.arange(m) + 1.0
        eye = np.broadcast_to(np.eye(m, dtype=complex), (len(theta), m, m))
        self._v = self._s_functionals(n_s, p, glue)
        ends = np.zeros((len(theta), m, m), dtype=complex)
        ends[:, 0, :] = 0.5 * (
            self._legendre(np.zeros(1))[0]
            + np.conj(self._phase)[:, None] * self._legendre(np.ones(1))[0]
        )
        ends[:, 1:, :] = gram(p, p)[: m - 1]
        self.symbols = {
            "mass_s": h * glue_h @ gram(n_s, n_s) @ glue,
            "mass_d": h * eye / odd[None, :, None],
            "mass_ds": h * gram(p, n_s) @ glue,
            "derivative": (odd[:, None] / h) * gram(p, slopes) @ glue,
            "average": np.linalg.solve(self._v, ends),
            "restrict": odd[:, None] * gram(p, n_s) @ glue,
            "identity": eye,
        }
        real = np.isin(np.array(self.labels) * 2 % self.n_cells, 0)
        self.norms = np.where(real, self.n_cells, 0.5 * self.n_cells)

    def _legendre(self, t: np.ndarray) -> np.ndarray:
        """``P_j(2 t - 1)``, ``(n, k + 1)``."""
        return np.polynomial.legendre.legvander(2.0 * t - 1.0, self.order)

    def _s_functionals(self, n_s, p, glue) -> np.ndarray:
        """Value at the node and moments below ``k`` of the mode's ``S`` functions."""
        m = self.width
        rows = np.zeros((m, m + 1))
        rows[0, 0] = 1.0
        rows[1:] = np.einsum("q,qi,qj->ij", self._w, p, n_s)[: m - 1]
        return rows @ glue

    def _analysis(self, member: str) -> np.ndarray:
        m, n_loc = self.width, len(self._local)
        p = self._legendre(self._x)
        per_cell = np.zeros((m, n_loc))
        if member == "d":
            odd = 2.0 * np.arange(m) + 1.0
            per_cell[:, 1:] = odd[:, None] * (self._w[:, None] * p).T
        else:
            per_cell[0, 0] = 1.0
            per_cell[1:, 1:] = (self._w[:, None] * p).T[: m - 1]
        cells = np.arange(self.n_cells)
        labels = np.array(self.labels)
        weight = np.where(labels * 2 % self.n_cells == 0, 1.0, 2.0) / self.n_cells
        bloch = weight[:, None] * np.conj(self._phase[:, None] ** cells)
        out = np.einsum("ne,aq->naeq", bloch, per_cell)
        if member == "s":
            out = np.linalg.solve(self._v, out.reshape(len(labels), m, -1))
        return out.reshape(len(labels), m, -1)

    def _functions(self, phi: np.ndarray, member: str) -> np.ndarray:
        t = np.mod(phi, self.length) / self.h
        cell = np.minimum(t.astype(int), self.n_cells - 1)
        local = t - cell
        phase = self._phase[:, None] ** cell[None, :]
        if member == "d":
            return phase[:, None, :] * self._legendre(local).T[None]
        values = lagrange.rows(self.width, local)  # (n_phi, k + 2)
        out = np.einsum("np,pa->nap", phase, values[:, :-1])
        out[:, 0, :] += phase * self._phase[:, None] * values[None, :, -1]
        return out
