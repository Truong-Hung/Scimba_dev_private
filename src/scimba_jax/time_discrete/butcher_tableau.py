"""Collection of Butcher tableaux for various time integration schemes."""

import numpy as np


class ButcherTableau:
    """Class representing a Butcher tableau.

    It can be used in explicit, implicit, or IMEX Runge-Kutta methods.

    Args:
        name: The name of the Butcher tableau.
        A_exp: The explicit Butcher tableau matrix.
        b_exp: The explicit Butcher tableau weights.
        c_exp: The explicit Butcher tableau nodes.
        A_imp: The implicit Butcher tableau matrix.
        b_imp: The implicit Butcher tableau weights.
        c_imp: The implicit Butcher tableau nodes.

    Attributes:
        implicit_is_dirk: Whether ``A_imp`` is lower triangular (a DIRK, as
            the time schemes require); False for a fully implicit tableau.
        explicit_is_lower: Whether ``A_exp`` is lower triangular (diagonal
            allowed: in the shifted form, without the zero first row, row
            ``k`` is stage ``k + 1`` and reads stages ``0..k``, as explicit
            Euler ``[[1]]`` or ARS(2,2,2)).
    """

    def __init__(
        self,
        name: str,
        A_exp: list[list[float]] | None = None,  # noqa: N803
        b_exp: list[float] | None = None,
        c_exp: list[float] | None = None,
        A_imp: list[list[float]] | None = None,  # noqa: N803
        b_imp: list[float] | None = None,
        c_imp: list[float] | None = None,
    ):
        self.name = name
        self.no_explicit = A_exp is None or b_exp is None or c_exp is None
        self.no_implicit = A_imp is None or b_imp is None or c_imp is None

        msg = "Either explicit or implicit Butcher tableau must be fully provided."
        assert not (self.no_explicit and self.no_implicit), msg

        if self.no_explicit:
            msg = "If no explicit tableau is provided, "
            msg += "all explicit Butcher tableau components must be None."
            assert A_exp is None and b_exp is None and c_exp is None, msg

            self.A_imp = np.array(A_imp)
            self.b_imp = np.array(b_imp)
            self.c_imp = np.array(c_imp)

            self.A_exp = np.zeros_like(self.A_imp)
            self.b_exp = np.zeros_like(self.b_imp)
            self.c_exp = np.zeros_like(self.c_imp)

        elif self.no_implicit:
            msg = "If no implicit tableau is provided, "
            msg += "all implicit Butcher tableau components must be None."
            assert A_imp is None and b_imp is None and c_imp is None, msg

            self.A_exp = np.array(A_exp)
            self.b_exp = np.array(b_exp)
            self.c_exp = np.array(c_exp)

            self.A_imp = np.zeros_like(self.A_exp)
            self.b_imp = np.zeros_like(self.b_exp)
            self.c_imp = np.zeros_like(self.c_exp)

        else:
            self.A_exp = np.array(A_exp)
            self.b_exp = np.array(b_exp)
            self.c_exp = np.array(c_exp)

            self.A_imp = np.array(A_imp)
            self.b_imp = np.array(b_imp)
            self.c_imp = np.array(c_imp)

        msg = "Inconsistent Butcher tableau dimensions (explicit part)."
        assert self.A_exp.shape[0] == self.b_exp.shape[0] == self.c_exp.shape[0], msg

        msg = "Inconsistent Butcher tableau dimensions (implicit part)."
        assert self.A_imp.shape[0] == self.b_imp.shape[0] == self.c_imp.shape[0], msg

        msg = "Butcher tableau A must be square matrices."
        assert self.A_exp.shape[1] == self.A_exp.shape[0], msg
        assert self.A_imp.shape[1] == self.A_imp.shape[0], msg

        # Structure of the matrices as given (before the first row is dropped):
        # the stage loops read lower triangular A_imp and A_exp. The diagonal
        # of A_exp is allowed because of the shifted form (no zero first row,
        # row k is stage k + 1: explicit Euler [[1]], ARS(2,2,2)). A fully
        # implicit tableau (Gauss, Radau) has entries above the diagonal.
        self.implicit_is_dirk = bool(np.all(np.triu(self.A_imp, 1) == 0))
        self.explicit_is_lower = bool(np.all(np.triu(self.A_exp, 1) == 0))

        # remove the useless first row for easier indexing
        # Python bools, not numpy ones: torch.compile traces a numpy value as a
        # tensor, and a branch on it is data-dependent control flow
        self.skipped_first_imp_stage = bool(
            self.no_explicit and np.abs(self.A_imp[0]).sum() == 0
        )
        self.skipped_first_exp_stage = bool(
            self.no_implicit and np.abs(self.A_exp[0]).sum() == 0
        )
        if np.abs(self.A_imp[0]).sum() == 0 and np.abs(self.A_exp[0]).sum() == 0:
            self.skipped_first_imp_stage = True
            self.skipped_first_exp_stage = True

        if self.skipped_first_imp_stage or self.skipped_first_exp_stage:
            self.A_exp, self.A_imp = self.A_exp[1:, :], self.A_imp[1:, :]

        has_final_exp_stage = np.any(self.b_exp != self.A_exp[-1, :])
        has_final_imp_stage = np.any(self.b_imp != self.A_imp[-1, :])
        self.has_final_stage = bool(has_final_exp_stage or has_final_imp_stage)

        if self.has_final_stage:
            self.c_exp = np.append(self.c_exp, 1.0)
            self.c_imp = np.append(self.c_imp, 1.0)

        self.n_stages = int(self.A_exp.shape[0] + self.has_final_stage)

        # The node of every known slot (slot 0 is u_n at t_n, slot k the k-th
        # computed stage). A skipped first row leaves `c` in full form (its
        # entry 0 is u_n's node); otherwise `c[k]` is the node of the stored
        # row k, that is of slot k + 1 (explicit Euler: the one row is
        # u_{n+1}, node 1). Python floats, as everything read in a step.
        def _slot_nodes(c, skipped):
            nodes = [float(v) for v in c]
            return tuple(nodes if skipped else [0.0, *nodes])

        self._slot_nodes_exp = _slot_nodes(self.c_exp, self.skipped_first_exp_stage)
        self._slot_nodes_imp = _slot_nodes(self.c_imp, self.skipped_first_imp_stage)

        # Every per-stage quantity as Python numbers, computed once here: the
        # tableau is read inside time steps, and torch.compile traces a numpy
        # array as a tensor, so a float() of one entry is data-dependent there
        self._per_stage = {
            stage: (
                self._compute_stage_terms(stage),
                self._compute_a_imp_ii(stage),
                self._compute_c_imp(stage),
                self._compute_c_exp(stage),
            )
            for stage in range(1, self.n_stages + 1)
        }

    def require_dirk(self, owner: str) -> None:
        """Raise unless the tableau is explicit, DIRK or IMEX of those.

        Args:
            owner: Name of the scheme that needs it, for the message.

        Raises:
            ValueError: If the tableau is fully implicit (``A_imp`` has entries
                above the diagonal) or ``A_exp`` is not lower triangular.
        """
        if not (self.implicit_is_dirk and self.explicit_is_lower):
            raise ValueError(
                f"{owner} needs an explicit or diagonally implicit tableau "
                f"(lower triangular A); {self.name!r} is fully implicit (entries "
                "above the diagonal, as Gauss or Radau methods have), which the "
                "stage loop would misread silently."
            )

    def _eq_key(self) -> tuple:
        """Value key for ``__eq__``/``__hash__``, over the post-processed arrays."""
        return (
            self.name,
            self.A_exp.shape,
            self.A_exp.tobytes(),
            self.b_exp.tobytes(),
            self.c_exp.tobytes(),
            self.A_imp.shape,
            self.A_imp.tobytes(),
            self.b_imp.tobytes(),
            self.c_imp.tobytes(),
            self.no_explicit,
            self.no_implicit,
        )

    def __eq__(self, other: object) -> bool:
        """Checks (hash-based) whether two Butcher tableaux are equal."""
        if not isinstance(other, ButcherTableau):
            return NotImplemented
        return self._eq_key() == other._eq_key()

    def __hash__(self) -> int:
        """Returns a hash value for the Butcher tableau."""
        return hash(self._eq_key())

    def compute_a_imp_ii(self, stage: int) -> float:
        """Compute the diagonal entry of the implicit Butcher tableau.

        Args:
            stage: 1-indexed, matching the stages of the Butcher tableau.

        Returns:
            The diagonal entry of the implicit Butcher tableau for stage ``stage``.
        """
        if stage in self._per_stage:
            return self._per_stage[stage][1]
        return self._compute_a_imp_ii(stage)

    def _compute_a_imp_ii(self, stage: int) -> float:
        """See :meth:`compute_a_imp_ii`, computed from the arrays."""
        if self.has_final_stage and stage == self.n_stages:
            return 0.0  # for the last stage, only the b coefficients are active
        offset = int(not self.skipped_first_imp_stage)
        # a Python float: torch.compile cannot multiply a numpy scalar
        return float(self.A_imp[stage - 1][stage - offset])

    def compute_c_imp(self, stage: int) -> float:
        """Compute the implicit time node (as a fraction of ``dt``) for one stage.

        Args:
            stage: 1-indexed, matching :meth:`compute_a_imp_ii`; the final
                combination (``stage == self.n_stages``) reads ``c_imp[-1]``.

        Returns:
            The time node, as a fraction of ``dt`` past the step's start.
        """
        if stage in self._per_stage:
            return self._per_stage[stage][2]
        return self._compute_c_imp(stage)

    def _compute_c_imp(self, stage: int) -> float:
        """See :meth:`compute_c_imp`, computed from the arrays."""
        return self._slot_nodes_imp[stage]

    def slot_node_exp(self, slot: int) -> float:
        """The explicit node of a known slot (``c_idx`` of :meth:`stage_terms`).

        Args:
            slot: ``0`` for ``u_n``, ``k`` for the ``k``-th computed stage.

        Returns:
            The time node, as a fraction of ``dt`` past the step's start.
        """
        return self._slot_nodes_exp[slot]

    def slot_node_imp(self, slot: int) -> float:
        """The implicit node of a known slot (``c_idx`` of :meth:`stage_terms`).

        Args:
            slot: ``0`` for ``u_n``, ``k`` for the ``k``-th computed stage.

        Returns:
            The time node, as a fraction of ``dt`` past the step's start.
        """
        return self._slot_nodes_imp[slot]

    def compute_c_exp(self, stage: int) -> float:
        """Compute the explicit time node (as a fraction of ``dt``) for one stage.

        Args:
            stage: 1-indexed, matching :meth:`compute_c_imp`.

        Returns:
            The time node, as a fraction of ``dt`` past the step's start.
        """
        if stage in self._per_stage:
            return self._per_stage[stage][3]
        return self._compute_c_exp(stage)

    def _compute_c_exp(self, stage: int) -> float:
        """See :meth:`compute_c_exp`, computed from the arrays."""
        return self._slot_nodes_exp[stage]

    def stage_terms(
        self, stage: int
    ) -> tuple[list[tuple[float, int, int]], list[tuple[float, int, int]]]:
        """The already-known-stage contributions entering the RHS of stage ``stage``.

        Args:
            stage: 1-indexed, matching :meth:`compute_a_imp_ii`; the final
                combination (``stage == self.n_stages``) uses ``b_exp``/``b_imp``.

        Returns:
            ``(explicit_terms, implicit_terms)``, lists of ``(weight, known_idx,
            c_idx)`` with zero weights dropped. ``known_idx`` indexes the known
            stages (slot 0 is ``u_n``); ``c_idx`` is the slot whose node
            (:meth:`slot_node_exp` / :meth:`slot_node_imp`) the term is
            evaluated at, equal to ``known_idx``.
        """
        if stage in self._per_stage:
            return self._per_stage[stage][0]
        return self._compute_stage_terms(stage)

    def _compute_stage_terms(self, stage: int) -> tuple[list, list]:
        """See :meth:`stage_terms`, computed from the arrays."""
        is_final = self.has_final_stage and stage == self.n_stages

        def _exp_terms():
            if is_final:
                return [
                    (float(w), j, j)
                    for j, w in enumerate(self.b_exp)
                    if float(w) != 0.0
                ]
            row = self.A_exp[stage - 1]
            return [(float(row[j]), j, j) for j in range(stage) if float(row[j]) != 0.0]

        def _imp_terms():
            offset = int(not self.skipped_first_imp_stage)
            if is_final:
                return [
                    (float(w), j + offset, j + offset)
                    for j, w in enumerate(self.b_imp)
                    if float(w) != 0.0
                ]
            row = self.A_imp[stage - 1]
            return [
                (float(row[j - offset]), j, j)
                for j in range(offset, stage)
                if float(row[j - offset]) != 0.0
            ]

        return _exp_terms(), _imp_terms()

    def final_rate_weights(self) -> tuple[float, ...]:
        """The ``w`` of ``d_t u(t_{n+1}) ~ sum_i w_i (U_i - u_n) / dt``.

        For a stiffly accurate DIRK whose last stage is ``u_{n+1}``: with
        ``U_i - u_n = dt sum_j a_ij k_j``, ``w`` solves ``w^T A = e_s^T``, so the
        sum is the last stage's own rate ``k_s``, the one for which
        ``M k_s + A(u_{n+1}) = l`` holds to the solver tolerance.

        Returns:
            One weight per stage.

        Raises:
            ValueError: If the tableau is not a stiffly accurate DIRK with
                implicit stages, or if ``k_s`` also reads the rate at ``t_n``
                (Crank-Nicolson: not damped at infinity).
        """
        stages = range(1, self.n_stages + 1)
        diagonal = [self.compute_a_imp_ii(stage) for stage in stages]
        if self.has_final_stage or not self.no_explicit or 0.0 in diagonal:
            raise ValueError(
                f"{self.name!r}: the final rate needs a stiffly accurate, diagonally "
                "implicit tableau (the last stage is u_{n+1})."
            )
        # column 0 is u_n's slot, column k the k-th computed stage's
        matrix = np.zeros((self.n_stages, self.n_stages + 1))
        for stage in stages:
            matrix[stage - 1, stage] = diagonal[stage - 1]
            for weight, j, _ in self.stage_terms(stage)[1]:
                matrix[stage - 1, j] = weight
        last = np.zeros(self.n_stages)
        last[-1] = 1.0
        weights = np.linalg.solve(matrix[:, 1:].T, last)
        if abs(weights @ matrix[:, 0]) > 1e-10:
            raise ValueError(
                f"{self.name!r}: the rate at t_(n+1) reads the one at t_n (the "
                "method is not damped at infinity), it cannot be rebuilt from "
                "the stages of one step."
            )
        return tuple(float(w) for w in weights)

    def __repr__(self) -> str:
        """Pretty prints the explicit and implicit Butcher tableaux."""
        name = f"Butcher Tableau: {self.name}\n"

        exp_table = "Explicit Tableau:\n"
        for i in range(self.A_exp.shape[0]):
            row = " ".join(
                f"{self.A_exp[i, j]:.3f}" for j in range(self.A_exp.shape[1])
            )
            exp_table += f"{self.c_exp[i]:.3f} | {row}\n"
        exp_table += "        " + " ".join(f"{b:.3f}" for b in self.b_exp) + "\n"

        imp_table = "Implicit Tableau:\n"
        for i in range(self.A_imp.shape[0]):
            row = " ".join(
                f"{self.A_imp[i, j]:.3f}" for j in range(self.A_imp.shape[1])
            )
            imp_table += f"{self.c_imp[i]:.3f} | {row}\n"
        imp_table += "        " + " ".join(f"{b:.3f}" for b in self.b_imp) + "\n"

        if self.no_explicit:
            return name + "\n" + imp_table
        elif self.no_implicit:
            return name + "\n" + exp_table
        else:
            return name + "\n" + exp_table + "\n" + imp_table


def build_explicit_euler_tableau():
    """Builds the Butcher tableau for the explicit Euler method.

    Returns:
        The Butcher tableau for the explicit Euler method.
    """
    return ButcherTableau(
        "explicit Euler, 1st order, 1 stage explicit RK",
        A_exp=[[1]],
        b_exp=[1],
        # the node of the stored row, u_{n+1} (its RHS reads u_n at node 0)
        c_exp=[1],
    )


def build_rk2_tableau():
    """Builds the Butcher tableau for Heun's method.

    Heun's method is a 2nd order Runge-Kutta method,
    also known as the improved Euler method.

    Returns:
        The Butcher tableau for Heun's method.
    """
    return ButcherTableau(
        "RK2, explicit", A_exp=[[0, 0], [1, 0]], b_exp=[0.5, 0.5], c_exp=[0, 1]
    )


def build_ssprk3_tableau():
    """Builds the Butcher tableau for the 3rd order SSPRK method.

    The SSPRK3 method is a 3rd order strong stability preserving Runge-Kutta method.

    Returns:
        The Butcher tableau for the SSPRK3 method.
    """
    return ButcherTableau(
        "SSPRK3, 3rd order, 3-stage, explicit",
        A_exp=[[0, 0, 0], [1, 0, 0], [1 / 4, 1 / 4, 0]],
        b_exp=[1 / 6, 1 / 6, 2 / 3],
        c_exp=[0, 1, 1 / 2],
    )


def build_rk4_tableau():
    """Builds the Butcher tableau for the 4th order Runge-Kutta method.

    Returns:
        The Butcher tableau for the 4th order Runge-Kutta method.
    """
    return ButcherTableau(
        "RK4, explicit",
        A_exp=[[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 0]],
        b_exp=[1 / 6, 1 / 3, 1 / 3, 1 / 6],
        c_exp=[0, 0.5, 0.5, 1],
    )


def build_rk4_38_tableau():
    """Builds the Butcher tableau for the 4th order Runge-Kutta method with 3/8 rule.

    Returns:
        The Butcher tableau for the 4th order Runge-Kutta method with 3
    /8 rule.
    """
    return ButcherTableau(
        "RK4 with 3/8 rule, explicit",
        A_exp=[[0, 0, 0, 0], [1 / 3, 0, 0, 0], [-1 / 3, 1, 0, 0], [1, -1, 1, 0]],
        b_exp=[1 / 8, 3 / 8, 3 / 8, 1 / 8],
        c_exp=[0, 1 / 3, 2 / 3, 1],
    )


def build_implicit_euler_tableau():
    """Builds the Butcher tableau for the implicit Euler method.

    Returns:
        The Butcher tableau for the implicit Euler method.
    """
    return ButcherTableau(
        "implicit Euler (1st order, 1 stage implicit RK)",
        A_imp=[[1]],
        b_imp=[1],
        c_imp=[1],
    )


def build_crank_nicolson_tableau():
    """Builds the Butcher tableau for the implicit Crank-Nicolson method.

    Returns:
        The Butcher tableau for the implicit Crank-Nicolson method.
    """
    return ButcherTableau(
        "Crank-Nicolson (2nd order, 1 stage implicit RK)",
        A_imp=[[0, 0], [0.5, 0.5]],
        b_imp=[0.5, 0.5],
        c_imp=[0, 1],
    )


def build_qin_zhang_tableau():
    """Builds the Butcher tableau for the implicit Qin-Zhang method.

    Returns:
        The Butcher tableau for the implicit Qin-Zhang method.
    """
    return ButcherTableau(
        "Qin-Zhang (2nd order, 3 stage implicit RK)",
        A_imp=[[1 / 4, 0], [1 / 2, 1 / 4]],
        b_imp=[1 / 2, 1 / 2],
        c_imp=[1 / 4, 3 / 4],
    )


def build_pareschi_russo_tableau():
    """Builds the Butcher tableau for the implicit Pareschi-Russo method.

    Returns:
        The Butcher tableau for the implicit Pareschi-Russo method.
    """
    sq = 1 - np.sqrt(2) / 2
    return ButcherTableau(
        "Pareschi-Russo (2nd order, 2 stage implicit RK)",
        A_imp=[[sq, 0], [1 - sq, sq]],
        b_imp=[1 - sq, sq],
        c_imp=[sq, 1],
    )


def build_tr_bdf2_tableau():
    """Builds the Butcher tableau for the TR-BDF2 method.

    Bank et al. (1985) as a DIRK (Hosea & Shampine 1996): a trapezoidal stage to
    ``t_n + gamma dt``, ``gamma = 2 - sqrt(2)``, then BDF2. Second order, L-stable,
    stiffly accurate, stage order 2 (its first stage is explicit): the algebraic
    variables of an index-2 system (a pressure) keep the second order, which the
    two-stage SDIRK of Pareschi-Russo loses.

    Returns:
        The Butcher tableau for the TR-BDF2 method.
    """
    gamma = 2 - np.sqrt(2)
    d, w = gamma / 2, np.sqrt(2) / 4
    return ButcherTableau(
        "TR-BDF2 (2nd order, 3 stage implicit RK)",
        A_imp=[[0, 0, 0], [d, d, 0], [w, w, d]],
        b_imp=[w, w, d],
        c_imp=[0, gamma, 1],
    )


def build_crouzeix_tableau():
    """Builds the Butcher tableau for the implicit Crouzeix method.

    Returns:
        The Butcher tableau for the implicit Crouzeix method.
    """
    sq = np.sqrt(3) / 6
    return ButcherTableau(
        "Crouzeix (3rd order, 3 stage implicit RK)",
        A_imp=[[0.5 + sq, 0], [-2 * sq, 0.5 + sq]],
        b_imp=[0.5, 0.5],
        c_imp=[0.5 + sq, 0.5 - sq],
    )


def build_alexander_tableau():
    """Builds the Butcher tableau for the implicit Alexander method.

    Alexander (1977) is a 3rd order, 3 stage, L-stable SDIRK method.

    Returns:
        The Butcher tableau for the Alexander method.
    """
    gamma = 0.4358665215084590
    b1 = -(6 * gamma**2 - 16 * gamma + 1) / 4
    b2 = (6 * gamma**2 - 20 * gamma + 5) / 4
    return ButcherTableau(
        "Alexander (3rd order, 3 stage implicit RK)",
        A_imp=[
            [gamma, 0, 0],
            [(1 - gamma) / 2, gamma, 0],
            [b1, b2, gamma],
        ],
        b_imp=[b1, b2, gamma],
        c_imp=[gamma, (1 + gamma) / 2, 1],
    )


def build_dirk_3_4_tableau():
    """Builds the Butcher tableau for the DIRK(3,4) method.

    DIRK(3,4) is a 3rd order, 4 stage diagonally implicit RK method.

    Returns:
        The Butcher tableau for the DIRK(3,4) method.
    """
    return ButcherTableau(
        "3rd order, 4 stage diagonally implicit RK",
        A_imp=[
            [1 / 2, 0, 0, 0],
            [1 / 6, 1 / 2, 0, 0],
            [-1 / 2, 1 / 2, 1 / 2, 0],
            [3 / 2, -3 / 2, 1 / 2, 1 / 2],
        ],
        b_imp=[3 / 2, -3 / 2, 1 / 2, 1 / 2],
        c_imp=[1 / 2, 2 / 3, 1 / 2, 1],
    )


def build_dirk_4_5_tableau():
    """Builds the Butcher tableau for the DIRK(4,5) method.

    DIRK(4,5) is a 4th order, 5 stage diagonally implicit RK method.

    Returns:
        The Butcher tableau for the DIRK(4,5) method.
    """
    return ButcherTableau(
        "4th order, 5 stage diagonally implicit RK",
        A_imp=[
            [1 / 4, 0, 0, 0, 0],
            [-1 / 4, 1 / 4, 0, 0, 0],
            [1 / 8, 1 / 8, 1 / 4, 0, 0],
            [-3 / 2, 3 / 4, 3 / 2, 1 / 4, 0],
            [0, 1 / 6, 2 / 3, -1 / 12, 1 / 4],
        ],
        b_imp=[0, 1 / 6, 2 / 3, -1 / 12, 1 / 4],
        c_imp=[1 / 4, 0, 1 / 2, 1, 1],
    )


def build_imex_euler_tableau():
    """Builds the Butcher tableau for the implicit-explicit Euler method.

    Returns:
        The Butcher tableau for the implicit-explicit Euler method.
    """
    return ButcherTableau(
        "IMEX Euler (1st order IMEX RK with 1 stage)",
        A_exp=[[1]],
        b_exp=[1],
        c_exp=[1],
        A_imp=[[1]],
        b_imp=[1],
        c_imp=[1],
    )


def build_midpoint_tableau():
    """Builds the Butcher tableau for the implicit-explicit midpoint method.

    Returns:
        The Butcher tableau for the implicit-explicit midpoint method.
    """
    return ButcherTableau(
        "Midpoint method (2nd order IMEX RK with 2 stages)",
        A_exp=[[0, 0], [0.5, 0]],
        b_exp=[0, 1],
        c_exp=[0, 0.5],
        A_imp=[[0, 0], [0, 0.5]],
        b_imp=[0, 1],
        c_imp=[0, 0.5],
    )


def build_ars222_tableau():
    """Builds the Butcher tableau for the ARS(2,2,2) method.

    ARS(2,2,2) is a 2nd order IMEX Runge-Kutta method with 2 stages,
    proposed by Ascher, Ruuth, and Spiteri in 1997.

    Returns:
        The Butcher tableau for the ARS(2,2,2) method.
    """
    sq = np.sqrt(2) / 2
    return ButcherTableau(
        "ARS(2,2,2) (2nd order IMEX RK with 2 stages)",
        A_exp=[[1 - sq, 0], [-sq, 1 + sq]],
        b_exp=[-sq, 1 + sq],
        c_exp=[1 - sq, 1],
        A_imp=[[1 - sq, 0], [sq, 1 - sq]],
        b_imp=[sq, 1 - sq],
        c_imp=[1 - sq, 1],
    )


if __name__ == "__main__":
    print(build_explicit_euler_tableau())
    print(build_rk2_tableau())
    print(build_rk4_tableau())
    print(build_rk4_38_tableau())
    print(build_implicit_euler_tableau())
    print(build_crank_nicolson_tableau())
    print(build_qin_zhang_tableau())
    print(build_pareschi_russo_tableau())
    print(build_crouzeix_tableau())
    print(build_alexander_tableau())
    print(build_dirk_3_4_tableau())
    print(build_dirk_4_5_tableau())
    print(build_imex_euler_tableau())
    print(build_midpoint_tableau())
    print(build_ars222_tableau())
