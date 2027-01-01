"""The semilinear structure of phase T2: ``z' = -M^-1 (K(mu) z + f) - M^-1 N_r(z)``.

A semilinear problem is given as two :class:`TimeProblem` s sharing the FE
space and the Dirichlet data: ``linear`` (a residual affine in ``u``: the
diffusion, with its source and lifting) and ``nonlinear`` (the reaction).
:class:`SemilinearTimeProblem` is their sum, stepped by the FOM flows of
``ode_approx`` like any :class:`TimeProblem`.

The reduced model keeps the split. The linear part ``K_r(mu)`` is the
operator interpolation of the linear problem (exact when it is affine in
``mu``), precomputed; the nonlinear part ``N_r`` is hyper-reduced on its own
(ECSW or DEIM). The two parts feed ``ImexEulerFlow`` (implicit linear part,
explicit reaction) and, in the eigenbasis of the symmetric ``K_r``,
``ExponentialEulerFlow`` (:class:`ModalField`).
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.rom.time_snapshots import TimeProblem, extend
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "ExplicitPart",
    "ImplicitPart",
    "ModalField",
    "ModalStep",
    "SemilinearField",
    "SemilinearTimeProblem",
]


class SumField(ScimbaPytree):
    """``(t, v, mu) -> sum of the FOM fields`` (the semilinear FOM).

    Args:
        fields: The :class:`~scimba_jax.rom.time_snapshots.FOMField` s.
    """

    def __init__(self, fields: Any):
        self.fields = tuple(fields)
        self.free = self.fields[0].free

    def __call__(self, t: Any, v: Any, mu: Any) -> Any:
        """The sum of the right-hand sides.

        Args:
            t: The time.
            v: ``(N,)``.
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        out = self.fields[0](t, v, mu)
        for field in self.fields[1:]:
            out = out + field(t, v, mu)
        return out


class SemilinearTimeProblem(TimeProblem):
    """``R = R_linear + R_nonlinear``: two schemes of one space, one FOM.

    The inner problem (lifting, free DOFs, initial state, spaces) is the
    linear one; ``nonlinear`` is the second :class:`TimeProblem`. Both must
    carry the same Dirichlet data.

    Args:
        build_linear: ``(shared, mu, t) -> scheme``, residual affine in ``u``
            (module-level function).
        build_nonlinear: Same, the nonlinear part (``0`` at ``u = 0`` is not
            required: the lifting is read by both).
        initial: ``(shared, mu) -> (N,)``.
        shared: What both schemes read.
    """

    def __init__(
        self, build_linear: Any, build_nonlinear: Any, initial: Any, shared: Any = None
    ):
        super().__init__(build_linear, initial, shared)
        self.nonlinear = TimeProblem(build_nonlinear, initial, shared)

    def fom_field(self, mu0: Any) -> SumField:
        """The FOM field of the sum (eager).

        Args:
            mu0: A concrete parameter.

        Returns:
            The :class:`SumField`.
        """
        return SumField([super().fom_field(mu0), self.nonlinear.fom_field(mu0)])


class ImplicitPart(ScimbaPytree):
    """The stiff part as a vector field: ``-M^-1 (K_r z + f_r)`` (``ImexEulerFlow``).

    ``K_r`` and ``f_r`` come from the (exact) operator interpolation of the
    linear problem, with its source and lifting.

    Args:
        problem: The inner linear ``ParametricProblem``.
        hyper: Its fitted hyper-reduction (online view).
        mass_inverse: ``(n, n)``.
        mask: ``(n,)`` or None.
    """

    def __init__(self, problem: Any, hyper: Any, mass_inverse: Any, mask: Any = None):
        self.problem = problem
        self.hyper = hyper
        self.mass_inverse = mass_inverse
        self.mask = mask

    def linear_system(self, t: Any, mu: Any) -> tuple:
        """``(K_r, f_r)`` (rows of masked modes zero).

        Args:
            t: The time.
            mu: The parameter.

        Returns:
            ``((n, n), (n,))``.
        """
        k, f = self.hyper.linear_system(self.problem, extend(mu, t))
        if self.mask is not None:
            k, f = k * self.mask[:, None], f * self.mask
        return k, f

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """``-M^-1 (K_r z + f_r)``.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        k, f = self.linear_system(t, mu)
        return -(self.mass_inverse @ (k @ z + f))


class ExplicitPart(ScimbaPytree):
    """The reaction as a vector field: ``-M^-1 Phi^T R_N`` (``ImexEulerFlow``).

    Args:
        problem: The inner nonlinear ``ParametricProblem``.
        hyper: Its fitted hyper-reduction (online view).
        mass_inverse: ``(n, n)``.
        mask: ``(n,)`` or None.
    """

    def __init__(self, problem: Any, hyper: Any, mass_inverse: Any, mask: Any = None):
        self.problem = problem
        self.hyper = hyper
        self.mass_inverse = mass_inverse
        self.mask = mask

    def residual(self, t: Any, z: Any, mu: Any) -> Any:
        """``Phi^T R_N`` (hyper-reduced, masked).

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        r, _ = self.hyper.galerkin(self.problem, extend(mu, t), z)
        return r if self.mask is None else r * self.mask

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """``-M^-1 Phi^T R_N``.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return -(self.mass_inverse @ self.residual(t, z, mu))


class SemilinearField(ScimbaPytree):
    """The split reduced field ``(t, z, mu) -> implicit + explicit`` (pytree).

    Their sum is the full Galerkin field, a plain vector field for any flow;
    the two parts are disjoint pytrees, so an ``ImexEulerFlow`` holds every
    weight once.

    Args:
        implicit: The :class:`ImplicitPart`.
        explicit: The :class:`ExplicitPart`.
    """

    def __init__(self, implicit: ImplicitPart, explicit: ExplicitPart):
        self.implicit_part = implicit
        self.explicit_part = explicit

    @property
    def problem(self) -> Any:
        """The linear inner problem (lifting, free DOFs, shared data).

        Returns:
            The ``ParametricProblem``.
        """
        return self.implicit_part.problem

    @property
    def mass_inverse(self) -> Any:
        """``M_r^-1``.

        Returns:
            ``(n, n)``.
        """
        return self.implicit_part.mass_inverse

    @property
    def mask(self) -> Any:
        """The mask of the unknowns, or None.

        Returns:
            ``(n,)`` or None.
        """
        return self.implicit_part.mask

    def linear_system(self, t: Any, mu: Any) -> tuple:
        """``(K_r, f_r)`` of the linear part.

        Args:
            t: The time.
            mu: The parameter.

        Returns:
            ``((n, n), (n,))``.
        """
        return self.implicit_part.linear_system(t, mu)

    def nonlinear_residual(self, t: Any, z: Any, mu: Any) -> Any:
        """``Phi^T R_N``.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return self.explicit_part.residual(t, z, mu)

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The full right-hand side.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return self.implicit_part(t, z, mu) + self.explicit_part(t, z, mu)

    def residual(self, t: Any, z: Any, mu: Any) -> Any:
        """``K_r z + f_r + Phi^T R_N`` (the weak residual, level 1).

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        k, f = self.linear_system(t, mu)
        return k @ z + f + self.nonlinear_residual(t, z, mu)

    def n_entity_programs(self) -> int:
        """Entity programs per evaluation (both parts).

        Returns:
            The count.
        """
        return int(
            self.implicit_part.hyper.n_entity_programs()
            + self.explicit_part.hyper.n_entity_programs()
        )


def _eigh(field: SemilinearField, t: Any, mu: Any) -> tuple:
    """Eigen-decomposition of the symmetrised ``K_r(t, mu)``: ``(lambda, V)``."""
    k, _ = field.linear_system(t, mu)
    return scimba.xp.linalg.eigh(0.5 * (k + k.T))


class ModalField(ScimbaPytree):
    """``(t, w, mu) -> [a, nu]`` (or ``[a, nu, g]``): the modal field of exp. flows.

    In the eigenbasis ``V`` of the symmetric ``K_r`` (``w = V^T z``):
    ``w' = a(w) - nu w`` with ``nu = lambda(K_r)``. Unsplit
    (``ExponentialEulerFlow``): ``a = -V^T (f_r + Phi^T R_N(V w))`` (frozen at
    the step's start). Split (``ImexExponentialFlow``): ``a = -V^T f_r`` and
    the explicit rate ``g = -V^T Phi^T R_N(V w)``. The decomposition of the
    ``r x r`` matrix is redone at each call (it depends on ``mu``); the cost
    does not depend on ``N``.

    Args:
        field: The :class:`SemilinearField`; its mass must be the identity.
        split: Return ``[a, nu, g]`` instead of ``[a, nu]``.
    """

    def __init__(self, field: SemilinearField, split: bool = False):
        self.field = field
        self.split = bool(split)

    def __call__(self, t: Any, w: Any, mu: Any) -> Any:
        """``[a(w), nu]`` or ``[a, nu, g(w)]``.

        Args:
            t: The time.
            w: ``(n,)``, the modal coordinates.
            mu: The parameter.

        Returns:
            ``(2 n,)`` or ``(3 n,)``.
        """
        lam, v = _eigh(self.field, t, mu)
        _, f = self.field.linear_system(t, mu)
        reaction = self.field.nonlinear_residual(t, v @ w, mu)
        if self.split:
            return scimba.xp.concatenate([-(v.T @ f), lam, -(v.T @ reaction)])
        return scimba.xp.concatenate([-(v.T @ (f + reaction)), lam])


class ModalStep(ScimbaPytree):
    """``step(t, z, mu)``: ``V^T``, one step of the modal flow, ``V``.

    Args:
        flow: An ``ExponentialEulerFlow`` whose field is a :class:`ModalField`.
        field: The :class:`SemilinearField` (gives ``V``).
    """

    def __init__(self, flow: Any, field: SemilinearField):
        self.flow = flow
        self.field = field

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """One step in the eigenbasis.

        Args:
            t: The time, a one-entry array.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        _, v = _eigh(self.field, t, mu)
        return v @ self.flow.step(self.flow, t, v.T @ z, mu)
