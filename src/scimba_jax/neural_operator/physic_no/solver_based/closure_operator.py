"""A FEM solver operator whose weak form carries a learned closure.

:class:`~.galerkin_operator.FEMSolverOperator` learns the basis of the space.
Here the space is a plain FE space and what learns sits in the PDE: a closure
of the weak form (a stabilisation coefficient, a subgrid coefficient), a
pytree with its own ``trainable`` declarations. Encoder: the PDE and the
closure become the closed scheme. Propagator and decoder are the parent's (the
solve, differentiated by the implicit function theorem; the FE expansion).

A closure that makes the scheme nonlinear (a ``tau`` depending on ``u``) is
solved by the same Newton; ``warm_start`` gives it its starting point, the
solution of the PDE closed by a reference closure (the classical one).
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import scimba
from scimba_jax.neural_operator.physic_no.solver_based.galerkin_operator import (
    FEMSolverOperator,
)
from scimba_jax.utils.scimba_pytree import trainable


class FEMClosureOperator(FEMSolverOperator):
    """A FEM scheme whose weak form holds a learned closure, as a neural operator.

    Args:
        variables: The FE space (an analytic basis: nothing to learn there).
        closure: The learned part of the weak form, e.g. a
            :class:`~scimba_jax.physical_models.classical_weakform.supg_weak_form.LearnedSUPGTau`.
        closed_model_fn: ``(pde, closure) -> weak model``, the physics written by
            the user; a stable object (a module-level function).
        solver: See :class:`~.galerkin_operator.GalerkinSolverOperator`.
        out_dim: Number of solution components.
        scheme_class: The scheme class; ``EllipticFEscheme`` by default.
        warm_start: A reference closure (e.g. ``ClassicalSUPGTau()``), frozen:
            the scheme it closes is solved first and its solution starts the
            Newton of the learned one. ``None``: the scheme's zero DOFs.
        **scheme_kwargs: Passed to the scheme.
    """

    closure: Any = None

    def __init__(
        self,
        variables: Any,
        closure: Any,
        closed_model_fn: Callable,
        solver: Any = None,
        out_dim: int = 1,
        scheme_class: Any = None,
        warm_start: Any = None,
        **scheme_kwargs: Any,
    ):
        super().__init__(
            variables,
            solver=solver,
            out_dim=out_dim,
            scheme_class=scheme_class,
            **scheme_kwargs,
        )
        self.closure = closure
        self.closed_model_fn = closed_model_fn
        # a barrier: a learned reference closure is not trained through here
        self.warm_start = None if warm_start is None else trainable(warm_start, False)

    def encoder(self, pde: Any) -> Any:
        """The PDE closed by the current closure (read from ``self``), as a scheme.

        Args:
            pde: This PDE's model, as ``closed_model_fn`` expects it.

        Returns:
            The scheme, a pytree; with ``warm_start``, the pair ``(scheme,
            reference scheme)``.
        """
        scheme = self.scheme_factory(
            self.closed_model_fn(pde, self.closure), self.variables
        )
        if self.warm_start is None:
            return scheme
        reference = self.scheme_factory(
            self.closed_model_fn(pde, self.warm_start), self.variables
        )
        return scheme, reference

    def propagator_with_report(self, scheme: Any, dofsl_init: Any = None) -> Any:
        """The solve, started from the reference solution with ``warm_start``.

        The reference solve is cut from the gradient: the implicit gradient
        of a root does not depend on the starting point.

        Args:
            scheme: What :meth:`encoder` returned.
            dofsl_init: Initial iterate (ignored with ``warm_start``).

        Returns:
            ``(dofs, report)`` of the closed scheme's solve.
        """
        if not isinstance(scheme, tuple):
            return super().propagator_with_report(scheme, dofsl_init)
        scheme, reference = scheme
        start, _ = super().propagator_with_report(reference)
        start = scimba.lax.stop_gradient(start)
        return super().propagator_with_report(scheme, start)

    def with_closure(self, closure: Any) -> "FEMClosureOperator":
        """The same operator with another closure (e.g. one fitted offline).

        Args:
            closure: The closure.

        Returns:
            A copy; ``self`` is unchanged.
        """
        clone = copy.copy(self)
        clone.closure = closure
        return clone

    def ndof(self) -> int:
        """Number of learned parameters (``auto_partition`` of the operator).

        Returns:
            The number of optimised reals: the closure's, plus the space's if
            its basis declares some.
        """
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_partition,
        )

        active, _ = auto_partition(self)
        theta, _ = scimba.ravel(active)
        return int(scimba.xp.size(theta))


__all__ = ["FEMClosureOperator"]
