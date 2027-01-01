"""Physical model for Galerkin (FEM/DG) schemes.

Holds the interior weak forms and the boundary conditions of the whole problem,
as a PINN model holds its residuals.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Sequence

from scimba_jax.physical_models.abstract_physical_model import stack_models
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryCondition,
    Dirichlet,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic

WEAK_FORMS_TYPE = dict[str, object]
BOUNDARY_CONDITIONS_TYPE = dict[str, AbstractBoundaryCondition]


class AbstractPhysicalWeakModel(ScimbaPytree):
    """A variational problem: interior weak forms plus boundary conditions.

    Args:
        dim: Space dimension of the problem.
    """

    # dim is static (an int); the dictionaries are dynamic (see NOTES.md).
    weak_forms = dynamic()
    boundary_conditions = dynamic()

    def __init__(self, dim: int):
        self.dim = dim
        #: label -> interior weak form, integrated over the cells.
        self.weak_forms: WEAK_FORMS_TYPE = {}
        #: label -> prescribed boundary data; the scheme decides how to impose it.
        self.boundary_conditions: BOUNDARY_CONDITIONS_TYPE = {}

    def pre_computation_without_diff(self, field: Any, samples: Any = None) -> dict:
        """Quantities of the whole solution, computed before each assembly.

        Read by the forms with ``self.pre_computed(name)``; every value is
        ``stop_gradient``-ed. See :mod:`scimba_jax.physical_models.pre_computation`.

        Args:
            field: The solution: the scheme's variables holding the current
                DOFs (Dirichlet data lifted in FEM), a list for a multi-space
                scheme. It answers ``local_evaluate``, ``evaluate`` and
                ``critical_points``.
            samples: ``None`` (a Galerkin scheme integrates on its mesh).

        Returns:
            A (possibly empty) dict of JAX arrays.
        """
        return {}

    def pre_computation(self, field: Any, samples: Any = None) -> dict:
        """Same as :meth:`pre_computation_without_diff`, differentiated.

        Requires ``linearization="jvp"`` for an exact Newton.

        Args:
            field: The solution, as for :meth:`pre_computation_without_diff`.
            samples: ``None``.

        Returns:
            A (possibly empty) dict of JAX arrays.
        """
        return {}

    @classmethod
    def from_weak_form(
        cls,
        weak_form: Any,
        dirichlet: Callable | None = None,
        dim: int | None = None,
    ) -> "AbstractPhysicalWeakModel":
        """Build a model for the common case: one interior form, one Dirichlet.

        Args:
            weak_form: The interior weak form.
            dirichlet: Prescribed value ``x -> (out_dim,)`` on the whole
                boundary.
            dim: Space dimension; taken from ``weak_form.dim`` when omitted.

        Returns:
            The assembled model.
        """
        model = cls(dim=getattr(weak_form, "dim", None) if dim is None else dim)
        model.add_weak_form("main", weak_form)
        if dirichlet is not None:
            model.add_boundary_condition("boundary", Dirichlet(dirichlet))
        return model

    # ---- registration --------------------------------------------------
    def add_weak_form(self, label: str, weak_form: object) -> None:
        """Register an interior weak form.

        Args:
            label: Name identifying it.
            weak_form: The weak form, integrated over the cells.
        """
        if label in self.weak_forms:
            warnings.warn(f"replacing weak form {label}", RuntimeWarning)
        self.weak_forms[label] = weak_form

    def add_boundary_condition(
        self, label: str, condition: AbstractBoundaryCondition
    ) -> None:
        """Register a boundary condition.

        Args:
            label: Name identifying it.
            condition: The prescribed boundary data.
        """
        if label in self.boundary_conditions:
            warnings.warn(f"replacing boundary condition {label}", RuntimeWarning)
        self.boundary_conditions[label] = condition

    # ---- accessors -----------------------------------------------------
    @property
    def weak_form(self):
        """The single interior weak form, for schemes that assume exactly one.

        Returns:
            The only entry of :attr:`weak_forms`.

        Raises:
            ValueError: If there is not exactly one.
        """
        if len(self.weak_forms) != 1:
            raise ValueError(
                f"weak_form expects exactly one interior weak form, "
                f"got {len(self.weak_forms)}: {list(self.weak_forms)}"
            )
        return next(iter(self.weak_forms.values()))

    def get_weak_forms(self) -> WEAK_FORMS_TYPE:
        """Interior weak forms.

        Returns:
            The ``label -> weak form`` dictionary.
        """
        return self.weak_forms

    def get_boundary_conditions(self) -> BOUNDARY_CONDITIONS_TYPE:
        """Prescribed boundary data.

        Returns:
            The ``label -> condition`` dictionary.
        """
        return self.boundary_conditions

    def dirichlet_conditions(self) -> list[Dirichlet]:
        """Every registered Dirichlet condition.

        Returns:
            The Dirichlet conditions, in registration order.
        """
        return [
            c for c in self.boundary_conditions.values() if isinstance(c, Dirichlet)
        ]

    @classmethod
    def create_batch(
        cls, model_list: Sequence["AbstractPhysicalWeakModel"]
    ) -> "AbstractPhysicalWeakModel":
        """Stack a list of models into one model whose leaves are batched.

        What varies between models must be a leaf; a varying functional
        coefficient goes through an ``AbstractFunctionalField``. A model that
        is not an instance of ``cls`` raises ``ValueError`` (:func:`stack_models`).

        Args:
            model_list: The models to stack, all of the same class.

        Returns:
            The batched model.
        """
        return stack_models(cls, model_list)
