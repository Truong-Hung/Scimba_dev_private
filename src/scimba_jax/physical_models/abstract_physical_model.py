"""Physical models."""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.physical_models.abstract_residuals import DataResidual, PhysicalResidual
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic

# RESIDUALS_TYPE = dict[str, AbstractResidual]
PHYSICAL_RESIDUALS_TYPE = dict[str, PhysicalResidual]
DATA_RESIDUALS_TYPE = dict[str, DataResidual]


def stack_models(cls: type, model_list: Sequence[Any]) -> Any:
    """Stack models of one class into one model whose leaves are batched.

    The body of the ``create_batch`` classmethods of the physical models.

    Args:
        cls: The class every model must be an instance of.
        model_list: The models to stack.

    Returns:
        The batched model.

    Raises:
        ValueError: If a model is not an instance of ``cls``.
    """
    if not all(isinstance(model, cls) for model in model_list):
        raise ValueError("all the models to batch must be instances of %s" % str(cls))
    _, treedef = scimba.tree_util.tree_flatten(model_list[0])
    all_leaves = [scimba.tree_util.tree_flatten(m)[0] for m in model_list]
    stacked = [scimba.xp.stack(leaves) for leaves in zip(*all_leaves)]
    return scimba.tree_util.tree_unflatten(treedef, stacked)


class AbstractPhysicalModel(ScimbaPytree):
    """A physical model: its residuals (physical and data) on a domain.

    Args:
        main_domain: Volumetric space domain, or ``None`` for time-only models.
        time_domain: Time interval ``(t0, T)``, or ``None`` for steady models.
    """

    dim: int
    physical_residuals: dict = dynamic()
    data_residuals: dict = dynamic()

    def __init__(
        self,
        main_domain: VolumetricDomain | None = None,
        time_domain: tuple[float, float] | None = None,
    ):
        self.main_domain = main_domain
        self.time_domain = tuple() if time_domain is None else time_domain
        self.dim = (0 if self.main_domain is None else self.main_domain.dim) + int(
            time_domain is not None
        )

        assert (self.main_domain is not None) or (len(self.time_domain) == 2), (
            "a physical model must have a space domain or a time domain"
        )
        assert (self.main_domain is None) or self.main_domain.is_main_domain, (
            "the space domain of an physical model must be a main domain"
        )

        self.boundaries = {}
        if self.main_domain is not None:
            try:
                self.boundaries = self.main_domain.get_all_boundaries()
            except NotImplementedError:
                self.boundaries = {group: {} for group in self.main_domain.boundaries}

        self.physical_residuals = {}
        self.data_residuals = {}

    def pre_computation_without_diff(self, field: Any, samples: Any = None) -> dict:
        """Pre-compute quantities before each optimisation step (e.g. ``psi_axis``).

        The ``Projector`` applies ``stop_gradient`` to every value. See
        :mod:`scimba_jax.physical_models.pre_computation`.

        Args:
            field: The current approximation space.
            samples: The collocation points of the step.

        Returns:
            A (possibly empty) dict of JAX arrays.
        """
        return {}

    def get_physical_residuals(self) -> PHYSICAL_RESIDUALS_TYPE:
        """Return the model's physical residuals, keyed by label.

        Returns:
            The dict mapping residual label to physical residual.
        """
        return self.physical_residuals

    def get_data_residuals(self) -> DATA_RESIDUALS_TYPE:
        """Return the model's data residuals, keyed by label.

        Returns:
            The dict mapping residual label to data residual.
        """
        return self.data_residuals

    def add_data_residual(self, label: str, residual: DataResidual):
        """Register a data residual under ``label``, warning on overwrite.

        Args:
            label: Key under which the residual is stored.
            residual: The data residual to register.
        """
        if label in self.data_residuals:
            warnings.warn("replacing data residual %s" % label, RuntimeWarning)
        self.data_residuals[label] = residual

    def add_on_every_boundary(self, residual_class: type, **kwargs: Any) -> None:
        """Register ``residual_class(domain=boundary, **kwargs)`` on every boundary.

        Stored under the boundary's label, as ``physical_residuals[label]``.

        Args:
            residual_class: The boundary residual class.
            **kwargs: Its other arguments.
        """
        for label, boundary in self.boundaries.items():
            self.physical_residuals[label] = residual_class(domain=boundary, **kwargs)

    def add_initial_condition(self, residual_class: type, **kwargs: Any) -> None:
        """Register the initial condition, on the main domain at ``t0``.

        Stored under ``"ic " + main label``, built as
        ``residual_class(domain=main_domain, time_domain=(t0,), **kwargs)``.

        Args:
            residual_class: The initial residual class.
            **kwargs: Its other arguments.
        """
        label = "ic " + self.main_domain.get_label()
        self.physical_residuals[label] = residual_class(
            domain=self.main_domain, time_domain=(self.time_domain[0],), **kwargs
        )

    @classmethod
    def create_batch(
        cls, model_list: Sequence[AbstractPhysicalModel]
    ) -> AbstractPhysicalModel:
        """Creates a batch of instances of AbstractPhysicalModel.

        A model that is not an instance of ``cls`` raises ``ValueError``
        (:func:`stack_models`).

        Args:
            model_list: the list of models to stack

        Returns:
            the batch of models.
        """
        return stack_models(cls, model_list)
