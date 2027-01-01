r"""Physics-informed U-Net: a :class:`UNet` predicts the DOFs of a Q1 expansion.

``u(x) = sum_i beta_i phi_i(x)`` is C0 (zero second derivatives in each cell):
use a first-order loss (Deep Ritz, Galerkin residual).
"""

from __future__ import annotations

from typing import Callable

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.unet import UNet
from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.neural_operator.physic_no.grid_based.field_encoding import (
    count_encoded_fields,
    interior_rhs_callables,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class PhysicInformedUnet(AbstractPhysicNO):
    """U-Net whose output is read as the DOFs of a frozen Q1 expansion.

    Args:
        grid_data: the grid carrying the DOFs,
        in_channels: number of fields the encoder produces (see
            :meth:`count_encoded_fields`),
        model_size: size of the solution (1 for a scalar),
        key: a PRNG state,
        model_type: the model's variables; default ``"x"``,
        type_model: ``"scalar"``, ``"vect"`` or ``"field"``; default
            ``"scalar"``,
        quad_order: quadrature order of the FEM mesh; default 3,
        storage: precompute the face quadrature at construction (needed for a
            Galerkin residual only); default False,
        **unet_kwargs: passed to the :class:`UNet` (``levels``,
            ``base_channels``, ``skip``, ``pooling``, ``use_coordinates``...).
    """

    def __init__(
        self,
        grid_data: GridData,
        in_channels: int,
        model_size: int,
        key: KEY_TYPE,
        model_type: str = "x",
        type_model: str = "scalar",
        quad_order: int = 3,
        storage: bool = False,
        **unet_kwargs,
    ):
        super().__init__(
            model_type=model_type, model_size=model_size, type_model=type_model
        )
        self.grid_data = grid_data
        self.unet = UNet(grid_data, in_channels, model_size, key, **unet_kwargs)
        self.in_channels = in_channels
        self.shape = tuple(grid_data.grid_refinement)

        # ── The Q1 FEM space used as decoder (`n` points, `n - 1` cells) ──
        dim = grid_data.dim
        bounds = scimba.xp.asarray(grid_data.domain.bounds, dtype=float)
        lower, extent = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
        affine = InvertibleFunction(
            lambda x, _l=lower, _e=extent: _l + _e * x,
            lambda y, _l=lower, _e=extent: (y - _l) / _e,
        )
        mesh = Mesh(
            dim=dim,
            n_cells=tuple(n - 1 for n in self.shape),
            ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
            mapping=Mapping(mappings=[affine]),
            storage=storage,
        )
        basis = AnalyticBasis(
            nb_basis=2**dim,  # Q1: (order + 1)^dim
            out_dim=model_size,
            mesh=mesh,
            local_basis=LocalBasis(local_lagrange_basis, order=1, out_dim=model_size),
            basis_type="scalar",
        )
        # Frozen: the decoder is data (`ndof() == unet.ndof()`).
        self.variables = trainable(
            VariablesFE(basis=basis, nb_variables=model_size), False
        )

    @staticmethod
    def model_callables(physical_model: AbstractPhysicalModel) -> list[Callable]:
        """The PDE's callables the encoder evaluates on the grid.

        Args:
            physical_model: the physical model.

        Returns:
            The callables (:func:`~.field_encoding.interior_rhs_callables`).
        """
        return interior_rhs_callables(physical_model)

    @classmethod
    def count_encoded_fields(
        cls, physical_model: AbstractPhysicalModel, grid_data: GridData
    ) -> int:
        """Count the channels the default encoder will produce.

        Args:
            physical_model: a representative model of the family,
            grid_data: the grid.

        Returns:
            The channel count, to pass as ``in_channels``.
        """
        point = grid_data.grid.reshape(-1, grid_data.dim)[0]
        return count_encoded_fields(physical_model, point)

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        """Evaluate the PDE's callables on the grid (under ``stop_gradient``).

        Args:
            physical_model: the physical model.

        Returns:
            The fields stacked as channels, ``(*shape, in_channels)``.
        """
        points = self.grid_data.grid.reshape(-1, self.grid_data.dim)
        fields = [
            scimba.vmap(f)(points).reshape(*self.shape, -1)
            for f in self.model_callables(physical_model)
        ]
        # The PDE's data is an input: nothing flows back.
        return scimba.lax.stop_gradient(scimba.xp.concatenate(fields, axis=-1))

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The U-Net, from fields on the grid to the expansion's DOFs.

        Args:
            alpha: the encoder's output.

        Returns:
            The DOFs, ``(*shape, model_size)``.
        """
        return self.unet(alpha)

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The Q1 expansion evaluated at the requested point.

        Args:
            beta: the DOFs,
            *args: the features; the first is the spatial point.

        Returns:
            The solution at that point.
        """
        dofs = beta.reshape(self.variables.n_nodes_total, self.model_size)
        return self.variables.local_evaluate_pure(self.variables, dofs, args[0])

    def ndof(self) -> int:
        """The number of learned parameters (those of the U-Net).

        Returns:
            The parameter count.
        """
        return self.unet.ndof()

    def alpha_shape(self) -> tuple[int, ...]:
        """The shape of the encoder's output.

        Returns:
            The shape.
        """
        return (*self.shape, self.in_channels)

    def beta_shape(self) -> tuple[int, ...]:
        """The shape of the propagator's output (the DOFs).

        Returns:
            The shape.
        """
        return (*self.shape, self.model_size)
