"""A Galerkin solver whose learned basis depends on the PDE it solves.

``phi_theta(x, z)`` with ``z = latent(code(pde))``. Encoder: ``pde -> (pde,
code)``. Propagator: ``z``, conditioned basis, scheme, solve; returns the DOFs
then ``z``. Decoder: the expansion of this PDE at one point.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable

import scimba
from scimba_jax.neural_operator.physic_no.solver_based.galerkin_operator import (
    GalerkinSolverOperator,
    SchemeFactory,
    _network_of,
    substitute_network,
)

NDARRAY_TYPE = scimba.xp.ndarray


def with_latent(network: Any, z: NDARRAY_TYPE) -> Any:
    """The same network (shallow copy) carrying ``z``, or ``network.with_latent(z)``.

    Args:
        network: The basis network.
        z: The latent code of this PDE, ``(latent_size,)``.

    Returns:
        A network carrying ``z``.

    Raises:
        AttributeError: If the network has neither ``with_latent`` nor ``z``.
    """
    if hasattr(network, "with_latent"):
        return network.with_latent(z)
    if not hasattr(network, "z"):
        raise AttributeError(
            f"{type(network).__name__} cannot be conditioned: it needs either a "
            "`with_latent(z)` method or a `z` field. A conditioned network holds "
            "the latent code as a LEAF and stays a function of x -- see the "
            "module docstring for why."
        )
    clone = copy.copy(network)
    clone.z = z
    return clone


class ConditionedGalerkinOperator(GalerkinSolverOperator):
    """A Galerkin solver operator whose basis is conditioned by the PDE's data.

    Args:
        variables: The approximation space. Its basis must carry a network that
            :func:`with_latent` can condition.
        code_fn: ``pde -> code``, a stable object (module function or kept
            closure, never a rebuilt lambda).
        latent_net: ``code -> z``, or ``None`` when the code is ``z`` (oracle).
        latent_size: Length of ``z``. Read off the space's current network when
            omitted.
        scheme_factory: See :class:`~.galerkin_operator.GalerkinSolverOperator`.
        solver: Idem.
        out_dim: Idem.
        weak_model_fn: Idem.

    Attributes:
        code_fn: What is read off the PDE.
        latent_net: What turns it into ``z``, or ``None``.
    """

    code_fn: Callable = None
    latent_net: Any = None

    def __init__(
        self,
        variables: Any,
        code_fn: Callable,
        latent_net: Any = None,
        latent_size: int | None = None,
        scheme_factory: Callable | None = None,
        solver: Any = None,
        out_dim: int = 1,
        weak_model_fn: Callable | None = None,
    ):
        GalerkinSolverOperator.__init__(
            self,
            variables,
            scheme_factory=scheme_factory,
            solver=solver,
            out_dim=out_dim,
            weak_model_fn=weak_model_fn,
        )
        self.code_fn = code_fn
        self.latent_net = latent_net
        # Read off the network's `z` placeholder, which has the final shape.
        if latent_size is None:
            latent_size = int(scimba.xp.size(_network_of(variables).z))
        self.latent_size = latent_size

    # ------------------------------------------------------------------
    # The latent code
    # ------------------------------------------------------------------
    def code(self, pde: Any) -> NDARRAY_TYPE:
        """What is read off the PDE (``code_fn`` by default; subclasses override).

        Args:
            pde: The model of this PDE.

        Returns:
            The code, flat.

        Raises:
            ValueError: If no ``code_fn`` was given and nothing overrode this.
        """
        if self.code_fn is None:
            raise ValueError(
                f"{type(self).__name__} needs a code_fn: it is what says which "
                "part of the PDE conditions the basis. Pass one, or override "
                "`code`."
            )
        return scimba.xp.ravel(self.code_fn(pde))

    def latent(self, code: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The latent code proper, ``(latent_size,)``.

        Args:
            code: What :meth:`code` read off the PDE.

        Returns:
            ``z`` (the code itself when there is no latent network).
        """
        z = code if self.latent_net is None else self.latent_net(code)
        return scimba.xp.ravel(z)

    def conditioned_variables(self, z: NDARRAY_TYPE) -> Any:
        """The space of this operator, its basis conditioned by ``z`` (mesh kept).

        Args:
            z: The latent code.

        Returns:
            A space sharing this one's mesh, whose network carries ``z``.
        """
        return substitute_network(
            self.variables, with_latent(_network_of(self.variables), z)
        )

    # ------------------------------------------------------------------
    # The three movements
    # ------------------------------------------------------------------
    def encoder(self, pde: Any) -> tuple[Any, NDARRAY_TYPE]:
        """The PDE's data, discretised; the model is returned for the scheme.

        Args:
            pde: The model of this PDE.

        Returns:
            ``(pde, code)``.
        """
        return pde, self.code(pde)

    def propagator(
        self, alpha: Any, dofsl_init: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """The code becomes ``z``, a conditioned basis, a scheme, and is solved.

        Args:
            alpha: What :meth:`encoder` returned, ``(pde, code)``.
            dofsl_init: Starting iterate; the scheme's zero DOFs by default.

        Returns:
            ``(n_dofs + latent_size,)``, the flat DOFs then ``z``.

        Raises:
            ValueError: If no scheme factory was given.
        """
        if self.scheme_factory is None:
            raise ValueError(
                f"{type(self).__name__} needs a scheme_factory: it is the only "
                "thing that knows how to turn a PDE into a scheme (which flux, "
                "which boundary treatment). Subclasses supply their own."
            )
        pde, code = alpha
        z = self.latent(code)
        variables = self.conditioned_variables(z)
        weak_pde = pde if self.weak_model_fn is None else self.weak_model_fn(pde)
        scheme = self.scheme_factory(weak_pde, variables)
        dofsl = GalerkinSolverOperator.propagator(self, scheme, dofsl_init)
        return scimba.xp.concatenate([scimba.xp.ravel(dofsl), scimba.xp.ravel(z)])

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The expansion of this PDE at one point (the loss vmaps over points).

        Args:
            beta: What :meth:`propagator` returned.
            *args: The point, ``(dim,)``, in first position.

        Returns:
            ``(out_dim,)``.
        """
        shape = tuple(self.variables.dofsl.shape)
        n_dofs = math.prod(shape)
        variables = self.conditioned_variables(beta[n_dofs:])
        evaluate = type(variables)._classical_local_evaluate_pure
        return evaluate(variables, beta[:n_dofs].reshape(shape), args[0])

    # ------------------------------------------------------------------
    # What the AbstractPhysicNO interface asks for
    # ------------------------------------------------------------------
    def ndof(self) -> int:
        """Number of learned parameters: the basis network plus the latent one.

        Returns:
            The number of optimised reals.
        """
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_partition,
        )

        total = GalerkinSolverOperator.ndof(self)
        if self.latent_net is None:
            return total
        active, _ = auto_partition(self.latent_net)
        return total + int(
            sum(
                scimba.xp.size(leaf)
                for obj in active
                for leaf in scimba.tree_util.tree_leaves(obj)
                if hasattr(leaf, "size")
            )
        )

    def alpha_shape(self) -> tuple[int, ...]:
        """The shape of the DOFs (the encoder returns a ``(pde, code)`` pair).

        Returns:
            The DOF shape.
        """
        return tuple(self.variables.dofsl.shape)

    def beta_shape(self) -> tuple[int, ...]:
        """The shape of what the propagator returns: DOFs, then ``z``.

        Returns:
            ``(n_dofs + latent_size,)``.
        """
        return (math.prod(tuple(self.variables.dofsl.shape)) + self.latent_size,)


class FieldConditionedGalerkinOperator(ConditionedGalerkinOperator):
    """Conditioned by a field of the PDE sampled on a grid, never by ``mu``.

    Args:
        variables: The approximation space, as in the parent.
        field_of_pde: ``pde -> (x -> field(x))``, a stable object.
        grid: ``(n_points, dim)``, where the field is sampled (frozen ``scimba.xp``).
        latent_net: ``code -> z``, required.
        scheme_factory: See the parent.
        solver: Idem.
        out_dim: Idem.
        weak_model_fn: Idem.

    Raises:
        ValueError: If no latent network is given.
    """

    field_of_pde: Callable = None
    grid: NDARRAY_TYPE = None

    def __init__(
        self,
        variables: Any,
        field_of_pde: Callable,
        grid: NDARRAY_TYPE,
        latent_net: Any,
        scheme_factory: Callable | None = None,
        solver: Any = None,
        out_dim: int = 1,
        weak_model_fn: Callable | None = None,
    ):
        if latent_net is None:
            raise ValueError(
                "FieldConditionedGalerkinOperator needs a latent_net: the raw "
                "samples of a field are not a latent code, and handing them to "
                "the basis would make its width depend on the grid."
            )
        super().__init__(
            variables,
            code_fn=None,
            latent_net=latent_net,
            latent_size=getattr(latent_net, "latent_size", None),
            scheme_factory=scheme_factory,
            solver=solver,
            out_dim=out_dim,
            weak_model_fn=weak_model_fn,
        )
        self.field_of_pde = field_of_pde
        self.grid = scimba.xp.asarray(grid, dtype=float)

    def code(self, pde: Any) -> NDARRAY_TYPE:
        """The PDE's field, sampled at the grid points and flattened.

        Args:
            pde: The model of this PDE.

        Returns:
            ``(n_points * n_components,)``.
        """
        field = self.field_of_pde(pde)
        return scimba.xp.ravel(scimba.vmap(field)(self.grid))


class ConditionedDGOperator(ConditionedGalerkinOperator):
    """The DG version: one flux more.

    Args:
        variables: A :class:`~...variables.variables_dg.VariablesDG`.
        flux: The numerical flux (SIPG, upwind, ...).
        code_fn: See :class:`ConditionedGalerkinOperator`.
        latent_net: Idem.
        latent_size: Idem.
        solver: Idem.
        out_dim: Number of components.
        scheme_class: The DG scheme class; ``EllipticDGscheme`` by default.
        weak_model_fn: Idem.
        **scheme_kwargs: Passed to the scheme as they are.
    """

    def __init__(
        self,
        variables: Any,
        flux: Any,
        code_fn: Callable,
        latent_net: Any = None,
        latent_size: int | None = None,
        solver: Any = None,
        out_dim: int = 1,
        scheme_class: Any = None,
        weak_model_fn: Callable | None = None,
        **scheme_kwargs: Any,
    ):
        if scheme_class is None:
            from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
                EllipticDGscheme,
            )

            scheme_class = EllipticDGscheme

        factory = SchemeFactory(scheme_class, scheme_kwargs, flux=flux)

        super().__init__(
            variables,
            code_fn,
            latent_net=latent_net,
            latent_size=latent_size,
            scheme_factory=factory,
            solver=solver,
            out_dim=out_dim,
            weak_model_fn=weak_model_fn,
        )
        self.flux = flux


class ConditionedFEMOperator(ConditionedGalerkinOperator):
    """The CG-FEM version, without a flux.

    Args:
        variables: A :class:`~...variables.variables_fe.VariablesFE`.
        code_fn: See :class:`ConditionedGalerkinOperator`.
        latent_net: Idem.
        latent_size: Idem.
        solver: Idem.
        out_dim: Number of components.
        scheme_class: The scheme class; ``EllipticFEscheme`` by default.
        weak_model_fn: Idem.
        **scheme_kwargs: Passed to the scheme as they are.
    """

    def __init__(
        self,
        variables: Any,
        code_fn: Callable,
        latent_net: Any = None,
        latent_size: int | None = None,
        solver: Any = None,
        out_dim: int = 1,
        scheme_class: Any = None,
        weak_model_fn: Callable | None = None,
        **scheme_kwargs: Any,
    ):
        if scheme_class is None:
            from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
                EllipticFEscheme,
            )

            scheme_class = EllipticFEscheme

        factory = SchemeFactory(scheme_class, scheme_kwargs)

        super().__init__(
            variables,
            code_fn,
            latent_net=latent_net,
            latent_size=latent_size,
            scheme_factory=factory,
            solver=solver,
            out_dim=out_dim,
            weak_model_fn=weak_model_fn,
        )


class FieldConditionedDGOperator(FieldConditionedGalerkinOperator):
    """The DG version of :class:`FieldConditionedGalerkinOperator`.

    Args:
        variables: A :class:`~...variables.variables_dg.VariablesDG`.
        flux: The numerical flux (SIPG, upwind, ...).
        field_of_pde: See the parent.
        grid: Idem.
        latent_net: Idem.
        solver: Idem.
        out_dim: Number of components.
        scheme_class: The DG scheme class; ``EllipticDGscheme`` by default.
        weak_model_fn: Idem.
        **scheme_kwargs: Passed to the scheme as they are.
    """

    def __init__(
        self,
        variables: Any,
        flux: Any,
        field_of_pde: Callable,
        grid: NDARRAY_TYPE,
        latent_net: Any,
        solver: Any = None,
        out_dim: int = 1,
        scheme_class: Any = None,
        weak_model_fn: Callable | None = None,
        **scheme_kwargs: Any,
    ):
        if scheme_class is None:
            from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
                EllipticDGscheme,
            )

            scheme_class = EllipticDGscheme

        factory = SchemeFactory(scheme_class, scheme_kwargs, flux=flux)

        super().__init__(
            variables,
            field_of_pde,
            grid,
            latent_net,
            scheme_factory=factory,
            solver=solver,
            out_dim=out_dim,
            weak_model_fn=weak_model_fn,
        )
        self.flux = flux


__all__ = [
    "ConditionedGalerkinOperator",
    "FieldConditionedDGOperator",
    "FieldConditionedGalerkinOperator",
    "ConditionedDGOperator",
    "ConditionedFEMOperator",
    "with_latent",
]
