"""Kernel collocation schemes: the shared base and the elliptic scheme.

``CollocationScheme`` holds what every collocation scheme shares (evaluation,
Jacobian, solve);
``EllipticCollocationScheme`` assembles the collocation residual on a kernel
basis and solves it by Newton, differentiable through the implicit function
theorem. Collocation points are frozen (numpy).
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    newton_solve,
    newton_solve_matrix_free,
)
from scimba_jax.linear_approximation.galerkin.galerkin import as_param_function
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class CollocationScheme(ScimbaPytree):
    """What every kernel collocation scheme shares: evaluation, Jacobian, solve.

    A subclass sets ``pde``, ``variables``, ``dim`` and implements
    :meth:`_residual`; the polynomial moment conditions are appended here.
    """

    #: Tikhonov weight on ``dofsl``; a subclass may set it per instance.
    matrix_regularization = 0.0

    def local_variables(
        self, dofsl: scimba.xp.ndarray | None = None
    ) -> ParamVecFunction | ParamScalarFunction:
        """Wrap the kernel evaluation as a ParamFunction of ``(space, x, mu)``.

        Args:
            dofsl: Optional explicit coefficient array. If None, the stored
                ``variables.dofsl`` is used.

        Returns:
            A ParamScalar/Field/Vec function evaluating the kernel variable.
        """

        def fn(scheme_pytree, x, mu):
            variables_pytree = scheme_pytree.variables
            dofsl_ = variables_pytree.dofsl if dofsl is None else dofsl
            return variables_pytree._classical_evaluate_vmap_pure(
                variables_pytree, dofsl_, x
            )

        return as_param_function(
            self.variables.basis, self.dim, fn, "x_mu", self.variables.basis.output_dim
        )

    def assembly_scheme(self) -> scimba.xp.ndarray:
        """Assemble the collocation residual at the stored ``dofsl``.

        Returns:
            The residual array.
        """
        return self._assembly_scheme_pure(self, self.variables.dofsl)

    @staticmethod
    def _residual(scheme_pytree: Any, var: Any) -> scimba.xp.ndarray:
        """The collocation equations, ``(n_equations, nb_var)``."""
        raise NotImplementedError

    @staticmethod
    def _assembly_scheme_pure(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray | None = None
    ) -> scimba.xp.ndarray:
        """The residual, with the moment conditions ``P^T alpha = 0`` appended."""
        var = scheme_pytree.local_variables(dofsl=dofsl)
        res = type(scheme_pytree)._residual(scheme_pytree, var)
        if scheme_pytree.variables.n_poly > 0:
            dofsl_ = dofsl if dofsl is not None else scheme_pytree.variables.dofsl
            moments = scheme_pytree.variables.moment_conditions(dofsl_)
            res = scimba.xp.concatenate([res, moments], axis=0)
        return res

    @staticmethod
    def _jacobian_scheme(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Dense Jacobian of the residual w.r.t. the flattened ``dofsl``."""
        assembly = type(scheme_pytree)._assembly_scheme_pure

        def residual_fn(dofsl_flat):
            d = dofsl_flat.reshape(scheme_pytree.variables.dofsl.shape)
            return assembly(scheme_pytree, d).reshape(-1)

        # Forward mode (overdetermined system), primal traced once by linearize.
        dofsl_flat = dofsl.reshape(-1)
        _, jvp_fn = scimba.linearize(residual_fn, dofsl_flat)
        jac_t = scimba.vmap(jvp_fn)(
            scimba.xp.eye(scimba.xp.size(dofsl_flat), dtype=dofsl_flat.dtype)
        )
        return jac_t.T.reshape(-1, scimba.xp.size(dofsl))

    @staticmethod
    def _jacobian_vector_product(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, v: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Jacobian-vector product ``J(dofsl) @ v`` (matrix-free)."""
        assembly = type(scheme_pytree)._assembly_scheme_pure

        def residual_fn(d):
            return assembly(scheme_pytree, d)

        return scimba.jvp(residual_fn, (dofsl,), (v.reshape(dofsl.shape),))[1]

    @staticmethod
    def solve(
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray | None = None,
        matrix_free: bool = False,
        gauss_newton_adjoint: bool = True,
        danskin: bool = False,
        **newton_kwargs: Any,
    ) -> "CollocationScheme":
        """Solve the collocation system in the least-squares sense.

        Args:
            scheme_pytree: The scheme pytree.
            dofsl_init: Optional initial coefficients (defaults to zeros).
            matrix_free: If True, use the matrix-free Newton-Krylov solver.
            gauss_newton_adjoint: Adjoint mode of :func:`newton_solve`; ignored
                when ``matrix_free=True``.
            danskin: Adjoint mode of :func:`newton_solve`; ignored when
                ``matrix_free=True``.
            **newton_kwargs: Forwarded to :func:`newton_solve` (``solver``, or
                ``max_iter``, ``tol``, ...); ``matrix_regularization`` defaults
                to the scheme's.

        Returns:
            The scheme pytree with ``variables.dofsl`` set to the solution.
        """
        cls = type(scheme_pytree)
        if dofsl_init is None:
            dofsl_init = scimba.xp.zeros_like(scheme_pytree.variables.dofsl)

        if matrix_free:

            def residual_fn(dofsl):
                return cls._assembly_scheme_pure(scheme_pytree, dofsl)

            def jvp_fn(dofsl, v):
                # Flat: the Krylov loop carries a flat vector.
                return cls._jacobian_vector_product(scheme_pytree, dofsl, v).reshape(-1)

            dofsl_sol, _report = newton_solve_matrix_free(
                residual_fn, jvp_fn, dofsl_init, **newton_kwargs
            )
        else:
            newton_kwargs.setdefault(
                "matrix_regularization", scheme_pytree.matrix_regularization
            )
            dofsl_sol, _report = newton_solve(
                scheme_pytree,
                cls._assembly_scheme_pure,
                cls._jacobian_scheme,
                dofsl_init,
                gauss_newton_adjoint=gauss_newton_adjoint,
                danskin=danskin,
                **newton_kwargs,
            )

        scheme_pytree.variables.dofsl = dofsl_sol
        return scheme_pytree


class EllipticCollocationScheme(CollocationScheme):
    """Assemble and solve an elliptic PDE by kernel collocation.

    Args:
        pde: Physical model providing the ``"interior"`` residual and one
            boundary residual per boundary label, with their right-hand sides.
        variables: Kernel variables (basis + linear coefficients).
        collocation_points: Interior collocation points, shape ``(n_in, dim)``.
        bc_collocation_points: Boundary collocation points, shape
            ``(n_bc, dim + ...)`` as expected by the boundary residual
            ``"boundary"``; or ``{label: points}``, one set per boundary
            residual of ``pde`` (mixed conditions: a Dirichlet side, a
            traction side, ...).
        bc_normals: Outward normals at the boundary points, ``(n_bc, dim)``,
            or ``{label: normals}`` like ``bc_collocation_points``; required
            by a residual that reads its normal (Neumann, Robin, traction).
        weights: Per-residual least-squares weights, keyed like
            ``pde.physical_residuals`` (same dict as :class:`Projector`'s).
        matrix_regularization: Tikhonov weight on ``dofsl``; ``0.0`` disables it.
    """

    #: Collocation points per batch of the per-point Jacobian rows.
    JACOBIAN_CHUNK = 256

    def __init__(
        self,
        pde: AbstractPhysicalModel,
        variables: CollocationVariables,
        collocation_points: scimba.xp.ndarray = None,
        bc_collocation_points: scimba.xp.ndarray = None,
        bc_normals: scimba.xp.ndarray = None,
        weights: dict[str, list] | None = None,
        matrix_regularization: float = 0.0,
    ):
        self.pde = pde
        self.variables = variables
        self.dim = variables.basis.dim
        # numpy: fixed sampling locations, compile-time constants (a scheme
        # rebuilt inside a trace reads them with np.asarray). Unlike
        # KernelBasis.centers, an xp array since centres may be learned.
        self.collocation_points = (
            None if collocation_points is None else np.asarray(collocation_points)
        )
        self.bc_collocation_points = _frozen(bc_collocation_points)
        self.bc_normals = _frozen(bc_normals)
        self.weights = weights
        self.matrix_regularization = matrix_regularization

        self.nb_variables = (
            self.variables.basis.output_dim
            * self.variables._nb_variables_pre_postprocessing
        )

    @staticmethod
    def parameter_jacobian(
        scheme_of: Any, theta: scimba.xp.ndarray, dofsl: scimba.xp.ndarray, chunk: int
    ) -> scimba.xp.ndarray | None:
        """``dR/dtheta`` at fixed ``dofsl``, one collocation point at a time.

        One reverse pass per point, mapped over the points ``chunk`` at a time;
        the moment rows are differentiated whole.

        Args:
            scheme_of: ``theta -> scheme``, this scheme with the parameters set.
            theta: The parameters, flat.
            dofsl: The coefficients, fixed (the solution).
            chunk: Points per batch.

        Returns:
            ``(n_residuals, n_theta)`` in the order of the flattened residual,
            or ``None`` for a subclass assembling its own residual.
        """
        cls = EllipticCollocationScheme
        scheme0 = scheme_of(theta)
        if (
            type(scheme0)._residual is not cls._residual
            or type(scheme0)._assembly_scheme_pure
            is not CollocationScheme._assembly_scheme_pure
        ):
            return None

        def row(params, point, label):
            scheme = scheme_of(params)
            var = scheme.local_variables(dofsl=dofsl)
            return cls._point_residual(scheme, var, point, label)

        blocks = cls._per_point_blocks(scheme0, row, theta, chunk)
        if scheme0.variables.n_poly > 0:

            def moments(params):
                variables = scheme_of(params).variables
                return variables.moment_conditions(dofsl).reshape(-1)

            blocks.append(scimba.jacrev(moments)(theta))
        return scimba.xp.concatenate(blocks, axis=0)

    @staticmethod
    def _point_residual(
        scheme: Any, var: Any, point: Any, label: str
    ) -> scimba.xp.ndarray:
        """The unweighted equation at one collocation point, ``(nb_var,)``."""
        residual = scheme.pde.physical_residuals[label]
        if label == "interior":
            lhs = residual.pre_processed_construct_residual(var)(scheme, point, None)
            rhs = residual.f_rhs(point, None)
        else:
            x, n = point
            lhs = residual.pre_processed_construct_residual(var)(scheme, x, n, None)
            rhs = residual.f_rhs(x, n, None)
        return (lhs - scimba.xp.reshape(rhs, scimba.xp.shape(lhs))).reshape(-1)

    @staticmethod
    def _per_point_blocks(
        scheme: Any, row: Any, wrt: scimba.xp.ndarray, chunk: int
    ) -> list:
        """``d row / d wrt`` at every interior then boundary point, weighted."""
        blocks = []
        sets = [("interior", scheme.collocation_points)] + [
            (label, (points, normals))
            for label, points, normals in _boundary_sets(scheme)
        ]
        for label, points in sets:
            per_point = scimba.lax.map(
                lambda point, label=label: scimba.jacrev(row)(wrt, point, label),
                points,
                batch_size=chunk,
            )  # (n_points, nb_var, size(wrt))
            if scheme.weights is not None:
                weight = scimba.xp.sqrt(scimba.xp.asarray(scheme.weights[label]))
                per_point = per_point * weight.reshape(1, -1, 1)
            blocks.append(per_point.reshape(-1, scimba.xp.size(wrt)))
        return blocks

    @staticmethod
    def _jacobian_scheme(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Dense Jacobian w.r.t. the flattened ``dofsl``, one reverse pass per point."""
        cls = EllipticCollocationScheme
        if (
            type(scheme_pytree)._residual is not cls._residual
            or type(scheme_pytree)._assembly_scheme_pure
            is not CollocationScheme._assembly_scheme_pure
        ):
            return CollocationScheme._jacobian_scheme(scheme_pytree, dofsl)

        def row(dofsl_flat, point, label):
            var = scheme_pytree.local_variables(dofsl=dofsl_flat.reshape(dofsl.shape))
            return cls._point_residual(scheme_pytree, var, point, label)

        dofsl_flat = dofsl.reshape(-1)
        blocks = cls._per_point_blocks(
            scheme_pytree, row, dofsl_flat, cls.JACOBIAN_CHUNK
        )
        if scheme_pytree.variables.n_poly > 0:

            def moments(dofsl_flat):
                return scheme_pytree.variables.moment_conditions(
                    dofsl_flat.reshape(dofsl.shape)
                ).reshape(-1)

            blocks.append(scimba.jacrev(moments)(dofsl_flat))
        return scimba.xp.concatenate(blocks, axis=0)

    @staticmethod
    def _residual(scheme_pytree: Any, var: Any) -> scimba.xp.ndarray:
        """Interior then boundary collocation equations, weighted."""
        cls = EllipticCollocationScheme
        blocks = [
            cls._block(
                scheme_pytree,
                var,
                "interior",
                (scheme_pytree.collocation_points, None),
            )
        ]
        for label, points, normals in _boundary_sets(scheme_pytree):
            blocks.append(
                cls._block(scheme_pytree, var, label, (points, normals, None))
            )
        return scimba.xp.concatenate(blocks, axis=0)

    @staticmethod
    def _block(scheme_pytree: Any, var: Any, label: str, args: tuple) -> Any:
        """The weighted equations of one residual at its points, ``(n, nb_var)``.

        ``args`` is ``(points, mu)`` inside, ``(points, normals, mu)`` on a
        boundary.
        """
        residual = scheme_pytree.pde.physical_residuals[label]
        construct = residual.pre_processed_construct_residual(var)
        lhs = scimba.vmap(lambda *a: construct(scheme_pytree, *a))(*args)
        # `rhs_shift`: a non-local map applied to the batch of points before
        # the vmapped rhs (see PhysicalResidual). The lhs keeps the points.
        shift = getattr(residual, "rhs_shift", None)
        rhs_args = args if shift is None else shift(*args)
        rhs = scimba.vmap(residual.f_rhs)(*rhs_args)
        # A datum returning (1, nb_var) per point must not broadcast.
        res = lhs - rhs.reshape(lhs.shape)
        # Weighted least squares: each block scaled by sqrt(weight).
        if scheme_pytree.weights is not None:
            res = res * scimba.xp.sqrt(scimba.xp.asarray(scheme_pytree.weights[label]))
        return res


def _frozen(points: Any) -> Any:
    """Collocation points as numpy (a ``{label: points}`` dict stays a dict)."""
    if points is None:
        return None
    if isinstance(points, dict):
        return {label: np.asarray(p) for label, p in points.items()}
    return np.asarray(points)


def _boundary_sets(scheme: Any) -> list:
    """``[(label, points, normals)]``: one per boundary residual.

    A single array of points is the residual ``"boundary"``; a dict gives one
    set per label, in its order (normals ``None`` where none are given).
    """
    points = scheme.bc_collocation_points
    normals = scheme.bc_normals
    if not isinstance(points, dict):
        return [("boundary", points, normals)]
    return [
        (label, p, None if normals is None else normals.get(label))
        for label, p in points.items()
    ]
