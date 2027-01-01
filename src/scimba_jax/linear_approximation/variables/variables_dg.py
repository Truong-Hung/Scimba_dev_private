"""Degrees of freedom of a discontinuous Galerkin space: one block per cell."""

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import (
    GeneralBasis,
    basis_values,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    unit_cell_quad_points,
)
from scimba_jax.linear_approximation.variables.cell_expansion import (
    CellExpansionVariables,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_postprocessing_op import (
    AbstractPostProcessingOp,
)
from scimba_jax.utils.padded_batch import concrete_jit, is_concrete
from scimba_jax.utils.scimba_pytree import ScimbaPytree

#: Largest cell-mass condition number for which ``factorise_mass("auto")``
#: stores the explicit inverse (its error is about eps times the condition).
INVERSE_MAX_COND = 1e6


def _well_conditioned(mass: Any) -> bool:
    """Whether every cell mass has a condition number below ``INVERSE_MAX_COND``."""
    if scimba.is_tracing(mass):
        return False
    cond = np.linalg.cond(np.asarray(scimba.device_get(mass)))
    return bool(np.all(np.isfinite(cond)) and np.max(cond) <= INVERSE_MAX_COND)


def _dg_points(variables: Any) -> Any:
    """The quadrature points of every cell, ``(n_cells, n_quad, dim)``."""
    mesh = variables.mesh
    return scimba.vmap(lambda idx: mesh._local_weights_points(idx)[1])(
        scimba.xp.arange(mesh.n_cells_total)
    )


def _dg_rhs_from_values(variables: Any, values: Any) -> Any:
    """``VariablesDG._local_rhs`` on values (one function for ``jit``)."""
    return VariablesDG._local_rhs(variables, values=values)


def _dg_projection_from_values(variables: Any, values: Any) -> Any:
    """The L2 projection of the target given at :func:`_dg_points`."""
    mass = VariablesDG._local_mass_matrices(variables)
    rhs = VariablesDG._local_rhs(variables, values=values)
    local_dofs = scimba.vmap(scimba.vmap(scimba.xp.linalg.solve))(mass, rhs)
    return scimba.xp.transpose(local_dofs, (0, 2, 1))


def cell_projection(variables_of: Callable, cell_idx: Any) -> Callable:
    """The L2 projection on the space in one cell, of a ParamFunction.

    The local projector of :func:`_dg_projection_from_values` on one cell
    (:meth:`VariablesDG._cell_mass`, :meth:`VariablesDG._cell_rhs`): ``c`` is
    sampled at the cell's quadrature points, ``P_K c = sum_i a_i phi_i`` with
    ``M_K a = (c, phi_i)_K``. Only the trial and test bases and the mesh are
    read, so a CG-FEM space projects on its local polynomials (the broken
    space, which contains it). Meshes evaluated at unit-cell points are not
    supported (the caller refuses them).

    Args:
        variables_of: ``outer_pytree -> variables``, the live space.
        cell_idx: The cell.

    Returns:
        ``c -> P_K c``, a ParamFunction of the same type as ``c``.
    """

    def project(c: Any) -> Any:
        def fn(pytree: Any, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            vp = variables_of(pytree)
            _, points = vp.mesh._local_weights_points(cell_idx)
            values = scimba.vmap(lambda y: scimba.xp.atleast_1d(c(pytree, y)))(points)
            mass = VariablesDG._cell_mass(vp, cell_idx)
            rhs = VariablesDG._cell_rhs(vp, cell_idx, f_q=values)
            coeffs = scimba.vmap(scimba.xp.linalg.solve)(mass, rhs)  # (v, i)
            b = basis_values(vp.trial_basis, cell_idx, x, None)[0]  # (i, v)
            return scimba.xp.einsum("vi,iv->v", coeffs, b)

        return ParamFunction(c.dims, fn, f_type=c.f_type)

    return project


#: The parts of an eager projection that do not call the target, compiled.
_dg_points_compiled = concrete_jit(_dg_points)
_dg_rhs_from_values_compiled = concrete_jit(_dg_rhs_from_values)
_dg_projection_from_values_compiled = concrete_jit(_dg_projection_from_values)


def factorise_cell_masses(mass: scimba.xp.ndarray, kind: str) -> Any:
    """The inverse, Cholesky or LU factors of the cell masses.

    Args:
        mass: ``(n_cells, out_dim, nb, nb)``.
        kind: ``"inverse"``, ``"cholesky"`` or ``"lu"``.

    Returns:
        The stacked inverses or factors.
    """
    if kind == "inverse":
        return scimba.xp.linalg.inv(mass)
    if kind == "cholesky":
        # Only the factor is mapped: `lower` must stay a Python bool.
        return scimba.vmap(scimba.vmap(lambda m: scimba.scipy.linalg.cho_factor(m)[0]))(
            mass
        )
    return scimba.vmap(scimba.vmap(scimba.scipy.linalg.lu_factor))(mass)


def solve_cell_masses(
    factors: Any, kind: str, rhs: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``M^-1 rhs`` cell by cell, from :func:`factorise_cell_masses`.

    Args:
        factors: What :func:`factorise_cell_masses` returned.
        kind: Its ``kind``.
        rhs: ``(n_cells, out_dim, nb)``.

    Returns:
        ``(n_cells, out_dim, nb)``.
    """
    if kind == "inverse":
        # One einsum over every cell.
        return scimba.xp.einsum("kvij,kvj->kvi", factors, rhs)
    if kind == "cholesky":
        solve = scimba.vmap(
            scimba.vmap(lambda c, b: scimba.scipy.linalg.cho_solve((c, False), b))
        )
    else:
        solve = scimba.vmap(scimba.vmap(scimba.scipy.linalg.lu_solve))
    return solve(factors, rhs)


class VariablesDG(ScimbaPytree, CellExpansionVariables):
    """Degrees of freedom of a discontinuous Galerkin space.

    Args:
        trial_basis: The basis functions used for the trial space.
        nb_variables: The number of variables after post-processing.
        post_processing: Optional post-processing applied to the variables.
        test_basis: The basis functions used for the test space.
        basis: Backward-compatibility alias for trial_basis.
        store_mass: Store the local mass inverse (``True``) or a mode of
            :meth:`factorise_mass` (a string).
    """

    trial_basis: GeneralBasis = None
    nb_variables: int = 1
    post_processing: AbstractPostProcessingOp = None
    _nb_variables_pre_postprocessing: int = 1
    ndof_linear: int  # number of linear DOFs (DG scheme)
    dofsl: (
        scimba.xp.ndarray
    )  # array of shape (n_cells_total, nb_basis, nb_variables_pre_postprocessing)
    ndof: int = 0  # number of nonlinear DOFs (networks parameters)
    _postprocessing_iterations = 50

    def __init__(
        self,
        trial_basis: GeneralBasis = None,
        nb_variables: int = 1,
        post_processing: AbstractPostProcessingOp = None,
        test_basis: GeneralBasis = None,
        # Backward-compatibility alias
        basis: GeneralBasis = None,
        store_mass: bool | str = False,
    ):
        trial_basis = basis if trial_basis is None else trial_basis
        self._set_bases(trial_basis, nb_variables, post_processing, test_basis, basis)

        self.ndof_linear = (
            self.mesh.n_cells_total
            * self.trial_basis.nb_basis
            * self._nb_variables_pre_postprocessing
        )
        self.dofsl = scimba.xp.zeros(
            (
                self.mesh.n_cells_total,
                self.trial_basis.nb_basis,
                self._nb_variables_pre_postprocessing,
            )
        )
        assert self.test_basis.basis_type == self.variable_type

        flat_params, _ = scimba.tree_util.tree_flatten(self)
        self.ndof = sum(
            scimba.xp.size(p) for p in flat_params if isinstance(p, scimba.xp.ndarray)
        )  # - self.ndof_linear
        # print("ndof_linear (linear DOFs) = ", self.ndof_linear)
        # print("ndof (non-linear DOFs) = ", self.ndof)

        # Off by default (memory for time); a `_scimba_` cache, outside the pytree.
        self._scimba_mass_factorisation = None
        if store_mass:
            # `True`: the default of `factorise_mass`; a string picks the mode.
            self.factorise_mass(*(() if store_mass is True else (store_mass,)))

    @staticmethod
    def cell_coefficients(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, cell_idx: int
    ) -> scimba.xp.ndarray:
        """The coefficients of one cell's expansion, ``(nb_basis, nb_variables)``.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read.
            cell_idx: The cell.

        Returns:
            The cell's coefficients.
        """
        return dofsl[cell_idx, ...]

    @staticmethod
    def _classical_evaluate_pure(
        variables_pytree: Any, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Values at a batch of points, located as a batch then evaluated."""
        basis = variables_pytree.trial_basis
        # Pass the preimage only to a basis that can use it.
        usable = getattr(basis, "local_basis_by_logical", None) is not None
        cells, preimages, _ = variables_pytree.mesh.locate(inputs)

        def read(idx, point, x_hat):
            b = basis_values(basis, idx, point, x_hat if usable else None)
            return scimba.xp.einsum("iv,qiv->qv", variables_pytree.dofsl[idx], b)[0]

        return scimba.vmap(read)(cells, inputs, preimages)

    @staticmethod
    def _local_shape_functions(variables_pytree: Any, ref_rule: Any = None) -> Callable:
        """``(basis, idx, x) -> (n_quad, nb_basis, out_dim)``."""
        x_hat_quad = unit_cell_quad_points(variables_pytree.mesh)
        if ref_rule is not None and x_hat_quad is not None:
            x_hat_quad = ref_rule[0]

        def shape_functions(basis, idx, x):
            if x_hat_quad is None:
                return basis(idx, x)
            return scimba.vmap(
                lambda x_hat, point: basis_values(basis, idx, point, x_hat)[0]
            )(x_hat_quad, x)

        return shape_functions

    @staticmethod
    def _local_mass_matrices(
        variables_pytree: Any, weight: Callable | None = None
    ) -> scimba.xp.ndarray:
        """Petrov-Galerkin mass of every cell, ``(n_cells, out_dim, nb, nb)``."""
        return scimba.vmap(
            lambda idx: VariablesDG._cell_mass(variables_pytree, idx, weight)
        )(scimba.xp.arange(variables_pytree.mesh.n_cells_total))

    @staticmethod
    def _cell_mass(
        variables_pytree: Any, idx: Any, weight: Callable | None = None
    ) -> scimba.xp.ndarray:
        """Petrov-Galerkin mass of cell ``idx``, ``(out_dim, nb, nb)``."""
        shape_functions = VariablesDG._local_shape_functions(variables_pytree)
        w, x = variables_pytree.mesh._local_weights_points(idx)
        b_trial = shape_functions(variables_pytree.trial_basis, idx, x)
        b_test = shape_functions(variables_pytree.test_basis, idx, x)
        if weight is not None:
            w = w * weight(x)
        return scimba.xp.einsum("q,qiv,qjv->vij", w, b_test, b_trial)

    @staticmethod
    def _local_rhs(
        variables_pytree: Any,
        f: Callable | None = None,
        weight: Callable | None = None,
        ref_rule: Any = None,
        values: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """``rhs_vi = sum_q w_q f_qv test_qiv`` on every cell (``f``, or its values)."""

        def one(idx, f_q=None):
            return VariablesDG._cell_rhs(
                variables_pytree, idx, f, weight, ref_rule, f_q
            )

        cells = scimba.xp.arange(variables_pytree.mesh.n_cells_total)
        return scimba.vmap(one)(*((cells,) if values is None else (cells, values)))

    @staticmethod
    def _cell_rhs(
        variables_pytree: Any,
        idx: Any,
        f: Callable | None = None,
        weight: Callable | None = None,
        ref_rule: Any = None,
        f_q: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """``rhs_vi = sum_q w_q f_qv test_qiv`` on cell ``idx`` (``f``, or ``f_q``)."""
        shape_functions = VariablesDG._local_shape_functions(variables_pytree, ref_rule)
        w, x = variables_pytree.mesh._local_weights_points(idx, ref_rule)
        b_test = shape_functions(variables_pytree.test_basis, idx, x)
        if weight is not None:
            w = w * weight(x)
        return scimba.xp.einsum("q,qv,qiv->vi", w, f(x) if f_q is None else f_q, b_test)

    def factorise_mass(self, kind: str = "auto", weight: Callable | None = None):
        """Store the inverse (or a factorisation) of every cell's mass.

        A repeat projection is then a right-hand side and a product. The cache
        is not keyed on the geometry: call it again after the mesh changes.

        Args:
            kind: ``"auto"`` (default): the explicit ``M^-1`` when every cell
                mass is well conditioned (condition <= ``INVERSE_MAX_COND``),
                the factorisation otherwise; ``"inverse"`` the explicit
                ``M^-1`` (a product per projection, not backward stable on an
                ill-conditioned mass); ``"factor"`` a Cholesky (Galerkin) or
                LU factorisation per cell.
            weight: Optional callable ``x -> scalar``; the mass is then the
                field-weighted one ``sum_q w_q weight(x_q) test_i trial_j``
                (a constant weight gives the plain mass times that constant).

        Returns:
            ``self``, so it chains.

        Raises:
            ValueError: If ``kind`` is not ``"auto"``, ``"inverse"`` or ``"factor"``.
        """
        if kind not in ("auto", "inverse", "factor"):
            raise ValueError(
                f"kind must be 'auto', 'inverse' or 'factor', got {kind!r}"
            )
        mass = _jitted_mass(self, weight)
        if kind == "auto":
            kind = "inverse" if _well_conditioned(mass) else "factor"
        if kind == "factor":
            kind = "cholesky" if self.trial_basis is self.test_basis else "lu"
        self._scimba_mass_factorisation = (kind, factorise_cell_masses(mass, kind))
        return self

    @property
    def mass_factorisation(self) -> tuple[str, Any] | None:
        """The stored factorisation of the local masses, if any (not in the pytree).

        Returns:
            ``(kind, factorisation)``, or ``None`` when nothing is stored.
        """
        return self.__dict__.get("_scimba_mass_factorisation")

    def _classical_projector(self, f: Callable) -> scimba.xp.ndarray:
        """Non-differentiable classical projector, using the stored mass if any."""
        stored = self.__dict__.get("_scimba_mass_factorisation") is not None
        if is_concrete(self):
            values = scimba.vmap(f)(_dg_points_compiled(self))
            if not stored:
                return _dg_projection_from_values_compiled(self, values)
            return self._dofs_from_local_rhs(_dg_rhs_from_values_compiled(self, values))
        if not stored:
            return self._classical_projector_pure(self, f)
        return self._dofs_from_local_rhs(self._local_rhs(self, f))

    def _dofs_from_local_rhs(self, rhs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Solve the local masses against an assembled right-hand side."""
        stored = self.__dict__.get("_scimba_mass_factorisation")
        if stored is None:
            mass = VariablesDG._local_mass_matrices(self)
            local_dofs = scimba.vmap(scimba.vmap(scimba.xp.linalg.solve))(mass, rhs)
            return scimba.xp.transpose(local_dofs, (0, 2, 1))
        local_dofs = solve_cell_masses(stored[1], stored[0], rhs)
        return scimba.xp.transpose(local_dofs, (0, 2, 1))

    def shifted_projector(
        self, phi: Callable, u: Callable | None = None, rule: Any = None
    ) -> scimba.xp.ndarray:
        """Project ``u(phi(x)) J(x)``, ``phi`` a map that sends the points anywhere.

        The projection reads its target inside the per-cell ``vmap``, where only
        the cell's own quadrature points exist; ``u(phi(x))`` with a non-local
        ``phi`` (a transported solution, a particle push) is not a function of
        them. So ``phi`` is applied once, outside, on the WHOLE batch of
        quadrature points (every cell at once: a foot that depends on the
        whole solution, Vlasov-Poisson, is allowed); ``u`` (this object's
        ``evaluate`` by default, which locates each mapped point) is read
        there, and the values are assembled by :meth:`_local_rhs` (``values``)
        and solved by the masses of :meth:`projector`. Keeping the mapped
        points in the domain is ``phi``'s business.

        ``phi`` may return ``(mapped, jacobian)``: ``jacobian`` ``(n,)`` or
        ``(n, 1)``, the factor ``J(x)`` at the UNSHIFTED points that
        multiplies the target (the Lagrange-Galerkin right-hand side
        ``f^n(X(x)) det grad X(x)`` of a map that does not preserve volumes);
        ``J = 1`` when it returns the points alone.

        Args:
            phi: ``(n_points, dim) -> (n_points, dim)``, the map, or ``->
                (mapped, jacobian)``.
            u: ``(n_points, dim) -> (n_points, out_dim)``, read at the mapped
                points; this object (its current ``dofsl``) when None.
            rule: another reference rule for the right-hand side only (an
                object with ``volumic_points`` / ``volumic_weights``, or
                ``(points, weights)`` on the unit cell): a richer quadrature
                of a target that is only piecewise smooth; the masses stay
                those of :meth:`projector`. The mesh's own rule if None.

        Returns:
            The DOF coefficients of the projection of ``(u o phi) J``.
        """
        from scimba_jax.linear_approximation.variables.samples import (
            reference_rule,
            rule_points,
            shifted_values,
        )

        ref_rule = reference_rule(rule)
        x_all = rule_points(self.mesh, ref_rule)
        n_cells, n_quad = x_all.shape[:2]
        values = shifted_values(
            phi, self.evaluate if u is None else u, x_all.reshape(n_cells * n_quad, -1)
        )
        values = values.reshape(n_cells, n_quad, -1)
        return self._dofs_from_local_rhs(
            self._local_rhs(self, ref_rule=ref_rule, values=values)
        )

    def sample_projector(
        self,
        points: scimba.xp.ndarray,
        values: scimba.xp.ndarray,
        weights: scimba.xp.ndarray | None = None,
        mass: str = "space",
        regularisation: float = 0.0,
    ) -> scimba.xp.ndarray:
        """Project the measure ``sum_p w_p g_p delta_{z_p}``: scattered samples.

        The right-hand side ``rhs_vi = sum_{p in K} w_p g_pv test_iv(z_p)`` of
        each cell (the points located once, summed per cell), solved by:

        - ``mass="space"``: the masses of :meth:`projector` (the stored
          factorisation when there is one). With ``w_p g_p`` a quadrature of
          ``g`` (particles carrying a value and a volume), a Monte-Carlo or
          particle quadrature of the L2 projection of ``g``;
        - ``mass="samples"``: the masses of the SAME samples, ``sum_{p in K}
          w_p test_i(z_p) trial_j(z_p)`` (the discrete weighted least
          squares; the samples are the quadrature on both sides). An element
          of the space is then reproduced exactly (``M_s^-1 M_s = I`` where
          the space's mass gives ``M^-1 M_s``); this does not make long
          repeated remaps of a general field stable at a fixed number of
          samples per cell. A cell
          with fewer than ``nb_basis`` samples has a singular mass: refused
          on concrete points, ``nan`` under a trace, unless
          ``regularisation > 0`` (``M_s + eps M``, ``M`` the space's mass: a
          cell without samples then gets zero).

        Args:
            points: ``(n, dim)``, the sample points.
            values: ``(n, out_dim)``, the values ``g_p``.
            weights: ``(n,)`` or ``(n, 1)``, the weights ``w_p``; ones if None.
            mass: ``"space"`` or ``"samples"``.
            regularisation: ``eps`` of ``M_s + eps M`` (``mass="samples"``).

        Returns:
            The DOF coefficients, ``(n_cells, nb_basis, out_dim)``.

        Raises:
            ValueError: for an unknown ``mass``, or a singular sample mass
                (concrete points, no regularisation).
        """
        from scimba_jax.linear_approximation.variables.samples import (
            check_sample_mass,
            located_test_trial_values,
            located_test_values,
            sample_masses,
            weighted_values,
        )

        if mass not in ("space", "samples"):
            raise ValueError(f"mass must be 'space' or 'samples', got {mass!r}")
        n_cells = self.mesh.n_cells_total
        if mass == "space":
            cells, test = located_test_values(self, points)
        else:
            cells, test, trial = located_test_trial_values(self, points)
        rows = scimba.xp.einsum("pv,piv->pvi", weighted_values(values, weights), test)
        rhs = scimba.ops.segment_sum(rows, cells, n_cells)
        if mass == "space":
            return self._dofs_from_local_rhs(rhs)
        masses = scimba.ops.segment_sum(
            sample_masses(test, trial, weights), cells, n_cells
        )
        check_sample_mass(
            scimba.ops.segment_sum(scimba.xp.ones_like(cells), cells, n_cells),
            self.test_basis.nb_basis,
            "cell",
            regularisation,
        )
        if regularisation > 0.0:
            masses = masses + regularisation * VariablesDG._local_mass_matrices(self)
        local_dofs = scimba.vmap(scimba.vmap(scimba.xp.linalg.solve))(masses, rhs)
        return scimba.xp.transpose(local_dofs, (0, 2, 1))

    @staticmethod
    def _classical_projector_pure(
        variables_pytree: Any, f: Callable
    ) -> scimba.xp.ndarray:
        """Differentiable projector (never uses the stored mass)."""
        mass = VariablesDG._local_mass_matrices(variables_pytree)
        rhs = VariablesDG._local_rhs(variables_pytree, f)
        local_dofs = scimba.vmap(scimba.vmap(scimba.xp.linalg.solve))(mass, rhs)
        return scimba.xp.transpose(local_dofs, (0, 2, 1))

    @staticmethod
    def _projector_with_local_postprocessing_pure(
        variables_pytree: Any, f: Callable
    ) -> scimba.xp.ndarray:
        """Projector with local post-processing (damped Newton per cell)."""
        out_dim = variables_pytree.trial_basis.out_dim
        order = variables_pytree.trial_basis.nb_basis
        tol = 1e-10
        n_iter = variables_pytree.n_iter

        def _expansion(theta: scimba.xp.ndarray, variables_pytree: Any, idx: int):
            """``sum_i theta_i phi_i`` on one cell, as a ParamFunction."""
            dim = (
                getattr(variables_pytree.mesh, "ambient_dim", None)
                or variables_pytree.mesh.dim
            )

            def fn(vp, x_pt):
                b = vp.trial_basis(idx, x_pt[scimba.xp.newaxis, :])
                return scimba.xp.einsum("vi,qiv->qv", theta, b)[0]

            return ParamScalarFunction({"x": dim}, fn, f_type="x")

        def _post_processed(
            theta: scimba.xp.ndarray,
            variables_pytree: Any,
            idx: int,
            x: scimba.xp.ndarray,
        ) -> scimba.xp.ndarray:
            """``Op(u_theta)`` sampled at the cell's quadrature points."""
            op = variables_pytree.post_processing
            u = _expansion(theta, variables_pytree, idx)
            op_fn = op._eval_formula(u, pde_accessor=lambda vp: vp.post_processing)
            return scimba.vmap(
                lambda x_pt: scimba.xp.atleast_1d(op_fn(variables_pytree, x_pt))
            )(x)

        def _residual_func(
            theta: scimba.xp.ndarray,
            variables_pytree: Any,
            f_x_val: scimba.xp.ndarray,
            idx: int,
        ) -> scimba.xp.ndarray:
            """Computes the residual for the Newton method."""
            w, x = variables_pytree.mesh._local_weights_points(idx)
            b_test = variables_pytree.test_basis(idx, x)

            u_post = _post_processed(theta, variables_pytree, idx, x)
            rhs = scimba.xp.einsum("q,qv,qiv->vi", w, u_post - f_x_val, b_test)
            return rhs

        @scimba.custom_vjp
        def newton_solve(theta, variables_pytree, f_x_val, idx):
            def newton_step(carry, _):
                theta_c, vars_c, f_val_c, idx_c = carry
                res = _residual_func(theta_c, vars_c, f_val_c, idx_c)
                res_vec = -res.reshape(out_dim * order)
                norm_res = scimba.xp.linalg.norm(res_vec)

                def do_step(operand):
                    t, v, fv, ic, rv = operand
                    J = scimba.jacrev(_residual_func, argnums=0)(t, v, fv, ic)
                    J_mat = J.reshape(out_dim * order, out_dim * order)
                    delta = scimba.xp.linalg.lstsq(J_mat, rv)[0].reshape(out_dim, order)

                    # Damped step: the best of a few lengths, the full one included.
                    alphas = scimba.xp.array([1.0, 0.5, 0.25, 0.1, 0.05, 0.01])

                    def residual_norm(a):
                        return scimba.xp.linalg.norm(
                            _residual_func(t + a * delta, v, fv, ic).ravel()
                        )

                    norms = scimba.vmap(residual_norm)(alphas)
                    best = alphas[scimba.xp.argmin(norms)]
                    return t + best * delta

                operand = (theta_c, vars_c, f_val_c, idx_c, res_vec)
                new_theta = scimba.lax.cond(
                    norm_res > tol, do_step, lambda op: op[0], operand
                )
                return (new_theta, vars_c, f_val_c, idx_c), norm_res

            # Stops once converged (a converged cell no longer moves).
            def keep_going(state):
                step, _, norm = state
                return (step < n_iter) & (norm > tol)

            def body(state):
                step, carry, _ = state
                carry, norm = newton_step(carry, None)
                return step + 1, carry, norm

            carry_init = (theta, variables_pytree, f_x_val, idx)
            _, carry_final, _ = scimba.lax.while_loop(
                keep_going, body, (0, carry_init, scimba.xp.inf)
            )
            return carry_final[0]

        def newton_solve_fwd(theta, variables_pytree, f_x_val, idx):
            theta_star = newton_solve(theta, variables_pytree, f_x_val, idx)
            return theta_star, (theta_star, variables_pytree, f_x_val, idx)

        def newton_solve_bwd(res, g):
            theta_star, variables_pytree, f_x_val, idx = res

            # 1. Compute Jacobian w.r.t theta (DOFs)
            J_theta = scimba.jacrev(_residual_func, argnums=0)(
                theta_star, variables_pytree, f_x_val, idx
            )
            J_mat_theta = J_theta.reshape(out_dim * order, out_dim * order)
            J_mat_theta_reg = J_mat_theta + 1e-6 * scimba.xp.eye(out_dim * order)

            # 2. Solve the adjoint system: J_theta^T * lambda = -g
            lam = scimba.xp.linalg.solve(J_mat_theta_reg.T, -g.ravel())
            # The fitted DOFs do not depend on the Newton starting point.
            g_theta_0 = scimba.xp.zeros_like(theta_star)

            # 3. Cotangent of p (and of the target): -F_p^T J^-T g = F_p^T lambda.
            _, vjp_func = scimba.vjp(
                lambda vp, fx: _residual_func(theta_star, vp, fx, idx),
                variables_pytree,
                f_x_val,
            )
            lam_reshaped = lam.reshape(out_dim, order)
            g_variables_pytree, g_f_x_val = vjp_func(lam_reshaped)

            g_idx = scimba.tree_util.tree_map(scimba.xp.zeros_like, idx)

            return (g_theta_0, g_variables_pytree, g_f_x_val, g_idx)

        newton_solve.defvjp(newton_solve_fwd, newton_solve_bwd)

        def _pin_constant(theta: scimba.xp.ndarray, idx: int) -> scimba.xp.ndarray:
            """Make the cell mean of ``u_theta`` vanish."""
            w, x = variables_pytree.mesh._local_weights_points(idx)
            b = variables_pytree.trial_basis(idx, x)  # (q, i, v)
            measure = scimba.xp.sum(w)

            def per_variable(v):
                bv = b[:, :, v]  # (q, i)
                ones_coeffs = scimba.xp.linalg.lstsq(bv, scimba.xp.ones_like(w))[
                    0
                ]  # (i,)
                mean = scimba.xp.sum(w * (bv @ theta[v])) / measure
                return theta[v] - mean * ones_coeffs

            return scimba.vmap(per_variable)(scimba.xp.arange(out_dim))

        def _local_projector_newton(idx: int):
            _, x = variables_pytree.mesh._local_weights_points(idx)
            # Not zero: the Jacobian of u**4 vanishes at u = 0.
            theta = 0.1 * scimba.xp.ones((out_dim, order))
            f_x_val = f(x)
            theta_star = newton_solve(theta, variables_pytree, f_x_val, idx)
            if variables_pytree.post_processing.kills_constants:
                theta_star = _pin_constant(theta_star, idx)
            return theta_star

        local_dofs_post = scimba.vmap(_local_projector_newton)(
            scimba.xp.arange(variables_pytree.mesh.n_cells_total)
        )

        return scimba.xp.transpose(local_dofs_post, (0, 2, 1))

    @staticmethod
    def _classical_evaluate_quad_pure(
        variables_pytree: Any, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable version: takes variables_pytree as argument."""

        def _local_evaluate_quad_traced(idx, x_pts):
            b = variables_pytree.trial_basis(idx, x_pts)
            theta = variables_pytree.dofsl[idx]
            return scimba.xp.einsum("iv,qiv->qv", theta, b)

        return scimba.vmap(_local_evaluate_quad_traced)(
            scimba.xp.arange(variables_pytree.mesh.n_cells_total), inputs
        )


# Module level: a `scimba.jit` built per call would retrace every time.
_jitted_mass = scimba.jit(VariablesDG._local_mass_matrices, static_argnames=("weight",))
