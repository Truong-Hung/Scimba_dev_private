"""phi-FEM on the Galerkin infrastructure: matrix-free, traced, differentiable.

``u_h = phi w_h``, ``v_h = phi s_h``, a boundary term and Burman's ghost penalty,
written as one residual over every cell and face weighted by 0/1 masks, so the
level set can be a parameter and a batch of level sets one ``vmap``.
"""

import copy
from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (
    EllipticFEschemeMonoSpace,
)
from scimba_jax.linear_approximation.galerkin.galerkin import Galerkin
from scimba_jax.linear_approximation.meshes import levelset_masks as masks
from scimba_jax.linear_approximation.meshes.levelset_classifier import (
    CUT,
    EXTERIOR,
    INTERIOR,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import (
    AbstractWeakForm,
    CellContext,
    evaluate_in_cell,
)


def _is_dynamic(obj: Any) -> bool:
    """Whether ``obj`` flattens to array leaves only (a pytree with parameters)."""
    leaves = scimba.tree_util.tree_leaves(obj)
    return len(leaves) > 0 and all(hasattr(leaf, "shape") for leaf in leaves)


def face_endpoint_values(
    mesh: Any, phi: Callable, faces: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``phi`` at both endpoints of each face, traceably.

    Args:
        mesh: A 2-D Cartesian mesh.
        phi: The level set, on one point.
        faces: Face indices, ``(n,)``.

    Returns:
        ``(n, 2)``.
    """
    along_y = scimba.xp.array([[0.0, 0.0], [0.0, 1.0]])  # an x-normal face runs along y
    along_x = scimba.xp.array([[0.0, 0.0], [1.0, 0.0]])

    def one(face):
        _, face_type = mesh._face_fidx_to_face_midx_and_face_type(
            scimba.xp.array([face])
        )
        corners = scimba.xp.where(face_type[0] == 0, along_y, along_x)
        local = mesh._unit_hyperplane_to_face(face, corners)
        physical = mesh.mapping.local_mapping(local)
        return scimba.vmap(phi)(physical)

    return scimba.vmap(one)(faces)


class PhiFEMscheme(EllipticFEschemeMonoSpace):
    """phi-FEM for a Dirichlet problem on ``{phi < 0}``, on a background mesh.

    Trial and test functions are multiplied by the level set (``u = 0`` on
    ``{phi = 0}``); the residual adds the boundary term and the ghost penalties.

    Args:
        pde: The physical model (the weak form), without boundary condition.
        variables: The FE space on the background Cartesian mesh.
        phi: The level set, ``phi < 0`` inside; a plain function, or a pytree
            whose leaves are then parameters of the scheme (learnable
            geometry).
        sigma_D: The ghost-penalty coefficient.
        cell_weights: Optional per-cell weights for the volume term in place
            of the hard active mask (e.g. ``smooth_active_weight``).

    Raises:
        ValueError: If the model registers a boundary condition, or the space
            is not scalar, or carries a post-processing.
    """

    #: It replaces the whole assembly.
    DEFAULT_ASSEMBLY = "general"

    #: Mesh storage this scheme reads: volumes, and the interior faces of the
    #: ghost penalty.
    STORAGE_NEEDS = "all"

    #: The ghost penalty couples face neighbours.
    JACOBIAN_COUPLES_FACES = True

    #: Its own assembly, which does not add the nonlocal boundary operators.
    SUPPORTS_NONLOCAL_BOUNDARY = False

    def __init__(
        self,
        pde: AbstractPhysicalWeakModel | AbstractWeakForm,
        variables: VariablesFE,
        phi: Callable,
        sigma_D: float = 1.0,  # noqa: N803
        cell_weights: Any = None,
    ):
        if not isinstance(pde, AbstractPhysicalWeakModel):
            pde = AbstractPhysicalWeakModel.from_weak_form(pde)
        if getattr(pde, "boundary_conditions", {}):
            raise ValueError(
                "phi-FEM imposes u = 0 on {phi = 0} through the ansatz u = phi w; "
                "the model must register no boundary condition."
            )
        if variables.trial_basis.basis_type != "scalar":
            raise ValueError("PhiFEMscheme supports scalar spaces only.")
        if variables.post_processing is not None:
            raise ValueError("PhiFEMscheme does not support a post-processing.")
        self.phi = phi
        # Decided once and carried as metadata (never re-asked during a flatten).
        self._phi_dynamic = _is_dynamic(phi)
        self.sigma_D = float(sigma_D)
        # The ghost penalty couples two cells: every product is a JVP.
        super().__init__(pde, variables, linearization="jvp")
        mesh = variables.mesh
        if mesh.dim != 2:
            raise ValueError("PhiFEMscheme is 2-D for now (the classification is).")
        # Read once: a traced mesh cannot give `Mesh.h`.
        self.h = float(mesh.h)
        self._set_masks(cell_weights)

    def with_level_set(self, phi: Callable, cell_weights: Any = None) -> "PhiFEMscheme":
        """The same scheme on another level set: masks recomputed, geometry kept.

        Traceable, unlike the constructor:
        ``scimba.vmap(lambda r: scheme.with_level_set(Circle(r)))``.

        Args:
            phi: The new level set.
            cell_weights: See the constructor.

        Returns:
            A shallow copy carrying ``phi`` and its masks.
        """
        other = copy.copy(self)
        other.phi = phi
        other._phi_dynamic = _is_dynamic(phi)
        other._set_masks(cell_weights)
        return other

    # ------------------------------------------------------------------
    # Classification, with fixed shapes
    # ------------------------------------------------------------------
    def _set_masks(self, cell_weights: Any) -> None:
        """Compute every 0/1 weight the residual reads, from ``phi`` (floats)."""
        mesh = self.variables.mesh
        tags = masks.cell_tags(self.phi, masks.cell_vertices(mesh))
        active = masks.active_mask(tags)
        self.cell_weights = (
            active if cell_weights is None else scimba.xp.asarray(cell_weights)
        )
        self.cut_weights = (tags == CUT).astype(float)
        self.active_dofs = masks.active_dof_mask(
            self.variables.connectivity, active, self.variables.n_nodes_total
        )

        faces = scimba.xp.asarray(mesh.internal_faces_idx)
        left, right = mesh._face_fidx_to_neighbors_fidx(faces)
        tl, tr = tags[left], tags[right]
        both_cut = (tl == CUT) & (tr == CUT)
        endpoints = face_endpoint_values(mesh, self.phi, faces)
        ends_outside = scimba.xp.all(endpoints > 0.0, axis=1)
        ends_inside = scimba.xp.all(endpoints < 0.0, axis=1)
        # A (cut, cut) face is boundary when both endpoints are outside, else ghost.
        adj_cut = ((tl == INTERIOR) & (tr == CUT)) | ((tl == CUT) & (tr == INTERIOR))
        ext_cut = ((tl == EXTERIOR) & (tr == CUT)) | ((tl == CUT) & (tr == EXTERIOR))
        ghost = adj_cut | (both_cut & ~ends_outside)
        boundary = ext_cut | (both_cut & ends_outside)
        # The active cell carries the boundary term (the left one if both cut).
        left_active = tl >= CUT
        self.ghost_weights = ghost.astype(float)
        self.boundary_left = (boundary & left_active).astype(float)
        self.boundary_right = (boundary & ~left_active).astype(float)
        del ends_inside

    # ------------------------------------------------------------------
    # Pytree: the level set and the masks travel with the scheme
    # ------------------------------------------------------------------
    _MASKS = (
        "cell_weights",
        "cut_weights",
        "active_dofs",
        "ghost_weights",
        "boundary_left",
        "boundary_right",
    )

    # ------------------------------------------------------------------
    # The ansatz: u = phi w, v = phi s
    # ------------------------------------------------------------------
    def local_variables(
        self,
        idx: int,
        dofsl: scimba.xp.ndarray | None = None,
        x_hat: scimba.xp.ndarray | None = None,
        geom: Any = None,
        dofsl_is_gathered: bool = False,
    ) -> Any:
        """``phi * (sum_j w_j psi_j)`` on cell ``idx``, as a ParamFunction.

        Args:
            idx: Cell index.
            dofsl: Global DOFs, or None for the scheme's.
            x_hat: See the parent.
            geom: See the parent.
            dofsl_is_gathered: See the parent.

        Returns:
            The trial function.
        """
        inner = super().local_variables(idx, dofsl, x_hat, geom, dofsl_is_gathered)

        def fn(scheme_pytree, x):
            return scheme_pytree.phi(x) * inner(scheme_pytree, x)

        return self._as_param_function(fn)

    def local_test_field(
        self,
        idx: int,
        c: scimba.xp.ndarray,
        x_hat: scimba.xp.ndarray | None = None,
        geom: Any = None,
    ) -> Any:
        """``phi * (sum_j c_j psi_j)`` on cell ``idx``.

        Args:
            idx: Cell index.
            c: Test coefficients, ``(nb_basis,)``.
            x_hat: See the parent.
            geom: See the parent.

        Returns:
            The test function.
        """
        inner = super().local_test_field(idx, c, x_hat, geom)

        def fn(scheme_pytree, x):
            return scheme_pytree.phi(x) * inner(scheme_pytree, x)

        return self._as_param_function(fn)

    def local_test_basis(
        self, idx: int, i: int, x_hat: scimba.xp.ndarray | None = None, geom: Any = None
    ) -> Any:
        """``phi * psi_i`` on cell ``idx``.

        Args:
            idx: Cell index.
            i: Local basis index.
            x_hat: See the parent.
            geom: See the parent.

        Returns:
            The test function.
        """
        inner = super().local_test_basis(idx, i, x_hat, geom)

        def fn(scheme_pytree, x):
            return scheme_pytree.phi(x) * inner(scheme_pytree, x)

        return self._as_param_function(fn)

    # ------------------------------------------------------------------
    # The method-specific terms
    # ------------------------------------------------------------------
    @staticmethod
    def _ghost_volume_rows(scheme_pytree: Any, dofsl: scimba.xp.ndarray, cell: int):
        """``sigma h^2 (int Lap(u_h) Lap(v_h) + l(Lap(v_h)))`` on one cell."""
        mesh = scheme_pytree.variables.mesh
        n_basis = scheme_pytree.order
        w_quad, x_quad = mesh._local_weights_points(cell)
        factor = scheme_pytree.sigma_D * scheme_pytree.h**2

        def _pde_from_scheme(sp):
            return sp.pde.weak_form

        lap_u = scheme_pytree.local_variables(cell, dofsl).laplacian("x")

        context = CellContext(cell, None, mesh)

        def integrals(c):
            lap_v = scheme_pytree.local_test_field(cell, c).laplacian("x")
            l_func = scheme_pytree.pde.weak_form._eval_linear_form(
                lap_v, pde_accessor=_pde_from_scheme, cell_context=context
            )
            values = scimba.vmap(
                lambda x: lap_u(scheme_pytree, x) * lap_v(scheme_pytree, x)
                + evaluate_in_cell(context, l_func, scheme_pytree, x)
            )(x_quad)
            return factor * scimba.xp.sum(
                values.reshape(values.shape[0], -1) * w_quad[:, None], axis=0
            )

        return scimba.jacfwd(integrals)(scimba.xp.zeros(n_basis)).T

    @staticmethod
    def _face_rows(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, face: int, left: int, right: int
    ) -> tuple[
        scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray
    ]:
        """The ghost and boundary contributions of one interior face, both sides."""
        mesh = scheme_pytree.variables.mesh
        n_basis = scheme_pytree.order
        w_quad, x_quad = mesh._local_weights_points_interface(face)
        normals = mesh._local_unit_normals_interface(face)
        ghost_factor = scheme_pytree.sigma_D * scheme_pytree.h

        grad_left = scheme_pytree.local_variables(left, dofsl).gradient("x")
        grad_right = scheme_pytree.local_variables(right, dofsl).gradient("x")

        def dn(func, x, n):
            return scimba.xp.dot(func(scheme_pytree, x).reshape(-1), n)

        jump = scimba.vmap(lambda x, n: dn(grad_left, x, n) - dn(grad_right, x, n))(
            x_quad, normals
        )  # (n_quad,)
        dn_left = scimba.vmap(lambda x, n: dn(grad_left, x, n))(x_quad, normals)
        dn_right = scimba.vmap(lambda x, n: dn(grad_right, x, n))(x_quad, normals)

        def side(cell, sign):
            def integrals(c):
                v = scheme_pytree.local_test_field(cell, c)
                dn_v = scimba.vmap(lambda x, n: dn(v.gradient("x"), x, n))(
                    x_quad, normals
                )
                v_q = scimba.vmap(lambda x: v(scheme_pytree, x).reshape(()))(x_quad)
                ghost = ghost_factor * scimba.xp.sum(w_quad * jump * sign * dn_v)
                dn_u = dn_left if sign > 0 else dn_right
                boundary = -scimba.xp.sum(w_quad * sign * dn_u * v_q)
                return scimba.xp.stack([ghost, boundary])

            rows = scimba.jacfwd(integrals)(scimba.xp.zeros(n_basis))  # (2, nb_basis)
            return rows[0][:, None], rows[1][:, None]

        ghost_l, boundary_l = side(left, 1.0)
        ghost_r, boundary_r = side(right, -1.0)
        return ghost_l, ghost_r, boundary_l, boundary_r

    # ------------------------------------------------------------------
    # The residual
    # ------------------------------------------------------------------
    @staticmethod
    def _assembly_scheme_pure(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The phi-FEM residual, every cell and every face weighted."""
        variables = scheme_pytree.variables
        connectivity = variables.connectivity
        mesh = variables.mesh
        n_nodes, out_dim = dofsl.shape
        cells = scimba.xp.arange(mesh.n_cells_total)

        b_all, l_all = scimba.vmap(
            lambda c: EllipticFEschemeMonoSpace._assembly_local_volume_cell_pure(
                scheme_pytree, dofsl, c
            )
        )(cells)
        ghost_volume = scimba.vmap(
            lambda c: PhiFEMscheme._ghost_volume_rows(scheme_pytree, dofsl, c)
        )(cells)
        rows = (
            scheme_pytree.cell_weights[:, None, None] * (b_all - l_all)
            + scheme_pytree.cut_weights[:, None, None] * ghost_volume
        )
        res = scimba.at(scimba.xp.zeros((n_nodes, out_dim)))[
            connectivity.reshape(-1)
        ].add(rows.reshape(-1, out_dim))

        faces = scimba.xp.asarray(mesh.internal_faces_idx)
        left, right = mesh._face_fidx_to_neighbors_fidx(faces)
        ghost_l, ghost_r, bnd_l, bnd_r = scimba.vmap(
            lambda f, a, b: PhiFEMscheme._face_rows(scheme_pytree, dofsl, f, a, b)
        )(faces, left, right)
        g = scheme_pytree.ghost_weights[:, None, None]
        rows_left = g * ghost_l + scheme_pytree.boundary_left[:, None, None] * bnd_l
        rows_right = g * ghost_r + scheme_pytree.boundary_right[:, None, None] * bnd_r
        res = scimba.at(res)[connectivity[left].reshape(-1)].add(
            rows_left.reshape(-1, out_dim)
        )
        res = scimba.at(res)[connectivity[right].reshape(-1)].add(
            rows_right.reshape(-1, out_dim)
        )

        # Inactive DOFs pinned to zero by a blend (the operator stays transposable).
        active = scheme_pytree.active_dofs[:, None]
        return (active * res + (1.0 - active) * dofsl).reshape(-1)

    # The residual's own derivatives (the FE cell-by-cell routes do not see `phi`).
    _DENSE_JACOBIAN = "jacrev"
    _jacobian_scheme = staticmethod(Galerkin._jacobian_scheme)
    _jacobian_vector_product = staticmethod(Galerkin._jacobian_vector_product)

    # ------------------------------------------------------------------
    # Post-processing: u = phi w on the active cells
    # ------------------------------------------------------------------
    def evaluate_u(self, points: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``u_h = phi w_h`` at physical points.

        Args:
            points: ``(N, dim)``.

        Returns:
            ``(N,)``.
        """
        return scimba.vmap(self.phi)(points) * self.variables.evaluate(points)[:, 0]

    def _errors_at_quadrature(self, u_exact_fn: Callable) -> tuple:
        """Per-cell weighted squared errors of ``u`` and ``grad u``, active cells."""
        mesh = self.variables.mesh
        dofsl = self.variables.dofsl

        def one(cell):
            w_quad, x_quad = mesh._local_weights_points(cell)
            u_h = self.local_variables(cell, dofsl)
            grad_h = u_h.gradient("x")
            uh = scimba.vmap(lambda x: u_h(self, x).reshape(()))(x_quad)
            gh = scimba.vmap(lambda x: grad_h(self, x).reshape(-1))(x_quad)
            ue = scimba.vmap(lambda x: scimba.xp.asarray(u_exact_fn(x)).reshape(()))(
                x_quad
            )
            ge = scimba.vmap(lambda x: scimba.jacobian(u_exact_fn)(x).reshape(-1))(
                x_quad
            )
            weight = self.cell_weights[cell]
            return (
                weight * scimba.xp.sum(w_quad * (uh - ue) ** 2),
                weight * scimba.xp.sum(w_quad * ue**2),
                weight * scimba.xp.sum(w_quad[:, None] * (gh - ge) ** 2),
                weight * scimba.xp.sum(w_quad[:, None] * ge**2),
            )

        parts = scimba.vmap(one)(scimba.xp.arange(mesh.n_cells_total))
        return tuple(scimba.xp.sum(p) for p in parts)

    def l2_error(self, u_exact_fn: Callable, relative: bool = False) -> float:
        """``||u_h - u||_{L2(Omega_h)}``, over the active cells.

        Args:
            u_exact_fn: The exact solution, on one point.
            relative: Divide by ``||u||``.

        Returns:
            The error.
        """
        num, den, _, _ = self._errors_at_quadrature(u_exact_fn)
        return float(scimba.xp.sqrt(num / den) if relative else scimba.xp.sqrt(num))

    def h1_seminorm_error(self, u_exact_fn: Callable, relative: bool = False) -> float:
        """``||grad(u_h - u)||_{L2(Omega_h)}``, over the active cells.

        Args:
            u_exact_fn: The exact solution, on one point.
            relative: Divide by ``||grad u||``.

        Returns:
            The error.
        """
        _, _, num, den = self._errors_at_quadrature(u_exact_fn)
        return float(scimba.xp.sqrt(num / den) if relative else scimba.xp.sqrt(num))


__all__ = ["PhiFEMscheme", "face_endpoint_values"]
