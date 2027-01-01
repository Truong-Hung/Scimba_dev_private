"""Periodic DG scheme on a Cartesian hyper-rectangle.

Each axis's two boundary sides are paired by index and treated as interior
faces through the flux's ``__call__``. Register no Dirichlet condition on the
``pde``, and keep ``is_identity_mapping`` true to the mesh's mapping.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme_mono_space import (
    EllipticDGschemeMonoSpace,
    _CellDofs,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import AbstractFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh, side_name
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm


class PeriodicEllipticDGscheme(EllipticDGschemeMonoSpace):
    """EllipticDGschemeMonoSpace on a domain periodic along every axis.

    Same constructor and assembly contract as the base; pass it as
    ``TimeDiscreteDGscheme(..., scheme_cls=PeriodicEllipticDGscheme)`` in time.

    Args:
        pde: The physical weak model, with no Dirichlet condition registered.
        variables: The DG variables on a Cartesian hyper-rectangle mesh.
        flux: The interface flux.
        boundary_scale: Optional boundary scale, passed to the base scheme.

    Raises:
        NotImplementedError: If the mesh is not a Cartesian ``Mesh``.
    """

    def __init__(
        self,
        pde: AbstractWeakForm,
        variables: VariablesDG,
        flux: AbstractFlux,
        boundary_scale: Any = None,
    ):
        mesh = variables.mesh
        # A type test: an UnstructuredMesh also has `boundary_groups`.
        if not isinstance(mesh, Mesh):
            raise NotImplementedError(
                f"PeriodicEllipticDGscheme needs a Cartesian hyper-rectangle "
                f"mesh, whose opposite sides it pairs up by index through "
                f"`boundary_groups` (see the module docstring). "
                f"{type(mesh).__name__} has no such structure -- periodicity "
                f"on an unstructured mesh is not supported yet."
            )
        super().__init__(
            pde,
            variables,
            flux,
            boundary_scale=boundary_scale,
        )

    @staticmethod
    def _axis_pairs(mesh: Any, axis: int):
        """Cells and face ids of one axis's wrap-around pairs."""
        low_name, high_name = side_name(axis, False), side_name(axis, True)
        faces_low = scimba.xp.asarray(mesh.boundary_groups[low_name])
        faces_high = scimba.xp.asarray(mesh.boundary_groups[high_name])
        # Interior cell: second neighbour of a low face, first of a high one.
        idx_low = mesh._face_fidx_to_neighbors_fidx(faces_low)[1]
        idx_high = mesh._face_fidx_to_neighbors_fidx(faces_high)[0]
        return idx_high, faces_high, idx_low, faces_low

    @staticmethod
    def _axis_wrap_faces_pure(scheme_pytree: Any, dofsl: scimba.xp.ndarray, axis: int):
        """``(idx_high, fluxHigh, idx_low, fluxLow)`` for one axis's wrap faces."""
        mesh = scheme_pytree.variables.mesh
        n_basis = scheme_pytree.order
        out_dim = scheme_pytree.out_dim
        idx_high, faces_high, idx_low, faces_low = PeriodicEllipticDGscheme._axis_pairs(
            mesh, axis
        )
        nL = scimba.at(scimba.xp.zeros((mesh.dim,)))[axis].set(1.0)

        def one_pair(idxH, idxL_cell, f_high, f_low):  # noqa: N803
            w_quad, xH_quad = mesh._local_weights_points_interface(f_high)
            _, xL_quad = mesh._local_weights_points_interface(f_low)
            n_quad_all = scimba.xp.broadcast_to(nL, xH_quad.shape)
            return EllipticDGschemeMonoSpace._paired_face_flux_pure(
                scheme_pytree,
                dofsl,
                idxH,
                idxL_cell,
                n_basis,
                out_dim,
                xH_quad,
                xL_quad,
                n_quad_all,
                w_quad,
            )

        fluxHigh, fluxLow = scimba.vmap(one_pair)(
            idx_high, idx_low, faces_high, faces_low
        )
        return idx_high, fluxHigh, idx_low, fluxLow

    @staticmethod
    def _assembly_scheme_pure(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The base (volume + interior faces) residual, plus every axis's wrap."""
        mesh = scheme_pytree.variables.mesh
        res = EllipticDGschemeMonoSpace._assembly_scheme_pure(scheme_pytree, dofsl)
        res = res.reshape(
            mesh.n_cells_total, scheme_pytree.order, scheme_pytree.out_dim
        )
        for axis in range(mesh.dim):
            idx_high, fluxHigh, idx_low, fluxLow = (
                PeriodicEllipticDGscheme._axis_wrap_faces_pure(
                    scheme_pytree, dofsl, axis
                )
            )
            res = scimba.at(res)[idx_high].add(fluxHigh)
            res = scimba.at(res)[idx_low].add(fluxLow)
        return res.reshape(-1)

    @staticmethod
    def _jacobian_scheme(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The base Jacobian, plus every axis's wrap (scattered into its rows)."""
        n_dof = scimba.xp.size(dofsl)
        jac = EllipticDGschemeMonoSpace._jacobian_scheme(scheme_pytree, dofsl)
        return PeriodicEllipticDGscheme._add_wraps(
            scheme_pytree, jac, lambda rows: scimba.jacrev(rows)(dofsl), (n_dof,)
        ).reshape(n_dof, n_dof)

    @staticmethod
    def _add_wraps(
        scheme_pytree: Any, out: Any, derive: Callable, tail: tuple
    ) -> scimba.xp.ndarray:
        """``out`` plus ``derive`` of every axis's wrap rows, scattered into them."""
        mesh = scheme_pytree.variables.mesh
        block = (scheme_pytree.order, scheme_pytree.out_dim) + tail
        out = out.reshape((mesh.n_cells_total,) + block)
        for axis in range(mesh.dim):

            def wrap_rows(d, _axis=axis):
                _, flux_high, _, flux_low = (
                    PeriodicEllipticDGscheme._axis_wrap_faces_pure(
                        scheme_pytree, d, _axis
                    )
                )
                return flux_high, flux_low

            idx_high, _, idx_low, _ = PeriodicEllipticDGscheme._axis_pairs(mesh, axis)
            high, low = derive(wrap_rows)
            out = scimba.at(out)[idx_high].add(
                high.reshape((idx_high.shape[0],) + block)
            )
            out = scimba.at(out)[idx_low].add(low.reshape((idx_low.shape[0],) + block))
        return out

    @staticmethod
    def element_matrices_and_residual(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The base blocks and residual, plus every axis's wrap pairs.

        A wrap pair adds to its two cells' blocks and two more couplings.

        Args:
            scheme_pytree: The (periodic) scheme.
            dofsl: Where to linearise.
            chunk: See :meth:`EllipticDGschemeMonoSpace.element_matrices`.

        Returns:
            ``((cells, couplings), residual)``, as the base class returns them.
        """
        mesh = scheme_pytree.variables.mesh
        n_basis, out_dim = scheme_pytree.order, scheme_pytree.out_dim
        (cells, couplings), residual = (
            EllipticDGschemeMonoSpace.element_matrices_and_residual(
                scheme_pytree, dofsl, chunk
            )
        )
        residual = residual.reshape(mesh.n_cells_total, n_basis, out_dim)
        eye = scimba.xp.eye(n_basis * out_dim).reshape(-1, n_basis, out_dim)
        for axis in range(mesh.dim):
            idx_high, faces_high, idx_low, faces_low = (
                PeriodicEllipticDGscheme._axis_pairs(mesh, axis)
            )
            normal = scimba.at(scimba.xp.zeros((mesh.dim,)))[axis].set(1.0)

            def one_pair(idx_h, idx_l, f_high, f_low):
                w_quad, x_high = mesh._local_weights_points_interface(f_high)
                _, x_low = mesh._local_weights_points_interface(f_low)
                normals = scimba.xp.broadcast_to(normal, x_high.shape)

                def rows(theta_h, theta_l):
                    return EllipticDGschemeMonoSpace._paired_face_flux_pure(
                        scheme_pytree,
                        _CellDofs((idx_h, idx_l), (theta_h, theta_l)),
                        idx_h,
                        idx_l,
                        n_basis,
                        out_dim,
                        x_high,
                        x_low,
                        normals,
                        w_quad,
                    )

                (flux_h, flux_l), pullback = scimba.vjp(
                    rows, dofsl[idx_h], dofsl[idx_l]
                )

                def block(e, which):
                    cotangent = (
                        (e, scimba.xp.zeros_like(e))
                        if which == 0
                        else (
                            scimba.xp.zeros_like(e),
                            e,
                        )
                    )
                    return pullback(cotangent)

                shape = (n_basis, out_dim, n_basis, out_dim)
                from_high = scimba.vmap(lambda e: block(e, 0))(eye)
                from_low = scimba.vmap(lambda e: block(e, 1))(eye)
                hh, hl = (b.reshape(shape) for b in from_high)
                lh, ll = (b.reshape(shape) for b in from_low)
                return hh, hl, lh, ll, flux_h, flux_l

            hh, hl, lh, ll, flux_h, flux_l = scimba.vmap(one_pair)(
                idx_high, idx_low, faces_high, faces_low
            )
            cells = scimba.at(scimba.at(cells)[idx_high].add(hh))[idx_low].add(ll)
            residual = scimba.at(scimba.at(residual)[idx_high].add(flux_h))[
                idx_low
            ].add(flux_l)
            couplings = couplings + ((idx_high, idx_low, hl), (idx_low, idx_high, lh))
        return (cells, couplings), residual.reshape(-1)

    @staticmethod
    def _jacobian_vector_product(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, v: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The base JVP (volume + ordinary interior faces), plus every axis's wrap."""
        res = EllipticDGschemeMonoSpace._jacobian_vector_product(
            scheme_pytree, dofsl, v
        )
        v_shaped = v.reshape(dofsl.shape)
        return PeriodicEllipticDGscheme._add_wraps(
            scheme_pytree,
            res,
            lambda rows: scimba.jvp(rows, (dofsl,), (v_shaped,))[1],
            (),
        ).reshape(-1)
