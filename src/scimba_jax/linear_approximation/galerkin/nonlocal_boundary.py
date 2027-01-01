"""Discrete operator of a nonlocal boundary term, ``u -> T^T L T u + D^T d D u``.

``L = diag(A 1) - A`` with ``A = W K_sym W`` on the boundary quadrature points,
``T`` the trace of the DOFs and ``D^T d D`` the diagonal limit (2D only).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.physical_models.weak_boundary_conditions import (
    NonlocalBoundaryWeakForm,
    boundary_faces,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class NonlocalBoundaryOperator(ScimbaPytree):
    """``T^T L T + D^T d D`` on one named boundary.

    Args:
        name: The boundary's key in the model (reads its ``boundary_scale``).
        rows: ``(F, m)`` global node of each face's live basis functions (``numpy``).
        trace: ``(F, nq, m)`` those basis functions at the quadrature points.
        laplacian: ``(Q, Q)`` graph Laplacian ``L``, ``Q = F nq``.
        tangent: ``(F, nq, m)`` their tangential derivatives, or ``None``.
        diagonal: ``(F, nq)`` the diagonal weights ``d``, or ``None``.
    """

    def __init__(
        self,
        name: str,
        rows: np.ndarray,
        trace: scimba.xp.ndarray,
        laplacian: scimba.xp.ndarray,
        tangent: scimba.xp.ndarray | None = None,
        diagonal: scimba.xp.ndarray | None = None,
    ):
        self.name = name
        self.rows = rows
        self.trace = trace
        self.laplacian = laplacian
        self.tangent = tangent
        self.diagonal = diagonal

    def apply(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The operator times ``x``, componentwise.

        Args:
            x: Nodal values, ``(n_nodes, out_dim)``.

        Returns:
            The product, same shape.
        """
        n_faces, n_quad, _ = self.trace.shape
        local_x = x[self.rows]  # (F, m, out_dim)
        at_quad = scimba.xp.einsum("fqj,fja->fqa", self.trace, local_x)
        mixed = self.laplacian @ at_quad.reshape(n_faces * n_quad, -1)
        local = scimba.xp.einsum(
            "fqj,fqa->fja", self.trace, mixed.reshape(n_faces, n_quad, -1)
        )
        if self.tangent is not None:
            slopes = scimba.xp.einsum("fqj,fja->fqa", self.tangent, local_x)
            local = local + scimba.xp.einsum(
                "fqj,fqa->fja", self.tangent, self.diagonal[..., None] * slopes
            )
        return scimba.at(scimba.xp.zeros_like(x))[self.rows.reshape(-1)].add(
            local.reshape(-1, x.shape[1])
        )

    def coo(self, out_dim: int) -> tuple[scimba.xp.ndarray, np.ndarray, np.ndarray]:
        """The operator as ``(values, rows, cols)`` triplets on flat DOFs.

        Duplicates included: the reader sums them, as for the element matrices.

        Args:
            out_dim: Components per node; the kernel acts on each alike.

        Returns:
            ``(values, rows, cols)``, flat indices ``node * out_dim + comp``.
        """
        n_faces, n_quad, m = self.trace.shape
        by_face = self.laplacian.reshape(n_faces, n_quad, n_faces, n_quad)
        dense = scimba.xp.einsum("fqj,fqgp,gpk->fjgk", self.trace, by_face, self.trace)
        if self.tangent is not None:
            own = scimba.xp.einsum(
                "fqj,fq,fqk->fjk", self.tangent, self.diagonal, self.tangent
            )
            faces = scimba.xp.arange(n_faces)
            dense = scimba.at(dense)[faces, :, faces, :].add(own)
        dense = dense.reshape(n_faces * m, n_faces * m)
        nodes = self.rows.reshape(-1)
        width = scimba.xp.size(nodes)
        rows, cols = [], []
        for comp in range(out_dim):
            flat = nodes * out_dim + comp
            rows.append(np.repeat(flat, width))
            cols.append(np.tile(flat, width))
        values = scimba.xp.tile(dense.reshape(-1), out_dim)
        return values, np.concatenate(rows), np.concatenate(cols)


@scimba.jit
def _face_quadrature_and_trace(
    variables: Any, faces: scimba.xp.ndarray, behind: scimba.xp.ndarray
) -> tuple[scimba.xp.ndarray, ...]:
    """Weights, points, basis traces and their tangential derivatives on faces."""
    mesh = variables.mesh

    def one(face, cell):
        w, x = mesh._local_weights_points_interface(face)
        normals = mesh._local_unit_normals_interface(face)

        def values(p):
            return basis_values(variables.test_basis, cell, p, None)[0, :, 0]

        trace = scimba.vmap(values)(x)
        gradients = scimba.vmap(scimba.jacfwd(values))(x)  # (nq, nb_basis, dim)
        tangents = scimba.xp.stack([-normals[:, 1], normals[:, 0]], axis=-1)
        slopes = scimba.xp.einsum("qjd,qd->qj", gradients[..., :2], tangents)
        return w, x, trace, slopes

    return scimba.vmap(one)(faces, behind)


@scimba.jit
def _kernel_laplacian(
    condition: Any, points: scimba.xp.ndarray, weights: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``L = diag(A 1) - A``, ``A = W (K + K^T)/2 W``, diagonal of ``K`` excluded."""
    kernel = scimba.vmap(
        lambda a: scimba.vmap(lambda b: condition.kernel(a, b))(points)
    )(points)
    # x = y is the separate diagonal term: discard the kernel's value there.
    kernel = scimba.xp.where(scimba.xp.eye(points.shape[0], dtype=bool), 0.0, kernel)
    coupling = weights[:, None] * (0.5 * (kernel + kernel.T)) * weights[None, :]
    return scimba.xp.diag(scimba.xp.sum(coupling, axis=1)) - coupling


@scimba.jit
def _diagonal_weights(
    condition: Any, points: scimba.xp.ndarray, weights: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``d_q = w_q^2 c(x_q) / 2``, the weights of the diagonal pairs."""
    limit = scimba.vmap(scimba.vmap(condition.kernel_diagonal))(points)
    return 0.5 * weights**2 * limit


def _has_diagonal(condition: NonlocalBoundaryWeakForm) -> bool:
    """Whether the condition gives the diagonal limit of its kernel."""
    return (
        type(condition).kernel_diagonal is not NonlocalBoundaryWeakForm.kernel_diagonal
    )


def nonlocal_face_data(variables: Any, name: str) -> dict:
    """What a nonlocal term reads of one space on one named boundary.

    Args:
        variables: A nodal Lagrange-type space without post-processing.
        name: The boundary's name in the mesh.

    Returns:
        ``rows`` ``(F, m)`` the space's nodes alive on each face (``numpy``),
        ``trace`` ``(F, nq, m)`` their values at the quadrature points,
        ``tangent`` their tangential derivatives, ``weights`` ``(F, nq)``,
        ``points`` ``(F, nq, dim)``.
    """
    mesh = variables.mesh
    faces = np.asarray(boundary_faces(mesh, name))
    idx_l, idx_r = mesh._face_fidx_to_neighbors_fidx(scimba.xp.asarray(faces))
    behind = np.asarray(scimba.xp.where(idx_l < 0, idx_r, idx_l))
    weights, points, trace, tangent = _face_quadrature_and_trace(
        variables, scimba.xp.asarray(faces), scimba.xp.asarray(behind)
    )
    # Keep only the basis functions alive on each face.
    trace = np.asarray(trace)
    alive = np.abs(trace).max(axis=1) > 1e-12 * np.abs(trace).max()
    m = int(alive.sum(axis=1).max())
    cols = np.argsort(~alive, axis=1, kind="stable")[:, :m]
    connectivity = np.asarray(variables.connectivity)
    return {
        "rows": np.take_along_axis(connectivity[behind], cols, axis=1),
        "trace": np.take_along_axis(trace, cols[:, None, :], axis=2),
        "tangent": np.take_along_axis(np.asarray(tangent), cols[:, None, :], axis=2),
        "weights": np.asarray(weights),
        "points": np.asarray(points),
    }


def nonlocal_operator(
    condition: NonlocalBoundaryWeakForm, name: str, data: dict, dim: int
) -> NonlocalBoundaryOperator:
    """The operator of one condition on the faces ``data`` describes.

    Args:
        condition: The nonlocal condition (its kernel, its diagonal limit).
        name: The boundary's key in the model.
        data: :func:`nonlocal_face_data`, or several concatenated face-wise
            (a multi-patch boundary, rows in one numbering).
        dim: The space dimension (the diagonal term is 2D only).

    Returns:
        The operator.
    """
    weights, points = (
        scimba.xp.asarray(data["weights"]),
        scimba.xp.asarray(data["points"]),
    )
    laplacian = _kernel_laplacian(
        condition, points.reshape(-1, points.shape[-1]), weights.reshape(-1)
    )
    diagonal = None
    if dim == 2 and _has_diagonal(condition):
        diagonal = _diagonal_weights(condition, points, weights)
    return NonlocalBoundaryOperator(
        name,
        data["rows"],
        scimba.xp.asarray(data["trace"]),
        laplacian,
        scimba.xp.asarray(data["tangent"]) if diagonal is not None else None,
        diagonal,
    )


def build_nonlocal_operators(scheme: Any) -> tuple[NonlocalBoundaryOperator, ...]:
    """One :class:`NonlocalBoundaryOperator` per nonlocal condition of the model.

    Args:
        scheme: A CG-FEM scheme under construction (``pde`` and ``variables``
            set).

    Returns:
        The operators, in the model's order; empty when there is none.

    Raises:
        NotImplementedError: For a vector-element or post-processed space.
    """
    variables = scheme.variables
    operators = []
    for name, condition in scheme.pde.boundary_conditions.items():
        if not isinstance(condition, NonlocalBoundaryWeakForm):
            continue
        if getattr(variables.trial_basis, "dof_layout", None) is not None or (
            variables.post_processing is not None
        ):
            raise NotImplementedError(
                f"{type(condition).__name__} on {name!r}: a nonlocal boundary "
                "term is assembled on nodal Lagrange-type spaces without "
                "post-processing only."
            )
        data = nonlocal_face_data(variables, name)
        operators.append(
            nonlocal_operator(condition, name, data, int(variables.mesh.dim))
        )
    return tuple(operators)
