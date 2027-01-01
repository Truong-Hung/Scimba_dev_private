r"""phiFEM Poisson-Dirichlet on every cell, weighted, so a batch can be traced.

``K = sum_cells weight_cell * K_local``: a hard 0/1 mask gives the volume terms
of :class:`~.phifem_scheme.PhiFEMscheme`, a smooth weight makes the level set
learnable.
"""

from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.meshes import levelset_masks as masks
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def assemble_volume(
    variables: VariablesFE,
    phi: Callable,
    source: Callable,
    weights: NDARRAY_TYPE,
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    r"""The volume terms of phiFEM, weighted rather than selected.

    ``int grad(phi w) . grad(phi v)`` and ``int f phi v``; the sum over cells
    carries the weight.

    Args:
        variables: the FE space on the background mesh,
        phi: the level set, negative inside,
        source: the right-hand side ``f``,
        weights: ``(n_cells,)``, how much each cell counts.

    Returns:
        ``(K, b)`` of shapes ``(n_nodes, n_nodes)`` and ``(n_nodes,)``.
    """
    mesh = variables.mesh
    connectivity = scimba.xp.asarray(variables.connectivity)
    n_cells, n_nodes = mesh.n_cells_total, variables.n_nodes_total
    n_basis, dim = variables.trial_basis.nb_basis, mesh.dim

    cells = scimba.xp.arange(n_cells)
    quad_weights, quad_points = scimba.vmap(mesh._local_weights_points)(cells)
    n_quad = quad_weights.shape[1]
    flat = quad_points.reshape(-1, dim)

    def basis_values(cell, x):
        return variables.trial_basis(cell, x[None, :])[0, :, 0]

    def basis_and_gradient(cell, x):
        return basis_values(cell, x), scimba.jacfwd(basis_values, argnums=1)(cell, x)

    basis, gradient = scimba.vmap(basis_and_gradient)(
        scimba.xp.repeat(cells, n_quad), flat
    )
    basis = basis.reshape(n_cells, n_quad, n_basis)
    gradient = gradient.reshape(n_cells, n_quad, n_basis, dim)
    phi_q = scimba.vmap(phi)(flat).reshape(n_cells, n_quad)
    dphi_q = scimba.vmap(scimba.grad(phi))(flat).reshape(n_cells, n_quad, dim)
    f_q = scimba.vmap(source)(flat).reshape(n_cells, n_quad)

    def local(w_q, b_v, db_v, f_v, p_v, dp_v):
        # grad(phi * psi_j) = phi grad psi_j + psi_j grad phi
        grad_phi_psi = p_v[:, None, None] * db_v + b_v[:, :, None] * dp_v[:, None, :]
        stiffness = scimba.xp.einsum("q,qid,qjd->ij", w_q, grad_phi_psi, grad_phi_psi)
        load = scimba.xp.einsum("q,q,qi->i", w_q, f_v, p_v[:, None] * b_v)
        return stiffness, load

    stiffness, load = scimba.vmap(local)(
        quad_weights, basis, gradient, f_q, phi_q, dphi_q
    )
    # The weight scales the local blocks, once.
    stiffness = stiffness * weights[:, None, None]
    load = load * weights[:, None]

    rows = scimba.xp.broadcast_to(
        connectivity[:, :, None], (n_cells, n_basis, n_basis)
    ).ravel()
    cols = scimba.xp.broadcast_to(
        connectivity[:, None, :], (n_cells, n_basis, n_basis)
    ).ravel()
    matrix = scimba.at(scimba.xp.zeros((n_nodes, n_nodes)))[rows, cols].add(
        stiffness.ravel()
    )
    vector = scimba.at(scimba.xp.zeros(n_nodes))[connectivity.ravel()].add(load.ravel())
    return matrix, vector


def constrain_inactive(
    matrix: NDARRAY_TYPE, vector: NDARRAY_TYPE, dof_weights: NDARRAY_TYPE
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """Pin the DOFs no active cell touches, without indexing them.

    Args:
        matrix: the assembled matrix,
        vector: the assembled right-hand side,
        dof_weights: ``(n_nodes,)``, how much each DOF is touched.

    Returns:
        the constrained ``(K, b)``.
    """
    active = (dof_weights > 0.0).astype(matrix.dtype)
    kept = matrix * active[:, None] * active[None, :]
    return kept + scimba.xp.diag(1.0 - active), vector * active


def solve_phifem(
    variables: VariablesFE,
    phi: Callable,
    source: Callable,
    weights: NDARRAY_TYPE | None = None,
    smooth_epsilon: float | None = None,
) -> NDARRAY_TYPE:
    r"""Solve ``-Delta u = f`` with ``u = 0`` on ``{phi = 0}``, in one traced program.

    Volume terms only: no boundary-face terms and no ghost penalty.

    Args:
        variables: the FE space on the background mesh,
        phi: the level set,
        source: the right-hand side,
        weights: per-cell weights; ``None`` computes the hard mask from ``phi``,
        smooth_epsilon: when given, use the smooth (differentiable) weight of
            that width instead of the hard mask.

    Returns:
        ``(n_nodes, 1)``: the coefficients ``w`` of ``u = phi * w``.
    """
    if weights is None:
        vertices = masks.cell_vertices(variables.mesh)
        weights = (
            masks.active_mask(masks.cell_tags(phi, vertices))
            if smooth_epsilon is None
            else masks.smooth_active_weight(phi, vertices, smooth_epsilon)
        )

    matrix, vector = assemble_volume(variables, phi, source, weights)
    dof_weights = masks.active_dof_mask(
        scimba.xp.asarray(variables.connectivity), weights, variables.n_nodes_total
    )
    matrix, vector = constrain_inactive(matrix, vector, dof_weights)
    return scimba.xp.linalg.solve(matrix, vector)[:, None]


def evaluate(
    variables: VariablesFE, phi: Callable, dofs: NDARRAY_TYPE, point: NDARRAY_TYPE
) -> NDARRAY_TYPE:
    """The phiFEM solution ``u = phi * w`` at one point.

    Args:
        variables: the FE space,
        phi: the level set,
        dofs: what :func:`solve_phifem` returned,
        point: where to evaluate.

    Returns:
        ``(1,)``.
    """
    w = type(variables)._classical_local_evaluate_pure(variables, dofs, point)
    return phi(point) * w


def batched_solver(variables: VariablesFE, source: Callable, **kwargs: Any):
    """A solver over a batch of level sets, compiled once.

    Args:
        variables: the FE space,
        source: the right-hand side,
        **kwargs: passed to :func:`solve_phifem` (``smooth_epsilon``...).

    Returns:
        ``level_sets -> (batch, n_nodes, 1)``, for a batched pytree of level
        sets with ``scimba.xp`` leaves.
    """

    def one(level_set):
        return solve_phifem(variables, level_set, source, **kwargs)

    return scimba.jit(scimba.vmap(one))


__all__ = [
    "assemble_volume",
    "constrain_inactive",
    "solve_phifem",
    "evaluate",
    "batched_solver",
]
