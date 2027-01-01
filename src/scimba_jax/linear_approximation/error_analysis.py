"""Error analysis for elliptic DG and FEM schemes.

L2, H1 semi-norm, and L-infinity errors of a solved scheme against an exact
solution, the error of a directional derivative over a weighted region, and a
convergence plot.
"""

import functools
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cell_family import (
    cell_basis,
    cell_family,
    cell_points,
    piola,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    stored_volume_geometry,
    unit_cell_quad_points,
)

# ── Fields at the quadrature points ─────────────────────────────────────────


def _known_preimages(variables: Any):
    """The unit-cell quadrature points, if the field is read from them."""
    if getattr(variables, "post_processing", None) is not None:
        return None
    if getattr(variables.trial_basis, "local_basis_by_logical", None) is None:
        return None
    return unit_cell_quad_points(variables.mesh)


def _cells_of(mesh: Any) -> scimba.xp.ndarray:
    """Cell indices; an unstructured mesh has no `cells_idx` (cells 0..n-1)."""
    cells = getattr(mesh, "cells_idx", None)
    if cells is None:
        cells = scimba.xp.arange(mesh.n_cells_total)
    return cells


def _local_field_at_preimages(
    variables: Any, x_hat: scimba.xp.ndarray, derivative: bool
) -> Callable:
    """``(cell, x_pts) -> u_h or grad u_h`` at the points of a cell, from ``x_hat``."""
    mesh = variables.mesh
    basis = variables.trial_basis

    def local(idx, x_pts):
        theta = variables.local_dofs(idx)  # (nb_basis, out_dim)
        geom = stored_volume_geometry(mesh, idx)

        def field(x, xh, g):
            b = basis_values(basis, idx, x, xh, g)  # (1, nb_basis, out_dim)
            if theta.ndim == 1:  # a vector element: one signed scalar per function
                return scimba.xp.einsum("i,qiv->qv", theta, b)[0]
            return scimba.xp.einsum("iv,qiv->qv", theta, b)[0]

        read = scimba.jacobian(field) if derivative else field
        if geom is None:
            return scimba.vmap(lambda x, xh: read(x, xh, None))(x_pts, x_hat)
        return scimba.vmap(read)(x_pts, x_hat, geom)

    return local


def _u_h_quad(assembler: Any, x_all: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Values of u_h at the mesh's quadrature points."""
    variables = assembler.variables
    x_hat = _known_preimages(variables)
    if x_hat is None:
        return variables.evaluate_quad(x_all)
    local = _local_field_at_preimages(variables, x_hat, derivative=False)
    return scimba.vmap(local)(_cells_of(variables.mesh), x_all)


# ── L2 error ──────────────────────────────────────────────────────────────────


@functools.partial(scimba.jit, static_argnums=(1, 2))
def _quad_squares_jit(assembler, u_exact_fn: Callable, derivative: bool):
    """``(||e||^2, ||u||^2)`` at the quadrature points, of ``u`` or its gradient."""
    mesh = assembler.variables.mesh
    w_all, x_all = mesh.evaluate_mesh_weights_points()
    if derivative:
        u_h_all = _grad_u_h_quad(assembler, x_all)
        u_ex = scimba.vmap(scimba.vmap(scimba.jacobian(u_exact_fn)))(x_all)
        w_all = w_all[:, :, None, None]
    else:
        u_h_all = _u_h_quad(assembler, x_all)
        u_ex = scimba.vmap(scimba.vmap(u_exact_fn))(x_all)
        w_all = w_all[:, :, None]
    u_ex_all = u_ex.reshape(u_h_all.shape)
    err2 = scimba.xp.sum(w_all * (u_h_all - u_ex_all) ** 2)
    return err2, scimba.xp.sum(w_all * u_ex_all**2)


def _squares(assembler: Any, u_exact_fn: Callable, derivative: bool) -> tuple:
    """``(||e||^2, ||u||^2)`` of the L2 (or, ``derivative``, H1 semi-) norm."""
    if hasattr(assembler, "group_members"):
        spaces = [s.variables for s in assembler.schemes]
        family = cell_family(spaces)
        # a Piola family's gradient needs the map's second derivatives: its H1
        # seminorm takes the per-patch path
        if family is not None and not (derivative and piola(family.key) is not None):
            quad = spaces[0].mesh.ref_quad
            x, jac = cell_points(spaces, scimba.to_numpy(quad.volumic_points))
            theta = scimba.xp.concatenate([v.dofsl for v in spaces])
            theta = theta[scimba.xp.asarray(family.dofs)]
            if family.signs is not None:  # a vector element: signed, one field
                theta = theta * scimba.xp.asarray(family.signs)[..., None]
            return _family_squares_jit(
                family.key,
                u_exact_fn,
                derivative,
                scimba.xp.asarray(family.params),
                theta,
                scimba.xp.asarray(x),
                scimba.xp.asarray(jac),
                quad.volumic_points,
                quad.volumic_weights,
                family.signs is not None,
            )
        parts = [_squares(s, u_exact_fn, derivative) for s in assembler.schemes]
        return sum(e for e, _ in parts), sum(n for _, n in parts)
    return _quad_squares_jit(assembler, u_exact_fn, derivative)


@functools.partial(scimba.jit, static_argnums=(0, 1, 2, 9))
def _family_squares_jit(
    key, u_exact_fn, derivative, params, theta, x, jac, y, w, vector=False
):
    """The squares of ``_squares`` over every cell of one family (one program)."""
    xp = scimba.xp

    def at(bp, th, xq, jq, yq, wq):
        weight = xp.abs(xp.linalg.det(jq)) * wq
        if derivative:
            grad_y = scimba.jacfwd(lambda z: cell_basis(key, bp, z))(yq)
            value = xp.einsum("iv,ivd->vd", th, grad_y) @ xp.linalg.inv(jq)
            exact = scimba.jacobian(u_exact_fn)(xq).reshape(value.shape)
        elif vector:
            value = xp.einsum("if,iv->fv", th, cell_basis(key, bp, yq, jq)).reshape(-1)
            exact = u_exact_fn(xq).reshape(value.shape)
        else:
            value = xp.einsum("iv,iv->v", th, cell_basis(key, bp, yq, jq))
            exact = u_exact_fn(xq).reshape(value.shape)
        return weight * xp.sum((value - exact) ** 2), weight * xp.sum(exact**2)

    def per_cell(bp, th, xc, jc):
        e, n = scimba.vmap(lambda *a: at(bp, th, *a))(xc, jc, y, w)
        return xp.sum(e), xp.sum(n)

    e, n = scimba.vmap(per_cell)(params, theta, x, jac)
    return xp.sum(e), xp.sum(n)


def _norm_from(squares: tuple, relative: bool):
    err2, norm2 = squares
    return scimba.xp.sqrt(err2 / norm2 if relative else err2)


def l2_error(
    assembler: EllipticDGscheme | EllipticFEscheme,
    u_exact_fn: Callable,
    relative: bool = False,
):
    """L2 error ||u_h - u_exact||_L2.

    Args:
        assembler: A solved assembler (DG or FEM scheme), or a
            solved block-structured container (all its patches).
        u_exact_fn: Exact solution ``x -> u(x)``.
        relative: If True, compute the relative error instead of absolute.

    Returns:
        The L2 error (float).
    """
    return _norm_from(_squares(assembler, u_exact_fn, False), relative)


# ── H1 seminorm error ───────────────────────────────────────────────────────


def _grad_u_h_quad(assembler: Any, x_all: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Gradient of u_h at the mesh's quadrature points."""
    variables = assembler.variables
    x_hat = _known_preimages(variables)
    if x_hat is not None:
        local = _local_field_at_preimages(variables, x_hat, derivative=True)
        return scimba.vmap(local)(_cells_of(variables.mesh), x_all)

    def local_grad(idx, x_pts):
        db = variables.trial_basis.derivative(
            idx, x_pts
        )  # (n_gauss, nb_basis, out_dim, dim)
        theta = variables.local_dofs(idx)  # (nb_basis, out_dim)
        return scimba.xp.einsum("iv,qivd->qvd", theta, db)

    return scimba.vmap(local_grad)(_cells_of(variables.mesh), x_all)


def h1_seminorm_error(
    assembler: EllipticDGscheme | EllipticFEscheme,
    u_exact_fn: Callable,
    relative: bool = False,
):
    """H1 semi-norm error ||∇(u_h - u_exact)||_L2.

    Args:
        assembler: A solved assembler (DG or FEM scheme), or a
            solved block-structured container (all its patches).
        u_exact_fn: Exact solution ``x -> u(x)``.
        relative: If True, compute the relative error instead of absolute.

    Returns:
        The H1 semi-norm error (float).
    """
    return _norm_from(_squares(assembler, u_exact_fn, True), relative)


# ── Linf error ───────────────────────────────────────────────────────────


@functools.partial(scimba.jit, static_argnums=(1, 2))
def _linf_error_jit(assembler, u_exact_fn: Callable, relative: bool = False):
    mesh = assembler.variables.mesh
    _, x_all = mesh.evaluate_mesh_weights_points()
    u_h_all = _u_h_quad(assembler, x_all)
    u_ex_all = scimba.vmap(scimba.vmap(u_exact_fn))(x_all).reshape(u_h_all.shape)
    err = scimba.xp.max(scimba.xp.abs(u_h_all - u_ex_all))
    if relative:
        err = err / scimba.xp.max(scimba.xp.abs(u_ex_all))
    return err


def linf_error(
    assembler: EllipticDGscheme | EllipticFEscheme,
    u_exact_fn: Callable,
    relative: bool = False,
):
    """L∞ error max|u_h - u_exact| estimated over all quadrature points.

    Args:
        assembler: A solved assembler (DG or FEM scheme).
        u_exact_fn: Exact solution ``x -> u(x)``.
        relative: If True, compute the relative error instead of absolute.

    Returns:
        The L∞ error (float).
    """
    return _linf_error_jit(assembler, u_exact_fn, relative)


# ── Directional error over a weighted region ─────────────────────────────────


@functools.partial(scimba.jit, static_argnums=(1, 2, 3))
def _directional_error_jit(
    assembler, u_exact_fn: Callable, direction: Any, weight: Any
) -> tuple:
    mesh = assembler.variables.mesh
    w_all, x_all = mesh.evaluate_mesh_weights_points()
    if weight is not None:
        w_all = w_all * scimba.vmap(scimba.vmap(weight))(x_all).reshape(w_all.shape)
    if direction is None:
        u_h = _u_h_quad(assembler, x_all)[..., 0]
        u_ex = scimba.vmap(scimba.vmap(u_exact_fn))(x_all).reshape(u_h.shape)
    else:
        d = scimba.vmap(scimba.vmap(direction))(x_all)  # (cells, q, dim)
        grad_h = _grad_u_h_quad(assembler, x_all)[..., 0, :]
        grad_ex = scimba.vmap(scimba.vmap(scimba.jacobian(u_exact_fn)))(x_all)
        grad_ex = grad_ex.reshape(grad_h.shape)
        u_h = scimba.xp.sum(d * grad_h, axis=-1)
        u_ex = scimba.xp.sum(d * grad_ex, axis=-1)
    # Outside the region (weight 0) nothing is read: a point where the
    # discrete gradient is not finite (a degenerate cell far away) stays out.
    inside = w_all > 0.0
    return (
        scimba.xp.sum(scimba.xp.where(inside, w_all * (u_h - u_ex) ** 2, 0.0)),
        scimba.xp.sum(scimba.xp.where(inside, w_all * u_ex**2, 0.0)),
    )


def directional_error(
    assembler: EllipticDGscheme | EllipticFEscheme,
    u_exact_fn: Callable,
    direction: Callable | None = None,
    weight: Callable | None = None,
    relative: bool = False,
    squared: bool = False,
):
    """``||d . grad(u_h - u_exact)||`` over a region weighted by ``weight``.

    The parallel and perpendicular errors of an anisotropic problem
    (``d`` the unit field direction or its normal), restricted to a region
    (``weight`` a mask). ``direction=None`` gives the weighted L2 error of the
    values. ``squared=True`` returns the two integrals, which sum over the
    patches of a container. Points of weight 0 are left out, values that
    are not finite there included.

    Args:
        assembler: A solved scalar assembler (DG or FEM scheme).
        u_exact_fn: Exact solution ``x -> u(x)`` (``x`` of shape ``(dim,)``,
            a scalar or of shape ``(1,)``).
        direction: ``x -> (dim,)``, or None (the values).
        weight: ``x -> ()``, non-negative, or None (1).
        relative: Divide by the same norm of the exact solution.
        squared: Return ``(error^2, norm^2)`` instead.

    Returns:
        The error (float), or the two squared integrals.
    """
    err2, norm2 = _directional_error_jit(assembler, u_exact_fn, direction, weight)
    if squared:
        return float(err2), float(norm2)
    err = float(np.sqrt(float(err2)))
    return err / float(np.sqrt(float(norm2))) if relative else err


# ── Plotting utilities ───────────────────────────────────────────────────────


def _add_slope_triangles(ax: plt.Axes, hs: list[float], errors: list[float]) -> None:
    """Draw slope triangles between consecutive points on a log-log plot."""
    for i in range(1, len(hs)):
        start = [hs[i], errors[i]]
        end = [hs[i - 1], errors[i - 1]]
        third = [end[0], start[1]]

        tri_x = [end[0], third[0], start[0], end[0]]
        tri_y = [end[1], third[1], start[1], end[1]]
        ax.plot(tri_x, tri_y, "k--", linewidth=0.5)

        slope = (np.log(start[1]) - np.log(end[1])) / (
            np.log(start[0]) - np.log(end[0])
        )
        vert_mid = [(end[0] + third[0]) / 2.0, (end[1] + third[1]) / 2.0]
        ax.text(
            vert_mid[0], vert_mid[1], f"{slope:.2f}", fontsize=9, ha="right", va="top"
        )


def plot_convergence(
    solver: Callable,
    u_exact_fn: Callable,
    n_cells_list: list[int],
    label: str = "",
    ax_l2: plt.Axes | None = None,
    ax_h1: plt.Axes | None = None,
    ax_linf: plt.Axes | None = None,
    relative: bool = False,
    title_sufix: str = "",
) -> tuple[plt.Figure, list[float], list[float], list[float]]:
    """Plot L2, H1 seminorm and Linf convergence curves over a range of mesh sizes.

    Args:
        solver: callable ``n_cells -> assembler`` returning an already-solved scheme.
        u_exact_fn: exact solution ``x -> u(x)``.
        n_cells_list: list of cell counts to sweep.
        label: curve label (e.g. polynomial degree).
        ax_l2: existing Axes for L2 plot (created if None).
        ax_h1: existing Axes for H1 seminorm plot (created if None).
        ax_linf: existing Axes for Linf plot (created if None).
        relative: if True, compute relative errors instead of absolute.
        title_sufix: string to append to plot titles (e.g. flux name).

    Returns:
        Tuple ``(fig, l2_errors, h1_errors, linf_errors)`` where the error lists
        are in the same order as ``n_cells_list``.
    """
    hs = [1.0 / n for n in n_cells_list]
    l2_errors = []
    h1_errors = []
    linf_errors = []

    for n in n_cells_list:
        print(f"  n_cells={n} ...", flush=True)
        assembler = solver(n)
        e2 = l2_error(assembler, u_exact_fn, relative=relative)
        eh1 = h1_seminorm_error(assembler, u_exact_fn, relative=relative)
        einf = linf_error(assembler, u_exact_fn, relative=relative)
        l2_errors.append(e2)
        h1_errors.append(eh1)
        linf_errors.append(einf)
        print(f"  [n={n}] errors: L2={e2:.3e}, H1={eh1:.3e}, Linf={einf:.3e}")

    if len(hs) >= 2:
        log_h = np.log(hs)
        rate_l2 = np.polyfit(log_h, np.log(l2_errors), 1)[0]
        rate_h1 = np.polyfit(log_h, np.log(h1_errors), 1)[0]
        rate_linf = np.polyfit(log_h, np.log(linf_errors), 1)[0]
        print(
            f"  Estimated rates: L2: {rate_l2:.2f}  "
            f"H1: {rate_h1:.2f}, Linf: {rate_linf:.2f}"
        )

    prefix = "Relative " if relative else ""

    if ax_l2 is not None:
        ax_l2.loglog(hs, l2_errors, "o-", label=label or "L2")
        _add_slope_triangles(ax_l2, hs, l2_errors)
        ax_l2.set_xlabel("h")
        ax_l2.set_ylabel(f"{prefix}L2 error")
        ax_l2.set_title(f"{prefix}L2 convergence{title_sufix}")
        ax_l2.legend()
        ax_l2.grid(True, which="both", ls="--", alpha=0.5)

    if ax_h1 is not None:
        ax_h1.loglog(hs, h1_errors, "^-", label=label or "H1")
        _add_slope_triangles(ax_h1, hs, h1_errors)
        ax_h1.set_xlabel("h")
        ax_h1.set_ylabel(f"{prefix}H1 seminorm error")
        ax_h1.set_title(f"{prefix}H1 seminorm convergence{title_sufix}")
        ax_h1.legend()
        ax_h1.grid(True, which="both", ls="--", alpha=0.5)

    if ax_linf is not None:
        ax_linf.loglog(hs, linf_errors, "s-", label=label or "Linf")
        _add_slope_triangles(ax_linf, hs, linf_errors)
        ax_linf.set_xlabel("h")
        ax_linf.set_ylabel(f"{prefix}Linf error")
        ax_linf.set_title(f"{prefix}Linf convergence{title_sufix}")
        ax_linf.legend()
        ax_linf.grid(True, which="both", ls="--", alpha=0.5)

    return l2_errors, h1_errors, linf_errors
