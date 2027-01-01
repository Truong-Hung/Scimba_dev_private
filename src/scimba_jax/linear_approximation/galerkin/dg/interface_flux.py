"""The DG numerical flux across a patch interface.

Same flux, weak form and assembly as an interior face; the two sides come from
two patches (two meshes, schemes and DOF blocks), described by an
:class:`~...meshes.block_structured_mesh.InterfaceTrace`.
"""

from typing import Any

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    _cell_measure,
    _face_length,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_field_model import LazyFields
from scimba_jax.physical_models.abstract_weak_form import (
    CellContext,
    evaluate_in_cell,
)


def interface_flux_rows(
    scheme_left: Any,
    scheme_right: Any,
    dofs_left: scimba.xp.ndarray,
    dofs_right: scimba.xp.ndarray,
    trace: Any,
    flux: Any = None,
    dofsl_is_gathered: bool = False,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """Both sides' contribution of one interface face.

    Args:
        scheme_left: The scheme of the patch owning the left side.
        scheme_right: The scheme of the other patch.
        dofs_left: The left patch's DOF block, or its cell's coefficients if gathered.
        dofs_right: The other patch's, likewise.
        trace: The face from ``BlockStructuredMesh.interface_trace``; normals
            point out of the left patch.
        flux: The numerical flux; ``None`` takes the left scheme's.
        dofsl_is_gathered: If True, the DOFs are the two cells' ``(nb_basis, out_dim)``.

    Returns:
        ``(rows_left, rows_right)``, ``(nb_basis_left, out_dim)`` and
        ``(nb_basis_right, out_dim)``.

    Raises:
        ValueError: If the two patches disagree on the number of unknowns, or if
            either basis cannot be evaluated from unit-cell coordinates.
    """
    # The two sides may have different numbers of shape functions (mixed order).
    n_left, n_right = scheme_left.order, scheme_right.order
    out_dim = scheme_left.out_dim
    if scheme_right.out_dim != out_dim:
        raise ValueError(
            f"the two patches carry {out_dim} and {scheme_right.out_dim} "
            "unknowns. An interface couples one field to itself."
        )
    flux = scheme_left.flux if flux is None else flux

    cell_left, cell_right = trace.cell_left, trace.cell_right
    mesh_left = scheme_left.variables.mesh
    mesh_right = scheme_right.variables.mesh
    cell_context_left = CellContext(cell_left, None, mesh_left)
    cell_context_right = CellContext(cell_right, None, mesh_right)

    # Face length scale, the interior-face rule (`_face_length`).
    h_face = _face_length(
        _cell_measure(mesh_left, cell_left),
        _cell_measure(mesh_right, cell_right),
        trace.weights,
    )

    is_scalar = isinstance(
        scheme_left.local_variables(cell_left, dofs_left), ParamScalarFunction
    )

    # Required: through the mapping inverse, the basis gradient is halved here.
    for side, scheme in (("left", scheme_left), ("right", scheme_right)):
        if (
            getattr(scheme.variables.trial_basis, "local_basis_by_logical", None)
            is None
        ):
            raise ValueError(
                f"the {side} patch's basis has no `local_basis_by_logical`. An "
                "interface sits on the reference boundary of both patches, "
                "where inverting the patch mapping gives a gradient that is "
                "exactly halved by the inverse's clamp -- right value, wrong "
                "derivative. Pass one alongside `local_basis` (see "
                "`local_lagrange_basis_by_logical`)."
            )

    x_hat_left = scimba.xp.asarray(trace.x_hat_left)
    x_hat_right = scimba.xp.asarray(trace.x_hat_right)

    def contributions(coefficients):
        c_left, c_right = coefficients[:n_left], coefficients[n_left:]

        def at_one_point(x, normal, x_hat_left, x_hat_right, g_left=None, g_right=None):
            u_left = scheme_left.local_variables(
                cell_left,
                dofs_left,
                x_hat_left,
                g_left,
                dofsl_is_gathered=dofsl_is_gathered,
            )
            u_right = scheme_right.local_variables(
                cell_right,
                dofs_right,
                x_hat_right,
                g_right,
                dofsl_is_gathered=dofsl_is_gathered,
            )
            v_left = scheme_left.local_test_field(cell_left, c_left, x_hat_left, g_left)
            v_right = scheme_right.local_test_field(
                cell_right, c_right, x_hat_right, g_right
            )

            fields_of = scheme_left.pde.weak_form.get_fields(
                pde_accessor=lambda sp: sp.pde.weak_form
            )
            # The fields are sampled just inside each cell, as the interior-face
            # path does: a coefficient with a jump must be read on its own side.
            offset = 1e-6
            u_left_value = u_left(scheme_left, x)
            u_right_value = u_right(scheme_right, x)
            # Each side in its own cell, on its own patch's mesh: a region
            # coefficient is read from the side's cell.
            fields_left = LazyFields(
                fields_of,
                lambda f: evaluate_in_cell(
                    cell_context_left, f, scheme_left, x - offset * normal, u_left_value
                ),
            )
            fields_right = LazyFields(
                fields_of,
                lambda f: evaluate_in_cell(
                    cell_context_right,
                    f,
                    scheme_right,
                    x + offset * normal,
                    u_right_value,
                ),
            )
            fields_left["h_face"] = h_face
            fields_right["h_face"] = h_face

            derivative = "gradient" if is_scalar else "jacobian"
            grad_u_left = getattr(u_left, derivative)("x")(scheme_left, x)
            grad_u_right = getattr(u_right, derivative)("x")(scheme_right, x)
            grad_v_left = getattr(v_left, derivative)("x")(scheme_left, x)
            grad_v_right = getattr(v_right, derivative)("x")(scheme_right, x)

            return flux(
                (
                    u_left_value,
                    v_left(scheme_left, x),
                    grad_u_left,
                    grad_v_left,
                    normal,
                    fields_left,
                ),
                (
                    u_right_value,
                    v_right(scheme_right, x),
                    grad_u_right,
                    grad_v_right,
                    -normal,
                    fields_right,
                ),
            )

        geom_l = getattr(trace, "geom_left", None)
        geom_r = getattr(trace, "geom_right", None)
        if geom_l is not None and geom_l[0] is not None:
            flux_left, flux_right = scimba.vmap(
                lambda x, n, xl, xr, lc, lj, rc, rj: at_one_point(
                    x, n, xl, xr, (lc, lj), (rc, rj)
                )
            )(
                scimba.xp.asarray(trace.points),
                scimba.xp.asarray(trace.normals),
                x_hat_left,
                x_hat_right,
                scimba.xp.asarray(geom_l[0]),
                scimba.xp.asarray(geom_l[1]),
                scimba.xp.asarray(geom_r[0]),
                scimba.xp.asarray(geom_r[1]),
            )
        else:
            flux_left, flux_right = scimba.vmap(at_one_point)(
                scimba.xp.asarray(trace.points),
                scimba.xp.asarray(trace.normals),
                x_hat_left,
                x_hat_right,
            )
        weights = scimba.xp.asarray(trace.weights)[:, None]
        return scimba.xp.concatenate(
            [
                scimba.xp.sum(flux_left * weights, axis=0),
                scimba.xp.sum(flux_right * weights, axis=0),
            ]
        )

    # The flux is linear in the test function: its rows are this derivative.
    jacobian = scimba.jacfwd(contributions)(scimba.xp.zeros(n_left + n_right))
    # One row per coefficient of a shape function: `out_dim` for a nodal space,
    # one for a vector element (a scalar coefficient times a vector function).
    width = jacobian.shape[0] // 2
    return jacobian[:width, :n_left].T, jacobian[width:, n_left:].T
