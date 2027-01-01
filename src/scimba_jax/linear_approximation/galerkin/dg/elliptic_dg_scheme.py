"""DG scheme on one or several approximation spaces sharing one mesh.

``EllipticDGschemeMonoSpace`` is the one-space case with a single-array API.
The weak form receives one function per space, the flux the whole state at a
face (``flux.for_space(s)`` for equation ``s``); Dirichlet data is a ghost state.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    AbstractFlux,
    PerSpaceFlux,
)
from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
    FastAssembly,
)
from scimba_jax.linear_approximation.galerkin.galerkin import (
    LOCAL_JACOBIAN_MIN_RATIO,
    Galerkin,
    _chunked_map,
    blocks_and_rows,
    check_same_refinement,
    differentiates_pre_computation,
    element_blocks,
    has_pre_computation,
    local_parameter_jacobian,
    refuse_blocks_with_global_derivative,
    resolve_block_chunk,
    with_pre_computation,
)
from scimba_jax.linear_approximation.galerkin.projection import (
    DGPairProjector,
    MultiSpaceProjector,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    unit_cell_quad_points,
)
from scimba_jax.linear_approximation.scheme_api import (
    SpaceList,
    one_array_dispatch,
)
from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_field_model import LazyFields
from scimba_jax.physical_models.abstract_weak_form import (
    AbstractWeakForm,
    CellContext,
    evaluate_in_cell,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Transmissive,
    boundary_faces,
    is_ghost_state_condition,
    make_boundary_scale,
)

# ── Geometry of cells and faces ───────────────────────────────────────────────


def _cell_measure(mesh: Any, cell_idx: Any) -> Any:
    """Measure ``|K|`` of one cell, from its quadrature weights."""
    return scimba.xp.sum(mesh._local_weights_points(cell_idx)[0])


def _cell_size(mesh: Any, cell_idx: Any) -> Any:
    """Characteristic size ``|K|^(1/dim)`` of one cell (artificial viscosity)."""
    return _cell_measure(mesh, cell_idx) ** (1.0 / mesh.dim)


def _face_length(measure_a: Any, measure_b: Any, face_weights: Any) -> Any:
    """Length scale of a face for the interior penalty."""
    area = scimba.xp.sum(face_weights)
    return 2.0 * measure_a * measure_b / (area * (measure_a + measure_b))


def interior_face_geometry(mesh: Any, local_f: Any) -> tuple:
    """What one interior face reads of a mesh, shared by every DG assembly.

    Args:
        mesh: The mesh.
        local_f: The face, by position in ``internal_faces_idx``.

    Returns:
        ``(idxL, idxR, w, x, n, x_hat_left, x_hat_right, geom_left,
        geom_right, xL_field, xR_field)``.
    """
    idf = scimba.xp.asarray(mesh.internal_faces_idx)[local_f]
    if mesh._store_int_nb is not None:
        idxL = scimba.xp.asarray(mesh._store_int_nb[0])[local_f]
        idxR = scimba.xp.asarray(mesh._store_int_nb[1])[local_f]
        w_quad = scimba.xp.asarray(mesh._store_int_face_wts)[local_f]
        x_quad = scimba.xp.asarray(mesh._store_int_face_pts)[local_f]
        n_phys_all = scimba.xp.asarray(mesh._store_int_face_nrm)[local_f]
    else:
        idxL_arr, idxR_arr = mesh._face_fidx_to_neighbors_fidx(scimba.xp.array([idf]))
        idxL, idxR = idxL_arr[0], idxR_arr[0]
        w_quad, x_quad = mesh._local_weights_points_interface(idf)
        n_phys_all = mesh._local_unit_normals_interface(idf)
    needs_hat = unit_cell_quad_points(mesh) is not None
    x_hat_left = mesh.face_unit_cell_points(idf, "left") if needs_hat else None
    x_hat_right = mesh.face_unit_cell_points(idf, "right") if needs_hat else None
    # Both sides differ (one point, two unit-cell coordinates); indexed by local_f.
    geom_left = geom_right = None
    if needs_hat and mesh._store_face_exp_centre is not None:
        geom_left = (
            mesh._store_face_exp_centre[local_f, 0],
            mesh._store_face_exp_jac[local_f, 0],
        )
        geom_right = (
            mesh._store_face_exp_centre[local_f, 1],
            mesh._store_face_exp_jac[local_f, 1],
        )
    # Push x by eps into each cell so a field A(x, u) knows its side.
    eps = 1e-6
    xL_field = x_quad - eps * n_phys_all
    xR_field = x_quad + eps * n_phys_all
    return (
        idxL,
        idxR,
        w_quad,
        x_quad,
        n_phys_all,
        x_hat_left,
        x_hat_right,
        geom_left,
        geom_right,
        xL_field,
        xR_field,
    )


def _flux_pair(
    flux: AbstractFlux,
    scheme: Any,
    mesh: Any,
    cell_measures: Any,
    face_weights: Any,
    idxA: Any,  # noqa: N803
    idxB: Any,  # noqa: N803
    pde_fields: Any,
    side_a: Any,
    side_b: Any,
    nA: Any,  # noqa: N803
) -> Any:
    """The numerical flux of one face, from the two sides' values."""
    uA, vA, graduA, gradvA, xAf = side_a
    uB, vB, graduB, gradvB, xBf = side_b
    # Each side's fields in its own cell (RegionValue is discontinuous).
    cellA, cellB = CellContext(idxA, None, mesh), CellContext(idxB, None, mesh)
    fieldsA = LazyFields(
        pde_fields, lambda f: evaluate_in_cell(cellA, f, scheme, xAf, uA)
    )
    fieldsB = LazyFields(
        pde_fields, lambda f: evaluate_in_cell(cellB, f, scheme, xBf, uB)
    )
    h_face = (
        _face_length(_cell_measure(mesh, idxA), _cell_measure(mesh, idxB), face_weights)
        if cell_measures is None
        else _face_length(cell_measures[idxA], cell_measures[idxB], face_weights)
    )
    fieldsA["h_face"] = h_face
    fieldsB["h_face"] = h_face
    return flux(
        (uA, vA, graduA, gradvA, nA, fieldsA),
        (uB, vB, graduB, gradvB, -nA, fieldsB),
    )


def _dirichlet_value_fn(model: Any) -> Any:
    """DG's policy for imposing Dirichlet data: a ghost state in the flux."""
    conditions = model.dirichlet_conditions()
    if not conditions:
        return None
    if len(conditions) > 1:
        raise ValueError(
            f"DG handles a single Dirichlet condition for now, got {len(conditions)}"
        )
    return conditions[0].value


class _CellDofs:
    """``dofsl`` as a DG cell or face term reads it, from the cells' own blocks.

    Answers ``dofsl[cell]`` from one or two cells' coefficients, so a term
    differentiates to its element block.

    Args:
        cells: The one or two cell indices the term reads.
        thetas: Their coefficients, one ``(nb_basis, out_dim)`` block each.
    """

    __slots__ = ("cells", "thetas")

    def __init__(self, cells: tuple, thetas: tuple):
        self.cells = tuple(cells)
        self.thetas = tuple(thetas)

    def __getitem__(self, idx: Any) -> scimba.xp.ndarray:
        # Traced index: select, never branch (a face's two cells are distinct).
        out = self.thetas[0]
        for cell, theta in zip(self.cells[1:], self.thetas[1:]):
            out = scimba.xp.where(idx == cell, theta, out)
        return out


def boundary_batches(scheme_pytree: Any, eq_idx: int = 0) -> list:
    """An equation's boundary conditions, grouped by ``treedef``, with their faces.

    Sides of the same ``treedef`` share one batch; each face keeps its own
    ``boundary_scale``.

    Args:
        scheme_pytree: The scheme.
        eq_idx: The equation.

    Returns:
        ``(bc, key, faces, rows, scale, ghost)`` per batch: scale per face,
        ghost masks for a multi-space Dirichlet batch, else ``None``.
    """
    sp = scheme_pytree
    space_s = sp.equation_spaces[eq_idx]
    if sp.equation_spaces.index(space_s) != eq_idx:
        return []
    mesh = sp.variables_list[space_s].mesh
    scale = sp.boundary_scale
    buckets: dict = {}
    # Sorted by key: a pytree round trip (any jit argument) rebuilds the dict
    # in sorted key order, and the pointwise groups index these batches.
    conditions = sorted(sp.pde.boundary_conditions.items(), key=lambda kv: str(kv[0]))
    for key, bc in conditions:
        for space, side in sp._resolve_key(key):
            if space != space_s:
                continue
            faces = np.asarray(boundary_faces(mesh, side))
            treedef = scimba.tree_util.tree_structure(bc)
            buckets.setdefault(treedef, []).append((key, bc, faces))

    batches = []
    for members in buckets.values():
        key, bc, _ = members[0]
        faces_np = np.concatenate([f for _, _, f in members])
        faces = scimba.xp.asarray(faces_np)
        # Dynamic 0/1 looked up by name (BoundaryScale), keeps one signature.
        per_face = scimba.xp.concatenate(
            [scimba.xp.full((f.shape[0],), scale[k]) for k, _, f in members]
        )
        idxL, idxR = mesh._face_fidx_to_neighbors_fidx(faces)
        rows = scimba.xp.where(idxL < 0, idxR, idxL)
        ghost = (
            sp._ghost_masks(space_s, faces_np)
            if isinstance(bc, Dirichlet) and sp.n_spaces > 1
            else None
        )
        batches.append((bc, key, faces, rows, per_face, ghost))
    return batches


# ── Trace tables of the interior faces, and the faces read by jets ───────────


def _side_tables(scheme: Any, idx: Any, x: Any, xh: Any, geom: Any) -> tuple:
    """Every space's trace table ``(n_q, 1 + dim, k)`` in cell ``idx`` at ``x``."""

    def table(basis):
        def at(point, x_hat, centre, jac):
            g = None if centre is None else (centre, jac)

            def basis_at(where):
                b = basis_values(basis, idx, where, x_hat, g)
                return b, b

            gradient, b = scimba.jacfwd(basis_at, has_aux=True)(point)
            # (1 + dim, k): value, then gradient, of component 0.
            return scimba.xp.concatenate([b[0, :, 0][None], gradient[0, :, 0, :].T])

        if xh is None:
            return scimba.vmap(lambda p: at(p, None, None, None))(x)
        if geom is None:
            return scimba.vmap(lambda p, h: at(p, h, None, None))(x, xh)
        return scimba.vmap(at)(x, xh, geom[0], geom[1])

    return tuple(table(v.trial_basis) for v in scheme.variables_list)


def _interior_face_tables(scheme: Any, eq_idx: int, local_f: Any) -> tuple:
    """One interior face of an equation: its geometry and both sides' trace tables."""
    mesh = scheme.variables_list[scheme.equation_spaces[eq_idx]].mesh
    (
        idx_l,
        idx_r,
        w,
        x,
        n,
        xh_l,
        xh_r,
        geom_l,
        geom_r,
        x_l,
        x_r,
    ) = interior_face_geometry(mesh, local_f)
    return (
        idx_l,
        idx_r,
        w,
        n,
        x_l,
        x_r,
        _side_tables(scheme, idx_l, x, xh_l, geom_l),
        _side_tables(scheme, idx_r, x, xh_r, geom_r),
    )


def _face_tables(scheme: Any) -> tuple:
    """Per equation: its interior faces' geometry and every space's traces, once."""
    out = []
    for eq_idx in range(scheme.n_equations):
        mesh = scheme.variables_list[scheme.equation_spaces[eq_idx]].mesh
        n_faces = int(mesh.internal_faces_idx.shape[0])
        out.append(
            scimba.vmap(lambda f, _eq=eq_idx: _interior_face_tables(scheme, _eq, f))(
                scimba.xp.arange(n_faces)
            )
        )
    return tuple(out)


# Module level, so that its identity is stable across constructions.
_jitted_face_tables = scimba.jit(_face_tables)


def _fast_faces_or_general(scheme_pytree: Any, fast: Any, general: Any) -> Any:
    """The interior faces by jets when their tables exist, generally otherwise."""
    if not FastAssembly._fast_ready(scheme_pytree):
        return general()
    if getattr(scheme_pytree, "_face_refs", None) is None:
        return general()
    return fast()


def jet_side_values(scheme_pytree: Any, eq_idx: int, u_jets: Any, v_jet: Any) -> tuple:
    """``(u, v, grad u, grad v)`` on one side of a face from jets, as a flux reads them.

    Args:
        scheme_pytree: The scheme (one scalar basis per space).
        eq_idx: The equation (its space carries the test jet).
        u_jets: ``(n_spaces, 1 + dim)``, every space's value and gradient.
        v_jet: ``(1 + dim,)``, the test function's value and gradient.

    Returns:
        What ``_side_values`` returns: one space's own trace, or the
        concatenated state with the test on the equation's component.
    """
    sp = scheme_pytree
    dim = v_jet.shape[0] - 1
    if sp.n_spaces == 1:
        # One space: its own trace, as the flux has always received it.
        u = u_jets[0]
        return (u[:1], v_jet[:1], u[1:], v_jet[1:])
    # The concatenated state: one component per space (scalar bases).
    offset = sp.component_offsets[sp.equation_spaces[eq_idx]]
    total = sp.total_out_dim
    v_val = scimba.at(scimba.xp.zeros(total, v_jet.dtype))[offset].set(v_jet[0])
    grad_v = scimba.at(scimba.xp.zeros((total, dim), v_jet.dtype))[offset].set(
        v_jet[1:]
    )
    return (u_jets[:, 0], v_val, u_jets[:, 1:], grad_v)


def _face_point_program(scheme_pytree: Any, eq_idx: int, measures: Any) -> Any:
    """The flux of an interior face at one point, read by jets."""
    sp = scheme_pytree
    space_s = sp.equation_spaces[eq_idx]
    mesh = sp.variables_list[space_s].mesh
    flux_s = sp.flux.for_space(space_s)
    offset = sp.component_offsets[space_s]
    pde_fields = sp.pde.weak_form.get_fields(pde_accessor=lambda s: s.pde.weak_form)

    def side(u_jets, v_jet, x_field):
        return (*jet_side_values(sp, eq_idx, u_jets, v_jet), x_field)

    def flux(ia, ib, w_face, ua, ub, va, vb, xa, xb, na):
        fa, fb = _flux_pair(
            flux_s,
            sp,
            mesh,
            measures,
            w_face,
            ia,
            ib,
            pde_fields,
            side(ua, va, xa),
            side(ub, vb, xb),
            na,
        )
        return scimba.xp.atleast_1d(fa)[offset], scimba.xp.atleast_1d(fb)[offset]

    def coefficients(ia, ib, w_face, u, xa, xb, na):
        # N: each side's flux is linear in that side's test jet. `u` stacks
        # the two sides' trial jets, (2, n_spaces, 1 + dim).
        zero = scimba.xp.zeros(u.shape[-1], u.dtype)
        n_a = scimba.grad(
            lambda va: flux(ia, ib, w_face, u[0], u[1], va, zero, xa, xb, na)[0]
        )(zero)
        n_b = scimba.grad(
            lambda vb: flux(ia, ib, w_face, u[0], u[1], zero, vb, xa, xb, na)[1]
        )(zero)
        return scimba.xp.stack([n_a, n_b])

    return coefficients


def _face_side_jets(tables: tuple, dofsl_list: list, cells: Any) -> Any:
    """``(n_faces, n_q, n_spaces, 1 + dim)``: every space's trial jet on one side."""
    return scimba.xp.stack(
        [
            scimba.xp.einsum("fqai,fi->fqa", table, d[cells, :, 0])
            for table, d in zip(tables, dofsl_list)
        ],
        axis=2,
    )


def _face_rows(w: Any, coeffs: Any, t_l: tuple, t_r: tuple, space_s: int) -> tuple:
    """Both sides' rows ``(n_faces, k, 1)`` of the test space from the coefficients."""
    flux_l = scimba.xp.einsum("fq,fqa,fqai->fi", w, coeffs[:, :, 0], t_l[space_s])
    flux_r = scimba.xp.einsum("fq,fqa,fqai->fi", w, coeffs[:, :, 1], t_r[space_s])
    return flux_l[:, :, None], flux_r[:, :, None]


def _face_blocks(
    w: Any, d: Any, t_l: tuple, t_r: tuple, space_s: int, n_spaces: int
) -> tuple:
    """The face blocks against both cells from the tangents ``d``."""
    # The four side pairs of one trial space at once, as broadcast products.
    weighted = (
        scimba.xp.stack([t_l[space_s], t_r[space_s]], axis=2)
        * w[:, :, None, None, None]
    )

    def side_blocks(t):
        trial = scimba.xp.stack([t_l[t], t_r[t]], axis=2)  # (f, q, side', b, j)
        # (f, q, side, a, side', j)
        dt = (d[:, :, :, :, :, t, :, None] * trial[:, :, None, None]).sum(-2)
        # (f, side, side', i, j)
        both = (weighted[:, :, :, :, None, :, None] * dt[:, :, :, :, :, None, :]).sum(
            (1, 3)
        )
        return both[..., :, None, :, None]

    per_space = [side_blocks(t) for t in range(n_spaces)]
    from_left = tuple(b[:, 0, 0] for b in per_space) + tuple(
        b[:, 0, 1] for b in per_space
    )
    from_right = tuple(b[:, 1, 0] for b in per_space) + tuple(
        b[:, 1, 1] for b in per_space
    )
    return from_left, from_right


def _fast_face_rows_and_blocks(
    scheme_pytree: Any, dofsl_list: list, eq_idx: int, measures: Any, blocks: bool
) -> tuple:
    """Interior faces of one equation from trace tables, the flux read by jets."""
    sp = scheme_pytree
    space_s = sp.equation_spaces[eq_idx]
    idx_l, idx_r, w, n, x_l, x_r, t_l, t_r = sp._face_refs[eq_idx]
    coefficients = _face_point_program(sp, eq_idx, measures)
    u = scimba.xp.stack(
        [
            _face_side_jets(t_l, dofsl_list, idx_l),
            _face_side_jets(t_r, dofsl_list, idx_r),
        ],
        axis=2,
    )

    def per_face(ia, ib, w_face, u_f, xa_f, xb_f, na_f):
        def at(u_q, xa, xb, na):
            def coeffs(u_jets):
                return coefficients(ia, ib, w_face, u_jets, xa, xb, na)

            if not blocks:
                return coeffs(u_q)
            # D: the coefficients' tangent with respect to both sides' jets,
            # (2, 1 + dim, 2, n_spaces, 1 + dim).
            return coeffs(u_q), scimba.jacfwd(coeffs)(u_q)

        return scimba.vmap(at)(u_f, xa_f, xb_f, na_f)

    out = scimba.vmap(per_face)(idx_l, idx_r, w, u, x_l, x_r, n)
    coeffs, d = out if blocks else (out, None)
    flux_l, flux_r = _face_rows(w, coeffs, t_l, t_r, space_s)
    if not blocks:
        return flux_l, flux_r
    from_left, from_right = _face_blocks(w, d, t_l, t_r, space_s, sp.n_spaces)
    return from_left, from_right, flux_l, flux_r


def _cell_map(fn: Any, xs: Any) -> Any:
    """``vmap`` over cells or faces."""
    if isinstance(xs, tuple):
        return scimba.vmap(fn)(*xs)
    return scimba.vmap(fn)(xs)


def _interior_face_blocks(
    sp: Any, dofsl_list: list, eq_idx: int, measures: Any, face_chunk: Any
) -> tuple:
    """Every interior face's flux rows and their blocks against both cells."""
    cls = EllipticDGscheme
    n_spaces = sp.n_spaces
    mesh = sp.variables_list[sp.equation_spaces[eq_idx]].mesh
    if mesh._store_int_nb is not None:
        nb_l, nb_r = (np.asarray(t) for t in mesh._store_int_nb)
    else:
        nb_l, nb_r = mesh.face_neighbors_numpy(mesh.internal_faces_idx)
    n_int = mesh.internal_faces_idx.shape[0]
    if not n_int:
        return nb_l, nb_r, None
    idx_l, idx_r = scimba.xp.asarray(nb_l), scimba.xp.asarray(nb_r)

    def face_block(face):
        cell_l, cell_r = idx_l[face], idx_r[face]
        thetas = tuple(d[cell_l] for d in dofsl_list) + tuple(
            d[cell_r] for d in dofsl_list
        )

        def rows(*th):
            views = [
                _CellDofs((cell_l, cell_r), (th[t], th[n_spaces + t]))
                for t in range(n_spaces)
            ]
            return cls._assembly_local_interior_flux_face_pure(
                sp, views, eq_idx, face, measures
            )

        (from_left, from_right), (flux_l, flux_r) = blocks_and_rows(rows, *thetas)
        return from_left, from_right, flux_l, flux_r

    faces = _fast_faces_or_general(
        sp,
        lambda: _fast_face_rows_and_blocks(
            sp, dofsl_list, eq_idx, measures, blocks=True
        ),
        lambda: _chunked_map(face_block, scimba.xp.arange(n_int), face_chunk),
    )
    return nb_l, nb_r, faces


class EllipticDGscheme(SpaceList, FastAssembly, Galerkin):
    """DG scheme where each variable group lives on its own basis.

    Args:
        pde: The physical model; boundary keys ``"<space>/<side>"`` or ``"<side>"``.
        variables_list: One ``VariablesDG`` per space, all on one refinement.
        flux: The numerical flux (whole state at a face); a list is a ``PerSpaceFlux``.
        equation_spaces: Space whose test basis integrates each equation (default k).
        linearization: ``"blocks"`` (default, stored blocks) or ``"jvp"``.
        assembly: ``"auto"`` (default, fast engine where it applies) or ``"general"``.
        boundary_scale: One factor per boundary condition, or a ``BoundaryScale``
            (looked up by name).
        shared_test_basis: Whether the test basis is the trial basis.
        flux_list: One flux per space, the earlier spelling of ``PerSpaceFlux``.

    Raises:
        ValueError: On a bad ``linearization`` or ``assembly``, no flux, spaces
            on different refinements, a boundary condition on a space without
            exactly one equation, or a Dirichlet datum on only some spaces.
        NotImplementedError: For a post-processing that changes its output or
            reads fields of the weak form.
    """

    _JIT_ASSEMBLY = True

    _MONO_SPACE = (
        "scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme_mono_space",
        "EllipticDGschemeMonoSpace",
    )

    #: What this scheme reads of its mesh's geometry: everything.
    STORAGE_NEEDS = "all"

    #: Cells (or faces) per batch of :meth:`element_matrices` (no cap).
    BLOCK_CHUNK: int = 1 << 30

    #: Jacobian columns per batch (cells times their local DOFs).
    BLOCK_COLUMNS: int = 600_000

    #: Working memory of a batch, at most (:meth:`block_column_bytes`; binds
    #: on wide cells and faces: DG P3 vector, NOTES).
    BLOCK_BYTES: int = 256 << 20

    @staticmethod
    def block_column_bytes(variables: Any, face: bool = False) -> int:
        """Working memory of one Jacobian column of one cell (or face), estimated.

        The local functions of the space, values and gradients of every
        component, at the cell's (both sides of the face's) quadrature points:
        ``n_points nb_basis out_dim (dim + 1)`` reals per side. Measured on a
        face of DG P3 (two components, 8 points): 26 kB per column, 12 kB
        estimated.

        Args:
            variables: The space.
            face: A face (its points, both sides) instead of a cell.

        Returns:
            Bytes, or 0 if the quadrature is not known.
        """
        mesh = getattr(variables, "mesh", None)
        n_points = getattr(getattr(mesh, "ref_quad", None), "n_points", None)
        if n_points is None:
            return 0
        dim = int(getattr(mesh, "dim", 1))
        if face:
            # a tensor rule: the face's points are the cell's to the (d-1)/d
            n_points = 2 * max(1, round(int(n_points) ** ((dim - 1) / dim)))
        nb_basis = int(variables.trial_basis.nb_basis)
        out_dim = int(variables.dofsl.shape[-1])
        return 8 * int(n_points) * nb_basis * out_dim * (dim + 1)

    def __init__(
        self,
        pde: AbstractWeakForm,
        variables_list: list,
        flux: Any = None,
        equation_spaces: list[int] | None = None,
        linearization: str = "blocks",
        assembly: str | None = None,
        boundary_scale: Any = None,
        shared_test_basis: bool = True,
        flux_list: list | None = None,
    ):
        super().__init__(pde)
        self._init_fast(assembly)
        if linearization not in ("jvp", "blocks"):
            raise ValueError(
                f"linearization={linearization!r}: expected 'jvp' or 'blocks' "
                "(see element_matrices)."
            )
        self.linearization = linearization
        if flux is None:
            flux = flux_list
        if flux is None:
            raise ValueError("a DG scheme needs a numerical flux.")
        self.flux = PerSpaceFlux(flux) if isinstance(flux, (list, tuple)) else flux
        if not isinstance(variables_list, (list, tuple)):
            # One space: the usual case, written without a list.
            variables_list = [variables_list]
        self.variables_list = list(variables_list)
        self.shared_test_basis = shared_test_basis
        for variables in self.variables_list:
            op = getattr(variables, "post_processing", None)
            if op is not None and op.changes_output():
                # The volume terms would be right; the fluxes read Op(u_h) at
                # the faces with the test function's shape.
                raise NotImplementedError(
                    f"{type(op).__name__} declares an output type or size: DG "
                    "fluxes read Op(u_h) with the space's shape; a change of "
                    "representation is supported in CG-FEM only."
                )
            if op is not None and getattr(op, "pde_fields", ()):
                # The volume terms would read them; the faces evaluate Op(u_h)
                # through the variables, which carry no PDE.
                raise NotImplementedError(
                    f"{type(op).__name__} reads {op.pde_fields} from the weak "
                    "form: the DG faces evaluate Op(u_h) without the scheme; "
                    "an operator reading the PDE's fields is CG-FEM only."
                )

        if equation_spaces is None:
            equation_spaces = list(range(self.n_spaces))
        self.equation_spaces = list(equation_spaces)

        # One refinement: each variable is read in the current cell.
        check_same_refinement(self.variables_list)
        # The scheme asks for what it reads; the request is a union.
        for variables in self.variables_list:
            mesh = getattr(variables, "mesh", None)
            if mesh is not None and hasattr(mesh, "request_storage"):
                mesh.request_storage(type(self).STORAGE_NEEDS)
        self.boundary_scale = make_boundary_scale(
            boundary_scale, pde.boundary_conditions
        )

        out_dims = [int(v.dofsl.shape[-1]) for v in self.variables_list]
        offsets = []
        acc = 0
        for d in out_dims:
            offsets.append(acc)
            acc += d
        self.total_out_dim = acc
        self.component_offsets = tuple(offsets)
        self.out_dims = tuple(out_dims)

        self._dof_sizes = tuple(v.ndof_linear for v in self.variables_list)
        self._dof_shapes = tuple(tuple(v.dofsl.shape) for v in self.variables_list)
        cum = 0
        splits = []
        for s in self._dof_sizes[:-1]:
            cum += s
            splits.append(cum)
        self._dof_splits = tuple(splits)

        # Boundary conditions: on spaces with one equation; Dirichlet on all or none.
        covered = set()
        for key in getattr(pde, "boundary_conditions", {}):
            for space, _side in self._resolve_key(key):
                if self.equation_spaces.count(space) != 1:
                    raise ValueError(
                        f"boundary condition {key!r} on space {space}: it goes to "
                        "the one equation that lives on that space; this scheme "
                        f"has {self.equation_spaces.count(space)}."
                    )
                if isinstance(pde.boundary_conditions[key], Dirichlet):
                    covered.add(space)
        if covered and self.n_spaces > 1 and len(covered) != self.n_spaces:
            missing = sorted(set(range(self.n_spaces)) - covered)
            raise ValueError(
                f"spaces {missing} have no Dirichlet datum while others do: the "
                "flux of every equation reads the whole ghost state, so give "
                "each space one (the flux may ignore it), keyed '<space>/<side>'."
            )
        #: Per equation, the interior faces' trace tables, or None.
        self._face_refs = None

    # -- The flux, per space ---------------------------------------------------

    @property
    def flux_list(self) -> list:
        """One flux per space: the earlier spelling of ``flux``.

        Returns:
            ``flux.for_space(s)`` for every space.
        """
        return [self.flux.for_space(s) for s in range(self.n_spaces)]

    @flux_list.setter
    def flux_list(self, fluxes: list) -> None:
        self.flux = PerSpaceFlux(fluxes)

    # -- Fast engine -----------------------------------------------------------

    def _faces_fast_eligible(self) -> bool:
        """Whether the interior faces can be read by jets."""
        return getattr(self, "shared_test_basis", True) and all(
            v.post_processing is None
            and v.trial_basis is v.test_basis
            and v.trial_basis.basis_type == "scalar"
            and int(v.dofsl.shape[-1]) == 1
            for v in self.variables_list
        )

    def _prepare_extra(self, concrete: Any) -> None:
        """The interior faces' trace tables, once, for fixed bases."""
        modes = [m for plan in self._fast_plan for m in plan.modes]
        if (
            self._faces_fast_eligible()
            and all(m in ("ref", "cell") for m in modes)
            and all(
                int(v.mesh.internal_faces_idx.shape[0]) > 0 for v in self.variables_list
            )
        ):
            self._face_refs = _jitted_face_tables(concrete)

    # -- Derived, not stored -----------------------------------------------------

    def _shared_basis(self) -> bool:
        """Whether a face may evaluate one basis per space for trial and test."""
        return getattr(self, "shared_test_basis", True) and all(
            v.trial_basis.basis_type == "scalar"
            and v.post_processing is None
            and v.trial_basis is v.test_basis
            for v in self.variables_list
        )

    # ── DOF concat / split ────────────────────────────────────────────────

    # ── Trial and test functions ──────────────────────────────────────────

    def _expansion(self, s, freeze, cell_idx, dofsl_list, x_hat, geom) -> Any:
        """``(scheme, x) -> u_s(x)`` in a cell."""

        def fn(scheme_pytree, x):
            variables_pytree = scheme_pytree.variables_list[s]
            b = basis_values(variables_pytree.trial_basis, cell_idx, x, x_hat, geom)
            dofs = dofsl_list[s]
            theta = (variables_pytree.dofsl if dofs is None else dofs)[cell_idx]
            if freeze:
                theta = scimba.lax.stop_gradient(theta)
            return scimba.xp.einsum("iv,qiv->qv", theta, b)[0]

        return fn

    def local_test_basis_for_equation(
        self, eq_idx: int, cell_idx: Any, j: Any, x_hat: Any = None, geom: Any = None
    ) -> Any:
        """Test basis ``j`` on a cell, in equation ``eq_idx``'s space.

        Args:
            eq_idx: Equation index.
            cell_idx: Cell index.
            j: Test basis index, or coefficients for ``sum_j c_j phi_j``.
            x_hat: Optional unit-cell point.
            geom: Stored geometry, if any.

        Returns:
            One function per space (zero off the equation's), or the one function.
        """
        if scimba.xp.ndim(j) == 1:
            return self.local_test_field_for_equation(eq_idx, cell_idx, j, x_hat, geom)
        return self._test_functions(
            eq_idx,
            cell_idx,
            lambda var, x: basis_values(var.test_basis, cell_idx, x, x_hat, geom)[
                0, j, :
            ],
        )

    def local_test_field_for_equation(
        self,
        eq_idx: int,
        cell_idx: Any,
        c: scimba.xp.ndarray,
        x_hat: Any = None,
        geom: Any = None,
    ) -> Any:
        """Test field ``w_c = sum_j c_j phi_j`` in equation ``eq_idx``'s space.

        Args:
            eq_idx: Equation index.
            cell_idx: Cell index.
            c: Test coefficients, ``(nb_basis,)``.
            x_hat: Optional unit-cell point.
            geom: Stored geometry, if any.

        Returns:
            One function per space (zero off the equation's), or the one function.
        """
        return self._test_functions(
            eq_idx,
            cell_idx,
            lambda var, x: scimba.xp.einsum(
                "i,qiv->qv", c, basis_values(var.test_basis, cell_idx, x, x_hat, geom)
            )[0],
        )

    # ── The state at a face ───────────────────────────────────────────────

    @staticmethod
    def _side_values(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        cell: Any,
        c: scimba.xp.ndarray,
        x: scimba.xp.ndarray,
        x_hat: Any,
        geom: Any,
        shared: bool,
    ) -> tuple:
        """``(u, v, grad u, grad v)`` on one side of a face, as the flux reads them."""
        sp = scheme_pytree
        if not any(v.post_processing is not None for v in sp.variables_list):
            # Each space read through its basis; the Jacobian is of the basis.
            space_s = sp.equation_spaces[eq_idx]

            def basis_and_slope(basis):
                def basis_at(where):
                    b = basis_values(basis, cell, where, x_hat, geom)
                    return b, b

                gradient, b = scimba.jacfwd(basis_at, has_aux=True)(x)
                return b, gradient

            values, slopes, tests, test_slopes = [], [], [], []
            for t, variables in enumerate(sp.variables_list):
                theta = dofsl_list[t][cell]
                b, gradient = basis_and_slope(variables.trial_basis)
                values.append(scimba.xp.einsum("iv,qiv->qv", theta, b)[0])
                slopes.append(scimba.xp.einsum("iv,qivd->qvd", theta, gradient)[0])
                if t != space_s:
                    tests.append(scimba.xp.zeros(variables.test_basis.out_dim, b.dtype))
                    test_slopes.append(
                        scimba.xp.zeros(
                            (variables.test_basis.out_dim, x.shape[-1]), b.dtype
                        )
                    )
                    continue
                if not (shared or variables.test_basis is variables.trial_basis):
                    b, gradient = basis_and_slope(variables.test_basis)
                tests.append(scimba.xp.einsum("i,qiv->qv", c, b)[0])
                test_slopes.append(scimba.xp.einsum("i,qivd->qvd", c, gradient)[0])
            if sp.n_spaces == 1:
                if sp.variables_list[0].trial_basis.basis_type == "scalar":
                    # One scalar space: the gradient is ``(dim,)``.
                    return values[0], tests[0], slopes[0][0], test_slopes[0][0]
                return values[0], tests[0], slopes[0], test_slopes[0]
            return (
                scimba.xp.concatenate(values),
                scimba.xp.concatenate(tests),
                scimba.xp.concatenate(slopes),
                scimba.xp.concatenate(test_slopes),
            )
        u_f = sp.local_variables_for_equation(eq_idx, cell, dofsl_list, x_hat, geom)
        v_f = sp.local_test_field_for_equation(eq_idx, cell, c, x_hat, geom)

        def derivative(f):
            if isinstance(f, ParamScalarFunction):
                return f.gradient("x")(sp, x)
            return f.jacobian("x")(sp, x)

        if sp.n_spaces == 1:
            return u_f(sp, x), v_f(sp, x), derivative(u_f), derivative(v_f)
        dim = x.shape[-1]
        values = [scimba.xp.atleast_1d(f(sp, x)) for f in u_f]
        tests = [scimba.xp.atleast_1d(f(sp, x)) for f in v_f]
        return (
            scimba.xp.concatenate(values),
            scimba.xp.concatenate(tests),
            scimba.xp.concatenate([derivative(f).reshape(-1, dim) for f in u_f]),
            scimba.xp.concatenate([derivative(f).reshape(-1, dim) for f in v_f]),
        )

    def _ghost_masks(self, space_s: int, faces: np.ndarray) -> tuple:
        """Which Dirichlet condition of each other space holds on each face."""
        out = []
        for t in range(self.n_spaces):
            if t == space_s:
                out.append(((), None))
                continue
            mesh = self.variables_list[t].mesh
            keys, columns = [], []
            for key, cond in self.pde.boundary_conditions.items():
                if not isinstance(cond, Dirichlet):
                    continue
                for space, side in self._resolve_key(key):
                    if space == t:
                        keys.append(key)
                        columns.append(
                            np.isin(faces, np.asarray(boundary_faces(mesh, side)))
                        )
            covering = [k for k, col in zip(keys, columns) if col.all()]
            if covering:
                out.append(((covering[0],), None))
            elif columns:
                out.append(
                    (
                        tuple(keys),
                        scimba.xp.asarray(np.stack(columns, axis=1).astype(float)),
                    )
                )
            else:
                out.append(((), None))
        return tuple(out)

    @staticmethod
    def _ghost_state(
        scheme_pytree: Any,
        space_s: int,
        bc: Any,
        x: scimba.xp.ndarray,
        u: scimba.xp.ndarray,
        ghost: Any,
        masks: Any,
    ) -> scimba.xp.ndarray:
        """The system's ghost state at a boundary point."""
        if isinstance(bc, Transmissive):
            return bc.ghost(u)
        if ghost is None:
            return bc.value(x)
        parts = []
        for t, (keys, _) in enumerate(ghost):
            offset, width = (
                scheme_pytree.component_offsets[t],
                scheme_pytree.out_dims[t],
            )
            u_t = u[offset : offset + width]
            if t == space_s:
                parts.append(scimba.xp.atleast_1d(bc.value(x)))
            elif not keys:
                parts.append(u_t)
            elif masks[t] is None:
                # One condition on every face of the batch: its datum alone.
                conditions = scheme_pytree.pde.boundary_conditions
                parts.append(scimba.xp.atleast_1d(conditions[keys[0]].value(x)))
            else:
                row = masks[t]
                conditions = scheme_pytree.pde.boundary_conditions
                datum = sum(
                    row[i] * scimba.xp.atleast_1d(conditions[k].value(x))
                    for i, k in enumerate(keys)
                )
                parts.append(datum + (1.0 - scimba.xp.sum(row)) * u_t)
        return scimba.xp.concatenate(parts)

    # ── Per-term local functions (references, block-Jacobi probes) ────────

    @staticmethod
    def _assembly_local_volume_terms_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        g: Any,
        test_coeffs: Any = None,
    ) -> tuple:
        """Volume integral of one (cell, test function) pair of an equation."""
        space_s = scheme_pytree.equation_spaces[eq_idx]
        var_s = scheme_pytree.variables_list[space_s]
        n_basis = var_s.trial_basis.nb_basis
        if test_coeffs is None:
            cell_idx = g // n_basis
            j = g % n_basis
        else:
            cell_idx, j = g, test_coeffs
        return EllipticDGscheme._cell_integrals(
            scheme_pytree,
            dofsl_list,
            eq_idx,
            cell_idx,
            lambda x_hat, geom: scheme_pytree.local_test_basis_for_equation(
                eq_idx, cell_idx, j, x_hat, geom
            ),
        )

    @staticmethod
    def _assembly_local_interior_flux_term_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        g: Any,
        test_coeffs: Any = None,
    ) -> tuple:
        """Interior-face flux of one (face, test function) pair of an equation."""
        sp = scheme_pytree
        cls = EllipticDGscheme
        space_s = sp.equation_spaces[eq_idx]
        var_s = sp.variables_list[space_s]
        mesh_s = var_s.mesh
        n_basis = var_s.trial_basis.nb_basis
        offset = sp.component_offsets[space_s]
        out_dim_s = sp.out_dims[space_s]
        if test_coeffs is None:
            local_f = g // n_basis
            c = scimba.nn.one_hot(g % n_basis, n_basis)
        else:
            local_f, c = g, test_coeffs
        (
            idxL,
            idxR,
            w_quad,
            x_quad,
            n_phys_all,
            x_hat_left,
            x_hat_right,
            _,
            _,
            xL_field,
            xR_field,
        ) = interior_face_geometry(mesh_s, local_f)
        flux = sp.flux.for_space(space_s)
        pde_fields = sp.pde.weak_form.get_fields(pde_accessor=lambda s: s.pde.weak_form)

        def evaluate_flux(x, n, xhl, xhr, xlf, xrf):
            side_l = cls._side_values(
                sp, dofsl_list, eq_idx, idxL, c, x, xhl, None, False
            )
            side_r = cls._side_values(
                sp, dofsl_list, eq_idx, idxR, c, x, xhr, None, False
            )
            return _flux_pair(
                flux,
                sp,
                mesh_s,
                None,
                w_quad,
                idxL,
                idxR,
                pde_fields,
                side_l + (xlf,),
                side_r + (xrf,),
                n,
            )

        if x_hat_left is None:
            fl, fr = scimba.vmap(
                lambda x, n, a, b: evaluate_flux(x, n, None, None, a, b)
            )(x_quad, n_phys_all, xL_field, xR_field)
        else:
            fl, fr = scimba.vmap(evaluate_flux)(
                x_quad, n_phys_all, x_hat_left, x_hat_right, xL_field, xR_field
            )
        fluxL = scimba.xp.sum(fl * w_quad[:, None], axis=0)
        fluxR = scimba.xp.sum(fr * w_quad[:, None], axis=0)
        return fluxL[offset : offset + out_dim_s], fluxR[offset : offset + out_dim_s]

    @staticmethod
    def _assembly_local_boundary_flux_term_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        g: Any,
        dirichlet_bc_list: list,
        test_coeffs: Any = None,
    ) -> scimba.xp.ndarray:
        """Boundary-face flux of one (external face, test function) pair."""
        sp = scheme_pytree
        cls = EllipticDGscheme
        space_s = sp.equation_spaces[eq_idx]
        var_s = sp.variables_list[space_s]
        mesh_s = var_s.mesh
        n_basis = var_s.trial_basis.nb_basis
        offset = sp.component_offsets[space_s]
        out_dim_s = sp.out_dims[space_s]
        if test_coeffs is None:
            local_f = g // n_basis
            c = scimba.nn.one_hot(g % n_basis, n_basis)
        else:
            local_f, c = g, test_coeffs

        idf = scimba.xp.asarray(mesh_s.external_faces_idx)[local_f]
        if mesh_s._store_ext_nb is not None:
            idxL = scimba.xp.asarray(mesh_s._store_ext_nb[0])[local_f]
            idxR = scimba.xp.asarray(mesh_s._store_ext_nb[1])[local_f]
            w_quad = scimba.xp.asarray(mesh_s._store_ext_face_wts)[local_f]
            x_quad = scimba.xp.asarray(mesh_s._store_ext_face_pts)[local_f]
            n_phys_all = scimba.xp.asarray(mesh_s._store_ext_face_nrm)[local_f]
        else:
            idxL_arr, idxR_arr = mesh_s._face_fidx_to_neighbors_fidx(
                scimba.xp.array([idf])
            )
            idxL, idxR = idxL_arr[0], idxR_arr[0]
            w_quad, x_quad = mesh_s._local_weights_points_interface(idf)
            n_phys_all = mesh_s._local_unit_normals_interface(idf)
        is_left_boundary = idxL < 0
        idx_interior = scimba.xp.where(is_left_boundary, idxR, idxL)
        # The interior cell: "left" holds on an unstructured mesh only, a
        # structured west/south face has no left cell.
        needs_hat = unit_cell_quad_points(mesh_s) is not None
        x_hat_all = mesh_s.face_unit_cell_points(idf, "interior") if needs_hat else None
        n_interior_all = scimba.xp.where(is_left_boundary, -1.0, 1.0) * n_phys_all
        flux = sp.flux.for_space(space_s)
        pde_fields = sp.pde.weak_form.get_fields(pde_accessor=lambda s: s.pde.weak_form)
        measure = _cell_measure(mesh_s, idx_interior)
        h_face = _face_length(measure, measure, w_quad)

        def evaluate_flux(x, n_interior, x_hat):
            u, v, gu, gv = cls._side_values(
                sp, dofsl_list, eq_idx, idx_interior, c, x, x_hat, None, False
            )
            cell = CellContext(idx_interior, None, mesh_s)
            fields = LazyFields(
                pde_fields, lambda f: evaluate_in_cell(cell, f, sp, x, u)
            )
            fields["h_face"] = h_face
            ghost = (
                dirichlet_bc_list[0](x)
                if sp.n_spaces == 1
                else scimba.xp.concatenate(
                    [scimba.xp.atleast_1d(bc(x)) for bc in dirichlet_bc_list]
                )
            )
            return flux.boundary_call((u, v, gu, gv, fields), n_interior, ghost)

        if needs_hat:
            all_fluxes = scimba.vmap(evaluate_flux)(x_quad, n_interior_all, x_hat_all)
        else:
            all_fluxes = scimba.vmap(lambda x, n: evaluate_flux(x, n, None))(
                x_quad, n_interior_all
            )
        flux_result = scimba.xp.sum(all_fluxes * w_quad[:, None], axis=0)
        return flux_result[offset : offset + out_dim_s]

    # ── Cell- and face-batched local terms (all test functions at once) ───

    @staticmethod
    def _assembly_local_volume_cell_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        cell_idx: Any,
        test_coeffs: Any = None,
    ) -> tuple:
        """All nb_basis (bilinear, linear) volume integrals of one cell."""
        n_basis = scheme_pytree.variables_list[
            scheme_pytree.equation_spaces[eq_idx]
        ].trial_basis.nb_basis

        def integrals(c):
            return EllipticDGscheme._cell_integrals(
                scheme_pytree,
                dofsl_list,
                eq_idx,
                cell_idx,
                lambda x_hat, geom: scheme_pytree.local_test_field_for_equation(
                    eq_idx, cell_idx, c, x_hat, geom
                ),
            )

        if test_coeffs is not None:
            return integrals(test_coeffs)
        b_rows, l_rows = scimba.jacfwd(integrals)(scimba.xp.zeros(n_basis))
        return b_rows.T, l_rows.T

    @staticmethod
    def _paired_face_flux_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        idxA: Any,  # noqa: N803
        idxB: Any,  # noqa: N803
        xA_quad: scimba.xp.ndarray,  # noqa: N803
        xB_quad: scimba.xp.ndarray,  # noqa: N803
        nA_all: scimba.xp.ndarray,  # noqa: N803
        w_quad: scimba.xp.ndarray,
        xA_hat: scimba.xp.ndarray | None = None,  # noqa: N803
        xB_hat: scimba.xp.ndarray | None = None,  # noqa: N803
        geomA: Any = None,  # noqa: N803
        geomB: Any = None,  # noqa: N803
        xA_field: scimba.xp.ndarray | None = None,  # noqa: N803
        xB_field: scimba.xp.ndarray | None = None,  # noqa: N803
        cell_measures: Any = None,
        test_coeffs: Any = None,
    ) -> tuple:
        """Antisymmetric flux between two cell traces meeting at an interface."""
        sp = scheme_pytree
        cls = EllipticDGscheme
        space_s = sp.equation_spaces[eq_idx]
        var_s = sp.variables_list[space_s]
        mesh = var_s.mesh
        n_basis = var_s.trial_basis.nb_basis
        offset = sp.component_offsets[space_s]
        out_dim = sp.out_dims[space_s]
        flux = sp.flux.for_space(space_s)
        shared = sp._shared_basis()
        xA_field = xA_quad if xA_field is None else xA_field
        xB_field = xB_quad if xB_field is None else xB_field
        needs_hat = xA_hat is not None

        def contribs(cAB):  # noqa: N803
            cA, cB = cAB[:n_basis], cAB[n_basis:]

            def evaluate_flux(xA, xB, xAf, xBf, nA, xhA, xhB, gA=None, gB=None):  # noqa: N803
                pde_fields = sp.pde.weak_form.get_fields(
                    pde_accessor=lambda s: s.pde.weak_form
                )
                side_a = cls._side_values(
                    sp, dofsl_list, eq_idx, idxA, cA, xA, xhA, gA, shared
                )
                side_b = cls._side_values(
                    sp, dofsl_list, eq_idx, idxB, cB, xB, xhB, gB, shared
                )
                fa, fb = _flux_pair(
                    flux,
                    sp,
                    mesh,
                    cell_measures,
                    w_quad,
                    idxA,
                    idxB,
                    pde_fields,
                    side_a + (xAf,),
                    side_b + (xBf,),
                    nA,
                )
                fa, fb = scimba.xp.atleast_1d(fa), scimba.xp.atleast_1d(fb)
                return (
                    fa[..., offset : offset + out_dim],
                    fb[..., offset : offset + out_dim],
                )

            if needs_hat and geomA is not None:
                aA, aB = scimba.vmap(
                    lambda xA, xB, xAf, xBf, nA, xhA, xhB, cA_, jA_, cB_, jB_: (  # noqa: N803
                        evaluate_flux(
                            xA, xB, xAf, xBf, nA, xhA, xhB, (cA_, jA_), (cB_, jB_)
                        )
                    )
                )(
                    xA_quad,
                    xB_quad,
                    xA_field,
                    xB_field,
                    nA_all,
                    xA_hat,
                    xB_hat,
                    geomA[0],
                    geomA[1],
                    geomB[0],
                    geomB[1],
                )
            elif needs_hat:
                aA, aB = scimba.vmap(evaluate_flux)(
                    xA_quad, xB_quad, xA_field, xB_field, nA_all, xA_hat, xB_hat
                )
            else:
                aA, aB = scimba.vmap(
                    lambda xA, xB, xAf, xBf, nA: evaluate_flux(  # noqa: N803
                        xA, xB, xAf, xBf, nA, None, None
                    )
                )(xA_quad, xB_quad, xA_field, xB_field, nA_all)
            fluxA = scimba.xp.sum(aA * w_quad[:, None], axis=0)
            fluxB = scimba.xp.sum(aB * w_quad[:, None], axis=0)
            return scimba.xp.concatenate([fluxA, fluxB])

        if test_coeffs is not None:
            return contribs(test_coeffs)
        jac = scimba.jacfwd(contribs)(scimba.xp.zeros(2 * n_basis))
        return jac[:out_dim, :n_basis].T, jac[out_dim:, n_basis:].T

    @staticmethod
    def _assembly_local_interior_flux_face_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        local_f: Any,
        cell_measures: Any = None,
        test_coeffs: Any = None,
    ) -> tuple:
        """Both sides' rows of one interior face of an equation's mesh."""
        mesh = scheme_pytree.variables_list[scheme_pytree.equation_spaces[eq_idx]].mesh
        (
            idxL,
            idxR,
            w_quad,
            x_quad,
            n_phys_all,
            x_hat_left,
            x_hat_right,
            geom_left,
            geom_right,
            xL_field,
            xR_field,
        ) = interior_face_geometry(mesh, local_f)
        return EllipticDGscheme._paired_face_flux_pure(
            scheme_pytree,
            dofsl_list,
            eq_idx,
            idxL,
            idxR,
            x_quad,
            x_quad,
            n_phys_all,
            w_quad,
            xA_hat=x_hat_left,
            xB_hat=x_hat_right,
            geomA=geom_left,
            geomB=geom_right,
            xA_field=xL_field,
            xB_field=xR_field,
            cell_measures=cell_measures,
            test_coeffs=test_coeffs,
        )

    @staticmethod
    def _assembly_local_boundary_flux_face_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        idf: Any,
        bc: Any,
        key: str,
        cell_measures: Any = None,
        ghost: Any = None,
        masks: Any = None,
        test_coeffs: Any = None,
    ) -> scimba.xp.ndarray:
        """Boundary contribution of one face, for one boundary condition."""
        sp = scheme_pytree
        cls = EllipticDGscheme
        space_s = sp.equation_spaces[eq_idx]
        variables = sp.variables_list[space_s]
        n_basis = variables.trial_basis.nb_basis
        offset = sp.component_offsets[space_s]
        out_dim = sp.out_dims[space_s]
        mesh = variables.mesh

        idxL_arr, idxR_arr = mesh._face_fidx_to_neighbors_fidx(scimba.xp.array([idf]))
        idxL, idxR = idxL_arr[0], idxR_arr[0]
        w_quad, x_quad = mesh._local_weights_points_interface(idf)
        n_phys_all = mesh._local_unit_normals_interface(idf)
        is_left_boundary = idxL < 0
        idx_interior = scimba.xp.where(is_left_boundary, idxR, idxL)
        # The interior cell: "left" holds on an unstructured mesh only, a
        # structured west/south face has no left cell.
        needs_hat = unit_cell_quad_points(mesh) is not None
        x_hat_all = mesh.face_unit_cell_points(idf, "interior") if needs_hat else None
        bnd_exp = getattr(mesh, "_store_bnd_exp_centre", None)
        geom_all = None
        if needs_hat and bnd_exp is not None:
            # `idf` is global; the table follows the order of `external_faces_idx`.
            bnd_pos = scimba.xp.searchsorted(
                scimba.xp.asarray(mesh.external_faces_idx), idf
            )
            geom_all = (bnd_exp[bnd_pos], mesh._store_bnd_exp_jac[bnd_pos])
        n_interior_all = scimba.xp.where(is_left_boundary, -1.0, 1.0) * n_phys_all

        def own(functions):
            return functions if sp.n_spaces == 1 else functions[space_s]

        if not is_ghost_state_condition(bc):

            def bc_accessor(s):
                return s.pde.boundary_conditions[key]

            def weak_contribs(c):
                def quad(pick):
                    def one(x, n, x_hat, geom=None):
                        u_n = own(
                            sp.local_variables_for_equation(
                                eq_idx, idx_interior, dofsl_list, x_hat, geom
                            )
                        ).with_normals()
                        v_n = own(
                            sp.local_test_field_for_equation(
                                eq_idx, idx_interior, c, x_hat, geom
                            )
                        ).with_normals()
                        func = pick(u_n, v_n)
                        return None if func is None else scimba.xp.ravel(func(sp, x, n))

                    if needs_hat and geom_all is not None:
                        vals = scimba.vmap(
                            lambda x, n, xh, c_, j_: one(x, n, xh, (c_, j_))
                        )(x_quad, n_interior_all, x_hat_all, geom_all[0], geom_all[1])
                    elif needs_hat:
                        vals = scimba.vmap(one)(x_quad, n_interior_all, x_hat_all)
                    else:
                        vals = scimba.vmap(lambda x, n: one(x, n, None))(
                            x_quad, n_interior_all
                        )
                    return scimba.xp.sum(vals * w_quad[:, None], axis=0)

                probe_u = own(
                    sp.local_variables_for_equation(eq_idx, idx_interior, dofsl_list)
                ).with_normals()
                probe_v = own(
                    sp.local_test_field_for_equation(eq_idx, idx_interior, c)
                ).with_normals()
                b_func = bc._eval_bilinear_form(
                    probe_u, probe_v, pde_accessor=bc_accessor
                )
                l_func = bc._eval_linear_form(probe_v, pde_accessor=bc_accessor)
                total = scimba.xp.zeros(out_dim)
                if b_func is not None:
                    total = total + quad(
                        lambda u, v: bc._eval_bilinear_form(
                            u, v, pde_accessor=bc_accessor
                        )
                    )
                if l_func is not None:
                    total = total - quad(
                        lambda u, v: bc._eval_linear_form(v, pde_accessor=bc_accessor)
                    )
                return total

            if test_coeffs is not None:
                return weak_contribs(test_coeffs)
            return scimba.jacfwd(weak_contribs)(scimba.xp.zeros(n_basis)).T

        # Gathered when hoisted (a cell measure is a whole cell's geometry).
        measure = (
            _cell_measure(mesh, idx_interior)
            if cell_measures is None
            else cell_measures[idx_interior]
        )
        h_face = _face_length(measure, measure, w_quad)
        flux = sp.flux.for_space(space_s)
        shared = sp._shared_basis()

        def contribs(c):
            def evaluate_flux(x, n_interior, x_hat, geom=None):
                pde_fields = sp.pde.weak_form.get_fields(
                    pde_accessor=lambda s: s.pde.weak_form
                )
                u_val, v_val, gradu, gradv = cls._side_values(
                    sp, dofsl_list, eq_idx, idx_interior, c, x, x_hat, geom, shared
                )
                cell = CellContext(idx_interior, None, mesh)
                fields_interior = LazyFields(
                    pde_fields, lambda f: evaluate_in_cell(cell, f, sp, x, u_val)
                )
                fields_interior["h_face"] = h_face
                out = flux.boundary_call(
                    (u_val, v_val, gradu, gradv, fields_interior),
                    n_interior,
                    cls._ghost_state(sp, space_s, bc, x, u_val, ghost, masks),
                )
                return scimba.xp.atleast_1d(out)[..., offset : offset + out_dim]

            if needs_hat and geom_all is not None:
                all_fluxes = scimba.vmap(
                    lambda x, n, xh, c_, j_: evaluate_flux(x, n, xh, (c_, j_))
                )(x_quad, n_interior_all, x_hat_all, geom_all[0], geom_all[1])
            elif needs_hat:
                all_fluxes = scimba.vmap(evaluate_flux)(
                    x_quad, n_interior_all, x_hat_all
                )
            else:
                all_fluxes = scimba.vmap(lambda x, n: evaluate_flux(x, n, None))(
                    x_quad, n_interior_all
                )
            return scimba.xp.sum(all_fluxes * w_quad[:, None], axis=0)

        if test_coeffs is not None:
            return contribs(test_coeffs)
        return scimba.jacfwd(contribs)(scimba.xp.zeros(n_basis)).T

    # ── Residual ──────────────────────────────────────────────────────────

    @staticmethod
    def _interior_neighbours(mesh: Any) -> tuple:
        """The two cells of every interior face, as ``scimba.xp`` (for gathers)."""
        if mesh._store_int_nb is not None:
            return scimba.xp.asarray(mesh._store_int_nb[0]), scimba.xp.asarray(
                mesh._store_int_nb[1]
            )
        return mesh._face_fidx_to_neighbors_fidx(mesh.internal_faces_idx)

    @staticmethod
    def _boundary_rows_scaled(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        measures: Any,
        res: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Add every boundary batch of an equation to its rows, scaled."""
        cls = EllipticDGscheme
        for bc, key, faces, rows, scale, ghost in boundary_batches(
            scheme_pytree, eq_idx
        ):
            masks = None if ghost is None else tuple(m for _, m in ghost)
            contrib = _cell_map(
                lambda f, m, _bc=bc, _k=key, _g=ghost: (
                    cls._assembly_local_boundary_flux_face_pure(
                        scheme_pytree, dofsl_list, eq_idx, f, _bc, _k, measures, _g, m
                    )
                ),
                (faces, masks),
            )
            res = scimba.at(res)[rows].add(
                scale.reshape((-1,) + (1,) * (contrib.ndim - 1)) * contrib
            )
        return res

    @staticmethod
    def parameter_jacobian(
        scheme_of: Callable,
        theta: scimba.xp.ndarray,
        dofsl_flat: scimba.xp.ndarray,
        chunk: int,
    ) -> scimba.xp.ndarray | None:
        """``dF/dtheta`` at fixed DOFs, cell by cell and face by face.

        Every term of the residual (volume, interior faces, boundary faces) is a
        local contribution linear in its test coefficients: each goes through
        ``local_parameter_jacobian`` and is added to the rows it fills.

        Args:
            scheme_of: ``theta -> scheme``, this scheme with the parameters set.
            theta: The parameters, flat.
            dofsl_flat: The DOFs, fixed (the solution).
            chunk: Entities per batch.

        Returns:
            ``(n_dofs, n_theta)``, or ``None`` for a subclass assembling its own
            residual, or when the parameters are too few for the local
            Jacobian to pay (``LOCAL_JACOBIAN_MIN_RATIO``): the caller then
            differentiates the residual forward.
        """
        cls = EllipticDGscheme
        scheme0 = scheme_of(theta)
        if has_pre_computation(scheme0):
            return None  # the local terms read values of the whole solution
        if type(scheme0)._assembly_scheme_pure is not cls._assembly_scheme_pure:
            return None
        # An interior face carries both sides' test coefficients.
        n_coeffs = 2 * max(v.trial_basis.nb_basis for v in scheme0.variables_list)
        if theta.shape[0] < LOCAL_JACOBIAN_MIN_RATIO * n_coeffs:
            return None  # few parameters: the forward Jacobian is cheaper
        dofsl_list = scheme0._split_dofs(dofsl_flat)
        n_theta = theta.shape[0]
        out = []
        for eq_idx in range(scheme0.n_equations):
            var_s = scheme0.variables_list[scheme0.equation_spaces[eq_idx]]
            mesh = var_s.mesh
            n_basis = var_s.trial_basis.nb_basis
            width = scheme0.out_dims[scheme0.equation_spaces[eq_idx]]
            measures = mesh.cell_measures()

            def volume(params, cell, c, eq_idx=eq_idx):
                bilinear, linear = cls._assembly_local_volume_cell_pure(
                    scheme_of(params), dofsl_list, eq_idx, cell, test_coeffs=c
                )
                return bilinear - linear

            jacobian = local_parameter_jacobian(
                volume, theta, n_basis, scimba.xp.arange(mesh.n_cells_total), chunk
            )  # (n_cells, n_basis, width, n_theta)

            n_int = mesh.internal_faces_idx.shape[0]
            if n_int:
                idx_l, idx_r = cls._interior_neighbours(mesh)

                def interior(params, face, c, eq_idx=eq_idx, measures=measures):
                    return cls._assembly_local_interior_flux_face_pure(
                        scheme_of(params),
                        dofsl_list,
                        eq_idx,
                        face,
                        measures,
                        test_coeffs=c,
                    )

                per_face = local_parameter_jacobian(
                    interior, theta, 2 * n_basis, scimba.xp.arange(n_int), chunk
                )  # (n_int, 2 n_basis, 2 width, n_theta): keep each side's own
                jacobian = scimba.at(jacobian)[idx_l].add(per_face[:, :n_basis, :width])
                jacobian = scimba.at(jacobian)[idx_r].add(per_face[:, n_basis:, width:])

            for bc, key, faces, rows, scale, ghost in boundary_batches(scheme0, eq_idx):
                masks = None if ghost is None else tuple(m for _, m in ghost)

                def boundary(
                    params, entity, c, eq_idx=eq_idx, bc=bc, key=key, ghost=ghost
                ):
                    face, mask = entity
                    return cls._assembly_local_boundary_flux_face_pure(
                        scheme_of(params),
                        dofsl_list,
                        eq_idx,
                        face,
                        bc,
                        key,
                        measures,
                        ghost,
                        mask,
                        test_coeffs=c,
                    )

                per_face = local_parameter_jacobian(
                    boundary, theta, n_basis, (faces, masks), chunk
                )
                jacobian = scimba.at(jacobian)[rows].add(
                    scale.reshape((-1,) + (1,) * (per_face.ndim - 1)) * per_face
                )
            out.append(jacobian.reshape(-1, n_theta))
        return scimba.xp.concatenate(out, axis=0)

    @staticmethod
    @with_pre_computation
    def _assembly_scheme_pure(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The residual: per equation, volume, interior faces, boundary faces."""
        cls = EllipticDGscheme
        dofsl_list = scheme_pytree._split_dofs(dofsl_flat)
        residuals = []
        for eq_idx in range(scheme_pytree.n_equations):
            mesh = scheme_pytree.variables_list[
                scheme_pytree.equation_spaces[eq_idx]
            ].mesh
            res = type(scheme_pytree)._volume_rows_eq(scheme_pytree, dofsl_list, eq_idx)
            # Hoisted once for every face term.
            measures = mesh.cell_measures()
            n_int = mesh.internal_faces_idx.shape[0]
            # A one-cell mesh has no interior face; `vmap` would still trace.
            if n_int:
                idx_l, idx_r = cls._interior_neighbours(mesh)
                flux_l, flux_r = _fast_faces_or_general(
                    scheme_pytree,
                    lambda _eq=eq_idx, _m=measures: _fast_face_rows_and_blocks(
                        scheme_pytree, dofsl_list, _eq, _m, blocks=False
                    ),
                    lambda _eq=eq_idx, _m=measures, _n=n_int: _cell_map(
                        lambda f: cls._assembly_local_interior_flux_face_pure(
                            scheme_pytree, dofsl_list, _eq, f, _m
                        ),
                        scimba.xp.arange(_n),
                    ),
                )
                res = scimba.at(scimba.at(res)[idx_l].add(flux_l))[idx_r].add(flux_r)
            # a subclass overrides this hook: dispatch on the actual class
            res = type(scheme_pytree)._boundary_rows_scaled(
                scheme_pytree, dofsl_list, eq_idx, measures, res
            )
            residuals.append(res.reshape(-1))
        return scimba.xp.concatenate(residuals)

    @staticmethod
    def _volume_rows_eq(
        scheme_pytree: Any, dofsl_list: list, eq_idx: int
    ) -> scimba.xp.ndarray:
        """The volume rows of an equation: fast engine, or cell by cell."""
        cls = EllipticDGscheme
        space_s = scheme_pytree.equation_spaces[eq_idx]

        def general() -> scimba.xp.ndarray:
            cells = scimba.xp.arange(
                scheme_pytree.variables_list[space_s].mesh.n_cells_total
            )
            b_all, l_all = _cell_map(
                lambda c: cls._assembly_local_volume_cell_pure(
                    scheme_pytree, dofsl_list, eq_idx, c
                ),
                cells,
            )
            return b_all - l_all

        return FastAssembly._fast_or_general(
            scheme_pytree,
            lambda: FastAssembly._fast_rows(scheme_pytree, space_s, list(dofsl_list)),
            general,
        )

    # ── Dense Jacobian and JVP: local derivative, then scatter ────────────

    @staticmethod
    def _jacobian_scheme(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The dense Jacobian, cell by cell and face by face."""
        if differentiates_pre_computation(scheme_pytree):
            # The local route would not see the pre-computation move.
            return scimba.jacrev(
                lambda d: EllipticDGscheme._assembly_scheme_pure(scheme_pytree, d)
            )(dofsl_flat.reshape(-1))
        return EllipticDGscheme._local_jacobian(scheme_pytree, dofsl_flat)

    @staticmethod
    @with_pre_computation
    def _local_jacobian(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The dense Jacobian: ``jacrev`` of each cell's and face's rows, scattered."""
        flat = dofsl_flat.reshape(-1)
        return EllipticDGscheme._local_rows_derivative(
            scheme_pytree,
            lambda rows, *at: scimba.jacrev(rows)(flat, *at),
            (flat.shape[0],),
        )

    @staticmethod
    def _jacobian_vector_product(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, v_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``J v``, cell by cell and face by face."""
        if differentiates_pre_computation(scheme_pytree):
            # The local route would not see the pre-computation move.
            return scimba.jvp(
                lambda d: EllipticDGscheme._assembly_scheme_pure(scheme_pytree, d),
                (dofsl_flat.reshape(-1),),
                (v_flat.reshape(-1),),
            )[1]
        return EllipticDGscheme._local_jacobian_vector_product(
            scheme_pytree, dofsl_flat, v_flat
        )

    @staticmethod
    @with_pre_computation
    def _local_jacobian_vector_product(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, v_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``J v``: ``jvp`` of each cell's and face's rows, scattered (general path)."""
        flat, direction = dofsl_flat.reshape(-1), v_flat.reshape(-1)
        return EllipticDGscheme._local_rows_derivative(
            scheme_pytree,
            lambda rows, *at: scimba.jvp(lambda d: rows(d, *at), (flat,), (direction,))[
                1
            ],
            (),
        )

    @staticmethod
    def _local_rows_derivative(
        scheme_pytree: Any, derive: Callable, tail: tuple
    ) -> scimba.xp.ndarray:
        """``derive(rows, *at)`` of every cell's and face's rows, scattered by rows."""
        cls = EllipticDGscheme
        out = []

        def split(d):
            return scheme_pytree._split_dofs(d)

        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            mesh = scheme_pytree.variables_list[space_s].mesh
            n_cells = int(mesh.n_cells_total)
            n_basis = scheme_pytree.variables_list[space_s].trial_basis.nb_basis
            block = (n_basis, scheme_pytree.out_dims[space_s]) + tail
            measures = mesh.cell_measures()

            def vol_rows(d, c, _eq=eq_idx):
                b, lin = cls._assembly_local_volume_cell_pure(
                    scheme_pytree, split(d), _eq, c
                )
                return b - lin

            res = _cell_map(
                lambda c: derive(vol_rows, c), scimba.xp.arange(n_cells)
            ).reshape((n_cells,) + block)

            n_int = mesh.internal_faces_idx.shape[0]
            if n_int:
                idx_l, idx_r = cls._interior_neighbours(mesh)

                def face_rows(d, f, _eq=eq_idx):
                    fl, fr = cls._assembly_local_interior_flux_face_pure(
                        scheme_pytree, split(d), _eq, f, measures
                    )
                    return scimba.xp.stack([fl, fr])

                d_f = _cell_map(
                    lambda f: derive(face_rows, f), scimba.xp.arange(n_int)
                ).reshape((n_int, 2) + block)
                res = scimba.at(scimba.at(res)[idx_l].add(d_f[:, 0]))[idx_r].add(
                    d_f[:, 1]
                )

            for bc, key, faces, rows, scale, ghost in boundary_batches(
                scheme_pytree, eq_idx
            ):
                masks = None if ghost is None else tuple(m for _, m in ghost)

                def bnd_rows(d, f, m, _bc=bc, _k=key, _g=ghost, _eq=eq_idx):
                    return cls._assembly_local_boundary_flux_face_pure(
                        scheme_pytree, split(d), _eq, f, _bc, _k, measures, _g, m
                    )

                d_b = _cell_map(
                    lambda f, m, _r=bnd_rows: derive(_r, f, m), (faces, masks)
                ).reshape((faces.shape[0],) + block)
                # The same scale the residual applies, so that this is dF/du.
                res = scimba.at(res)[rows].add(
                    scale.reshape((-1,) + (1,) * (d_b.ndim - 1)) * d_b
                )
            out.append(res.reshape((-1,) + tail))
        return scimba.xp.concatenate(out, axis=0)

    # ── Block linearisation: per (equation, space) pair, cells and faces ──

    @staticmethod
    @one_array_dispatch(0)
    def element_matrices(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The Jacobian in blocks; see :meth:`element_matrices_and_residual`.

        Args:
            scheme_pytree: The scheme.
            dofsl_flat: The DOFs (any shape).
            chunk: Cells per batch.

        Returns:
            ``(cells, couplings)``.
        """
        return element_blocks(EllipticDGscheme, scheme_pytree, dofsl_flat, chunk)

    @staticmethod
    @one_array_dispatch(0)
    @with_pre_computation
    def element_matrices_and_residual(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The Jacobian in blocks per (equation, space) pair, and the residual.

        ``cells[eq][t]`` ``(n_cells, k_s, o_s, k_t, o_t)``: a cell's rows against
        its own coefficients; ``couplings[eq][t]``: ``(rows, cols, block)``.

        Args:
            scheme_pytree: The scheme.
            dofsl_flat: The DOFs (any shape).
            chunk: Cells (faces) per batch; ``None`` from ``BLOCK_COLUMNS``, ``0`` all.

        Returns:
            ``((cells, couplings), residual)``.
        """
        cls = EllipticDGscheme
        sp = scheme_pytree
        dofsl_list = sp._split_dofs(dofsl_flat)
        width = sum(int(d.shape[1]) * int(d.shape[2]) for d in dofsl_list)
        n_spaces = sp.n_spaces
        cells_all, couplings_all, residuals = [], [], []

        for eq_idx in range(sp.n_equations):
            space_s = sp.equation_spaces[eq_idx]
            mesh = sp.variables_list[space_s].mesh
            n_cells = int(mesh.n_cells_total)
            n_int = mesh.internal_faces_idx.shape[0]
            if chunk is None:
                var_s = sp.variables_list[space_s]
                cell_chunk = resolve_block_chunk(
                    sp, width, n_cells, cls.block_column_bytes(var_s)
                )
                face_chunk = resolve_block_chunk(
                    sp,
                    2 * width,
                    max(int(n_int), 1),
                    cls.block_column_bytes(var_s, face=True),
                )
            else:
                cell_chunk = face_chunk = chunk
            measures = mesh.cell_measures()

            def vol_block(cell, _eq=eq_idx):
                thetas = tuple(d[cell] for d in dofsl_list)

                def rows(*th):
                    views = [_CellDofs((cell,), (t,)) for t in th]
                    b, lin = cls._assembly_local_volume_cell_pure(sp, views, _eq, cell)
                    return b - lin

                (blocks,), primal = blocks_and_rows(rows, *thetas)
                return blocks, primal

            cells, residual = FastAssembly._fast_or_general(
                sp,
                lambda _s=space_s: FastAssembly._fast_blocks_and_rows(
                    sp,
                    _s,
                    list(dofsl_list),
                    [scimba.xp.ones_like(d) for d in dofsl_list],
                ),
                lambda _vb=vol_block, _c=cell_chunk: _chunked_map(
                    _vb, scimba.xp.arange(n_cells), _c
                ),
            )
            cells = list(cells)
            couplings = [() for _ in range(n_spaces)]

            nb_l, nb_r, faces = _interior_face_blocks(
                sp, dofsl_list, eq_idx, measures, face_chunk
            )
            idx_l, idx_r = scimba.xp.asarray(nb_l), scimba.xp.asarray(nb_r)
            if n_int:
                from_left, from_right, flux_l, flux_r = faces
                residual = scimba.at(scimba.at(residual)[idx_l].add(flux_l))[idx_r].add(
                    flux_r
                )
                for t in range(n_spaces):
                    ll, lr = from_left[t], from_left[n_spaces + t]
                    rl, rr = from_right[t], from_right[n_spaces + t]
                    cells[t] = scimba.at(scimba.at(cells[t])[idx_l].add(ll))[idx_r].add(
                        rr
                    )
                    couplings[t] = ((nb_l, nb_r, lr), (nb_r, nb_l, rl))

            for bc, key, faces, rows_of, scale, ghost in boundary_batches(sp, eq_idx):
                masks = None if ghost is None else tuple(m for _, m in ghost)

                def bnd_block(
                    face, cell, m, _bc=bc, _k=key, _g=ghost, _eq=eq_idx, _ms=measures
                ):
                    thetas = tuple(d[cell] for d in dofsl_list)

                    def rows(*th):
                        views = [_CellDofs((cell,), (t,)) for t in th]
                        return cls._assembly_local_boundary_flux_face_pure(
                            sp, views, _eq, face, _bc, _k, _ms, _g, m
                        )

                    (blocks,), primal = blocks_and_rows(rows, *thetas)
                    return blocks, primal

                blocks, flux = scimba.vmap(bnd_block)(faces, rows_of, masks)
                # The same scale the residual applies, so that this is dF/du.
                residual = scimba.at(residual)[rows_of].add(
                    scale.reshape((-1,) + (1,) * (flux.ndim - 1)) * flux
                )
                for t in range(n_spaces):
                    cells[t] = scimba.at(cells[t])[rows_of].add(
                        scale.reshape((-1,) + (1,) * (blocks[t].ndim - 1)) * blocks[t]
                    )

            cells_all.append(tuple(cells))
            couplings_all.append(tuple(couplings))
            residuals.append(residual.reshape(-1))

        return (tuple(cells_all), tuple(couplings_all)), scimba.xp.concatenate(
            residuals
        )

    @staticmethod
    def interior_face_blocks(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, eq_idx: int = 0
    ) -> tuple:
        """Each interior face's own blocks, before they are summed into the cells.

        What a local Neumann problem (a Schwarz subdomain's) takes away on the
        faces its boundary cuts: ``element_matrices`` folds a face's ``LL`` and
        ``RR`` into the cell blocks.

        Args:
            scheme_pytree: The scheme.
            dofsl_flat: The linearisation point.
            eq_idx: The equation.

        Returns:
            ``(nb_l, nb_r, from_left, from_right)``: the cells (numpy) and the
            blocks, ``from_left[t]`` / ``from_left[n + t]`` the left rows against
            the left / right cell's space ``t`` (``(n_faces, k_s, o_s, k_t,
            o_t)``), likewise ``from_right``; None blocks without faces.
        """
        sp = scheme_pytree
        dofsl_list = sp._split_dofs(dofsl_flat)
        mesh = sp.variables_list[sp.equation_spaces[eq_idx]].mesh
        nb_l, nb_r, faces = _interior_face_blocks(
            sp, dofsl_list, eq_idx, mesh.cell_measures(), 0
        )
        if faces is None:
            return nb_l, nb_r, None, None
        return nb_l, nb_r, faces[0], faces[1]

    @staticmethod
    @one_array_dispatch(2)
    def galerkin_projector(
        fine_blocks: tuple,
        prolongations: list,
        coarse_scheme: Any,
        fine_scheme: Any = None,
    ) -> MultiSpaceProjector:
        """The projector ``P^T A_h P``, one ``DGPairProjector`` per (equation, space).

        Args:
            fine_blocks: Concrete fine ``(cells, couplings)`` (the pattern).
            prolongations: ``MultiSpaceTransfer.local_prolongation()``.
            coarse_scheme: The coarse scheme.
            fine_scheme: Unused.

        Returns:
            A ``MultiSpaceProjector``.

        Raises:
            ValueError: If the spaces do not share their parent table.
        """
        _, couplings_all = fine_blocks
        parents = [np.asarray(parent) for _, parent in prolongations]
        for other in parents[1:]:
            if not np.array_equal(other, parents[0]):
                raise ValueError("the spaces of a multi-space scheme share one mesh.")
        n_coarse = int(coarse_scheme.variables_list[0].dofsl.shape[0])
        grid = []
        for eq_idx in range(coarse_scheme.n_equations):
            left = prolongations[coarse_scheme.equation_spaces[eq_idx]][0]
            grid.append(
                [
                    DGPairProjector(
                        left,
                        prolongations[t][0],
                        couplings_all[eq_idx][t],
                        parents[0],
                        n_coarse,
                    )
                    for t in range(coarse_scheme.n_spaces)
                ]
            )
        return MultiSpaceProjector(grid, "dg")

    @staticmethod
    @one_array_dispatch(0)
    def _block_apply(
        scheme_pytree: Any, blocks: tuple, x_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``J x`` from :meth:`element_matrices`."""
        cells_all, couplings_all = blocks
        x_list = scheme_pytree._split_dofs(x_flat)
        out = []
        for eq_idx in range(scheme_pytree.n_equations):
            total = None
            for t, x_t in enumerate(x_list):
                term = scimba.xp.einsum("eiajb,ejb->eia", cells_all[eq_idx][t], x_t)
                for rows, cols, block in couplings_all[eq_idx][t]:
                    term = scimba.at(term)[rows].add(
                        scimba.xp.einsum("fiajb,fjb->fia", block, x_t[cols])
                    )
                total = term if total is None else total + term
            out.append(total.reshape(-1))
        return scimba.xp.concatenate(out)

    @staticmethod
    def block_row_apply(
        scheme_pytree: Any,
        blocks: tuple,
        x_flat: scimba.xp.ndarray,
        row: int,
        cols: tuple | None = None,
    ) -> scimba.xp.ndarray:
        """Equation ``row`` of ``J x``, reading only the spaces in ``cols``.

        Args:
            scheme_pytree: The scheme.
            blocks: What :meth:`element_matrices` returned.
            x_flat: The direction, all spaces concatenated.
            row: The equation.
            cols: The spaces of ``x`` to multiply by; all of them if None.

        Returns:
            ``(J x)`` restricted to equation ``row``, flat.
        """
        cells_all, couplings_all = blocks
        x_list = scheme_pytree._split_dofs(x_flat)
        cols = range(len(x_list)) if cols is None else tuple(int(c) for c in cols)
        space_s = scheme_pytree.equation_spaces[row]
        total = scimba.xp.zeros(scheme_pytree._dof_shapes[space_s])
        for t in cols:
            x_t = x_list[t]
            term = scimba.xp.einsum("eiajb,ejb->eia", cells_all[row][t], x_t)
            for rows, cells, block in couplings_all[row][t]:
                term = scimba.at(term)[rows].add(
                    scimba.xp.einsum("fiajb,fjb->fia", block, x_t[cells])
                )
            total = total + term
        return total.reshape(-1)

    @staticmethod
    @one_array_dispatch(0)
    def coo_from_blocks(
        scheme_pytree: Any, blocks: tuple
    ) -> tuple[scimba.xp.ndarray, np.ndarray, np.ndarray]:
        """The Jacobian as ``(values, rows, cols)`` triplets, from the blocks.

        Args:
            scheme_pytree: The scheme.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            ``(values, rows, cols)``, duplicates allowed.
        """
        cells_all, couplings_all = blocks
        space_offsets = (0,) + tuple(scheme_pytree._dof_splits)
        # Equation rows are laid out in equation order, each the size of its space.
        eq_sizes = [
            int(scheme_pytree._dof_sizes[scheme_pytree.equation_spaces[eq]])
            for eq in range(scheme_pytree.n_equations)
        ]
        eq_offsets = np.concatenate([[0], np.cumsum(eq_sizes)[:-1]]).astype(int)
        values, rows, cols = [], [], []
        for eq_idx in range(scheme_pytree.n_equations):
            for t in range(scheme_pytree.n_spaces):
                block = cells_all[eq_idx][t]
                n_cells = block.shape[0]
                w_s = block.shape[1] * block.shape[2]
                w_t = block.shape[3] * block.shape[4]
                local_s = eq_offsets[eq_idx] + np.arange(n_cells * w_s).reshape(
                    n_cells, w_s
                )
                local_t = space_offsets[t] + np.arange(n_cells * w_t).reshape(
                    n_cells, w_t
                )
                rows.append(np.repeat(local_s, w_t, axis=1).reshape(-1))
                cols.append(np.tile(local_t, (1, w_s)).reshape(-1))
                values.append(block.reshape(-1))
                for row_cells, col_cells, coupling in couplings_all[eq_idx][t]:
                    r_local = local_s[np.asarray(row_cells)]
                    c_local = local_t[np.asarray(col_cells)]
                    rows.append(np.repeat(r_local, w_t, axis=1).reshape(-1))
                    cols.append(np.tile(c_local, (1, w_s)).reshape(-1))
                    values.append(coupling.reshape(-1))
        return scimba.xp.concatenate(values), np.concatenate(rows), np.concatenate(cols)

    @staticmethod
    @one_array_dispatch(0)
    def block_operator(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, chunk: int | None = None
    ):
        """The Jacobian at ``dofsl_flat``, assembled once in blocks, as ``x -> J x``.

        Args:
            scheme_pytree: The scheme.
            dofsl_flat: Where to linearise.
            chunk: See :meth:`element_matrices`.

        Returns:
            ``x -> J x``.
        """
        cls = EllipticDGscheme
        blocks = cls.element_matrices(scheme_pytree, dofsl_flat, chunk)
        return lambda x: cls._block_apply(scheme_pytree, blocks, x)

    @staticmethod
    @one_array_dispatch(0)
    def _linearize_scheme(scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray) -> tuple:
        """The residual and the operator, the way ``linearization`` says."""
        if scheme_pytree.linearization != "blocks":
            return Galerkin._linearize_scheme(scheme_pytree, dofsl_flat)
        refuse_blocks_with_global_derivative(
            scheme_pytree, f"{type(scheme_pytree).__name__}(linearization='blocks')"
        )
        cls = EllipticDGscheme
        blocks, residual = cls.element_matrices_and_residual(scheme_pytree, dofsl_flat)
        # Carries its blocks, so a block preconditioner reads them.
        return residual, BlockMatvec(scheme_pytree, blocks, dofsl_flat.shape)

    # ── Boundary keys ─────────────────────────────────────────────────────

    # ── Solve hooks ───────────────────────────────────────────────────────
