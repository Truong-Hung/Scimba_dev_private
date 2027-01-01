"""The flux and its tangents at the quadrature points, and operators built from them.

A Galerkin residual is a sum over entities (cells, interior faces, boundary
faces) and quadrature points of ``w N(jet u) . jet v``: the jets are the
values and gradients of the trial and test functions at the point, ``N`` the
flux (the coefficients of the test jet) and ``D = dN / d jet u`` its tangent.
:func:`pointwise` reads ``N`` and ``D`` at every point of a FEM or DG scheme
through the jet probes of the fast engine (``fem/fast_assembly.py``, the DG
face jets); :func:`assemble_from_tangents` and :func:`assemble_from_flux`
contract GIVEN fields ``D`` and ``N`` with the basis tables into the scheme's
own block operator and residual. For a scheme linear in ``u``, ``D`` is its
operator and ``N`` at the zero DOFs its right-hand side (Dirichlet lifting
included): ``R(u) = A(D) u + r(N(0))``.

Covered: FEM and DG schemes (one space or several) whose spaces are nodal
(Lagrange FEM, DG) without post-processing, forms of order 1 in the jets,
FEM flux conditions (Neumann, Robin) and DG boundary conditions (Dirichlet
through the flux, Neumann, Robin), DG with one scalar basis per space.
Anything else is refused (``NotImplementedError``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.fem import fast_assembly as fa
from scimba_jax.linear_approximation.galerkin.galerkin import has_pre_computation
from scimba_jax.linear_approximation.galerkin.jet_probe import (
    JetOrderError,
    probe_param_function,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    unit_cell_quad_points,
)
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree

#: The entity kinds, in the order of :func:`entity_groups`.
KINDS = ("cells", "interior_faces", "boundary_faces")


@dataclass(frozen=True)
class EntityGroup:
    """One set of entities sharing one point program.

    Args:
        kind: One of :data:`KINDS`.
        eq: The equation.
        batch: The boundary batch (0 for cells and interior faces).
        n: Number of entities.
        key: The boundary condition's key (boundary faces), else ``""``.
    """

    kind: str
    eq: int
    batch: int
    n: int
    key: str = ""


# ----------------------------------------------------------------------------
# Scheme families and what is covered
# ----------------------------------------------------------------------------


def _family(scheme: Any) -> str:
    """``"fem"`` or ``"dg"`` for the scheme classes whose terms are all read here."""
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        EllipticDGscheme,
    )
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme_mono_space import (  # noqa: E501
        EllipticDGschemeMonoSpace,
    )
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (  # noqa: E501
        EllipticFEschemeMonoSpace,
    )
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
        EllipticSaddleScheme,
    )

    # Exact classes: a subclass may add terms of its own (the wrap faces of a
    # periodic DG scheme, the ghost penalty of phi-FEM) that are not read here.
    cls = type(scheme)
    if cls in (EllipticFEscheme, EllipticFEschemeMonoSpace, EllipticSaddleScheme):
        return "fem"
    if cls in (EllipticDGscheme, EllipticDGschemeMonoSpace):
        return "dg"
    raise NotImplementedError(
        f"pointwise tangents of a {cls.__name__}: covered are EllipticFEscheme, "
        "EllipticSaddleScheme and EllipticDGscheme (one space or several); a "
        "subclass with terms of its own is refused"
    )


def _dim(scheme: Any) -> int:
    return fa._x_dim(scheme.variables_list[0].mesh)


def check_supported(scheme: Any) -> str:
    """Refuse loudly what the pointwise reading does not cover.

    Args:
        scheme: A Galerkin scheme.

    Returns:
        ``"fem"`` or ``"dg"``.

    Raises:
        NotImplementedError: For another scheme, a non-nodal or post-processed
            space, a nonlocal condition, a model pre-computation, a DG space
            that is not one scalar basis per space, or a Petrov-Galerkin pair.
    """
    family = _family(scheme)
    dim = _dim(scheme)
    for t, variables in enumerate(scheme.variables_list):
        layout = fa.layout_of(variables, dim, 1)
        if layout is None or layout.kind != "nodal":
            raise NotImplementedError(
                f"space {t} ({type(variables).__name__}) is not read the nodal "
                "way (vector elements, post-processed spaces): no pointwise "
                "tangents for it"
            )
        if getattr(variables, "post_processing", None) is not None:
            raise NotImplementedError(f"space {t} is post-processed")
    if getattr(scheme, "_nonlocal", ()):
        raise NotImplementedError(
            "a nonlocal boundary condition couples cells that share nothing: "
            "it has no pointwise tangent"
        )
    if has_pre_computation(scheme):
        raise NotImplementedError(
            "a model pre-computation (a functional of the solution) has no "
            "pointwise tangent"
        )
    if family == "dg" and not scheme._faces_fast_eligible():
        raise NotImplementedError(
            "DG faces are read by jets for one scalar basis per space (one "
            "component, trial basis = test basis) only"
        )
    return family


# ----------------------------------------------------------------------------
# Entity groups and the state they read
# ----------------------------------------------------------------------------


def _fem_flux_conditions(scheme: Any, eq: int) -> list:
    return scheme._flux_conditions(eq)


def _dg_batches(scheme: Any, eq: int) -> list:
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        boundary_batches,
    )

    return boundary_batches(scheme, eq)


def entity_groups(scheme: Any) -> tuple:
    """The entity groups of a scheme, per equation: cells, interior faces, boundary.

    Args:
        scheme: A FEM or DG scheme.

    Returns:
        A tuple of :class:`EntityGroup` (static: sizes only).
    """
    from scimba_jax.physical_models.weak_boundary_conditions import boundary_faces

    family = check_supported(scheme)
    groups = []
    for eq in range(scheme.n_equations):
        mesh = scheme.variables_list[scheme.equation_spaces[eq]].mesh
        groups.append(EntityGroup("cells", eq, 0, int(mesh.n_cells_total)))
        if family == "dg":
            n_int = int(mesh.internal_faces_idx.shape[0])
            if n_int:
                groups.append(EntityGroup("interior_faces", eq, 0, n_int))
            for b, batch in enumerate(_dg_batches(scheme, eq)):
                groups.append(
                    EntityGroup(
                        "boundary_faces", eq, b, int(batch[2].shape[0]), batch[1]
                    )
                )
        else:
            for b, (key, _bc, side) in enumerate(_fem_flux_conditions(scheme, eq)):
                n_faces = int(np.asarray(boundary_faces(mesh, side)).shape[0])
                groups.append(EntityGroup("boundary_faces", eq, b, n_faces, key))
    return tuple(groups)


class _State:
    """The DOFs as the point programs read them (lifted in FEM), and the slopes."""

    def __init__(self, scheme: Any, family: str, dofs: Any):
        from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
            _dirichlet_slopes,
            _lift_dirichlet,
        )

        shape = scheme._initial_dofs().shape
        dofs = scheme._initial_dofs() if dofs is None else dofs.reshape(shape)
        self.family = family
        self.dofs = list(scheme._split_dofs(dofs))
        if family == "fem":
            self.lifted = _lift_dirichlet(scheme, self.dofs)
            self.slopes = _dirichlet_slopes(scheme, [d.shape for d in self.dofs])
        else:
            self.lifted = self.dofs
            self.slopes = None

    def theta(self, scheme: Any, t: int, cell: Any) -> Any:
        """Space ``t``'s coefficients on a cell, ``(k, o)`` (lifted in FEM).

        Args:
            scheme: The scheme.
            t: The space.
            cell: The cell (may be traced).

        Returns:
            ``(k, o)``.
        """
        if self.family == "fem":
            return self.lifted[t][scheme.variables_list[t].connectivity[cell]]
        return self.lifted[t][cell]


# ----------------------------------------------------------------------------
# The DOFs of a few cells only (the closure of a sample)
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SamplePlan(KeyEquality):
    """Which DOFs the entities of a sample read, and which of them are constrained.

    Static (numpy, eager): the cells, per space the closure nodes, and per
    Dirichlet condition the closure positions it writes with their rows in
    the condition's node table. Compared by value (it travels in the
    ``aux_data``).

    Args:
        family: ``"fem"`` or ``"dg"``.
        cells: ``(c,)`` sorted cell indices.
        nodes: Per space, ``(c, k)`` global nodes (FEM) or None (DG).
        writes: ``((key, space, positions, rows), ...)``: the flat closure
            positions of space ``space`` that condition ``key`` writes, and
            their rows in ``scheme._bnd_nodes[space][key]``.
    """

    family: str
    cells: np.ndarray
    nodes: tuple
    writes: tuple

    def _eq_key(self) -> tuple:
        cached = self.__dict__.get("_cached_key")
        if cached is None:
            cached = (
                self.family,
                self.cells.tobytes(),
                tuple(
                    None if n is None else (n.shape, n.tobytes()) for n in self.nodes
                ),
                tuple((k, s, p.tobytes(), r.tobytes()) for k, s, p, r in self.writes),
            )
            object.__setattr__(self, "_cached_key", cached)
        return cached

    @property
    def n_cells(self) -> int:
        """Number of cells of the closure.

        Returns:
            ``c``.
        """
        return int(self.cells.size)


def entity_cells(scheme: Any, group: EntityGroup, entities: Any) -> np.ndarray:
    """The cells whose DOFs the given entities of a group read (eager).

    Args:
        scheme: The scheme (concrete).
        group: One of :func:`entity_groups`.
        entities: Entity indices in the group.

    Returns:
        A flat numpy array of cell indices (with repetitions).
    """
    entities = np.asarray(entities, dtype=int).reshape(-1)
    family = check_supported(scheme)
    if group.kind == "cells":
        return entities
    mesh = scheme.variables_list[scheme.equation_spaces[group.eq]].mesh
    if group.kind == "interior_faces":
        nb_l, nb_r = _dg_neighbours(mesh)
        return np.concatenate([np.asarray(nb_l)[entities], np.asarray(nb_r)[entities]])
    if family == "dg":
        rows_of = np.asarray(_dg_batches(scheme, group.eq)[group.batch][3])
        return rows_of[entities]
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )

    _, _, side = _fem_flux_conditions(scheme, group.eq)[group.batch]
    _, behind = EllipticFEscheme._faces_behind(scheme, group.eq, side)
    return np.asarray(behind)[entities]


def sample_plan(scheme: Any, cells: Any) -> SamplePlan:
    """The :class:`SamplePlan` of a set of cells (eager).

    Args:
        scheme: The scheme (concrete).
        cells: Cell indices (repetitions allowed).

    Returns:
        The plan.
    """
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    family = check_supported(scheme)
    cells = np.unique(np.asarray(cells, dtype=int).reshape(-1))
    if family == "dg":
        return SamplePlan("dg", cells, tuple(None for _ in scheme.variables_list), ())
    nodes = tuple(
        np.asarray(v._connectivity_static.array)[cells] for v in scheme.variables_list
    )
    writes = []
    for key, cond in scheme.pde.boundary_conditions.items():
        if not isinstance(cond, Dirichlet):
            continue
        for space, _side in scheme._resolve_key(key):
            idx = np.asarray(scheme._bnd_nodes[space][key][0]).reshape(-1)
            if not idx.size:
                continue
            flat = nodes[space].reshape(-1)
            order = np.argsort(idx, kind="stable")
            ordered = idx[order]
            where = np.clip(np.searchsorted(ordered, flat), 0, idx.size - 1)
            positions = np.nonzero(ordered[where] == flat)[0]
            if positions.size:
                writes.append((key, space, positions, order[where[positions]]))
    return SamplePlan("fem", cells, nodes, tuple(writes))


class _SampledState:
    """The DOFs of the cells of a :class:`SamplePlan` only (lifted in FEM).

    What the point programs of the sampled entities read, without any
    vector of the full size: the Dirichlet data are evaluated at the
    constrained nodes of the closure only, in the order ``_lift_dirichlet``
    writes them.
    """

    def __init__(self, scheme: Any, plan: SamplePlan, dofs: Any = None):
        self.family = plan.family
        self.cells = scimba.xp.asarray(plan.cells)
        c = plan.n_cells
        values = []
        for t, variables in enumerate(scheme.variables_list):
            o = int(variables.dofsl.shape[-1])
            k = int(variables.dofsl.shape[1]) if plan.family == "dg" else None
            if plan.family == "fem":
                k = int(plan.nodes[t].shape[1])
            given = None if dofs is None else dofs[t]
            values.append(
                scimba.xp.zeros((c * k, o))
                if given is None
                else given.reshape(c * k, o)
            )
        if plan.family == "fem":
            scale = scheme.boundary_scale
            writes = {(key, space): (p, r) for key, space, p, r in plan.writes}
            for key, cond in scheme.pde.boundary_conditions.items():
                for space, _side in scheme._resolve_key(key):
                    if (key, space) not in writes:
                        continue
                    positions, rows = writes[(key, space)]
                    idx, pos = scheme._bnd_nodes[space][key]
                    new = scheme.variables_list[space].dirichlet_values(
                        cond.value, pos[rows], indices=np.asarray(idx)[rows]
                    )
                    old = values[space][positions]
                    values[space] = scimba.at(values[space])[positions].set(
                        scale[key] * new + (1.0 - scale[key]) * old
                    )
        self.values = [
            v.reshape(c, -1, v.shape[-1]) for v in values
        ]  # per space (c, k, o)

    def theta(self, scheme: Any, t: int, cell: Any) -> Any:
        """Space ``t``'s coefficients on a cell of the plan, ``(k, o)``.

        Args:
            scheme: The scheme (unused).
            t: The space.
            cell: A cell of the plan (may be traced; another cell reads the
                plan's first one).

        Returns:
            ``(k, o)``.
        """
        position = scimba.xp.argmax(self.cells == cell)
        return self.values[t][position]


def sampled_state(scheme: Any, plan: SamplePlan, dofs: Any = None) -> Any:
    """The state of a sample: the DOFs of the plan's cells only (traceable).

    Args:
        scheme: The scheme (may be traced).
        plan: The :class:`SamplePlan` of the sample.
        dofs: Per space ``(c, k, o)`` DOFs on the closure (before the
            Dirichlet lifting); zero if None.

    Returns:
        An opaque state for :func:`entity_values`.
    """
    check_supported(scheme)
    return _SampledState(scheme, plan, dofs)


# ----------------------------------------------------------------------------
# Geometry and point programs, entity by entity
# ----------------------------------------------------------------------------


def _layouts(scheme: Any) -> tuple:
    dim = _dim(scheme)
    return tuple(fa.layout_of(v, dim, 1) for v in scheme.variables_list)


def _cell_geometry(scheme: Any, group: EntityGroup, cell: Any) -> tuple:
    """``(w, x, tables)`` of one cell, one ``(Q, 1 + dim, k)`` table per space."""
    s = scheme.equation_spaces[group.eq]
    w, x, tables = fa._cell_tables(scheme, s, 1, None, cell)
    dim = _dim(scheme)
    blocks = tuple(
        fa._blocks_from_tables(lay, table[None], None, dim)[0]
        for lay, table in zip(_layouts(scheme), tables)
    )
    return w, x, blocks


def _theta(scheme: Any, family: str, state: Any, t: int, cell: Any) -> Any:
    """Space ``t``'s coefficients on a cell, ``(k, o)`` (the state's own reading)."""
    return state.theta(scheme, t, cell)


def _cell_values(
    scheme: Any, family: str, group: EntityGroup, state: Any, cell: Any
) -> tuple:
    """``(N, D)`` of one cell: ``N (Q, E, B)``, ``D[t] (Q, E, B, J_t)``."""
    s = scheme.equation_spaces[group.eq]
    dim = _dim(scheme)
    w, x, tables = _cell_geometry(scheme, group, cell)
    layouts = _layouts(scheme)
    jets = []
    for t, (lay, table) in enumerate(zip(layouts, tables)):
        theta = _theta(scheme, family, state, t, cell)
        blocks = scimba.xp.einsum("qbk,kr->qrb", table, theta)
        jets.append(fa._field_jet(lay, blocks, dim))
    mesh = scheme.variables_list[s].mesh
    x_hat = unit_cell_quad_points(mesh)
    nonzero = tuple(range(scheme.n_spaces))

    def at(xq, xh, *jq):
        return fa._point_tangents(scheme, s, cell, xq, xh, jq, None, nonzero)

    if x_hat is None:
        n, d = scimba.vmap(lambda xq, *jq: at(xq, None, *jq))(x, *jets)
    else:
        n, d = scimba.vmap(at)(x, x_hat, *jets)
    return n, tuple(d)


def _interior_geometry(scheme: Any, group: EntityGroup, face: Any) -> tuple:
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        _interior_face_tables,
    )

    return _interior_face_tables(scheme, group.eq, face)


def _interior_values(
    scheme: Any, family: str, group: EntityGroup, state: Any, face: Any
) -> tuple:
    """``(N, D)`` of one interior face: ``N (Q, 2, B)``, ``D[t] (Q, 2, B, 2, B)``."""
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        _face_point_program,
    )

    idx_l, idx_r, w, n, x_l, x_r, t_l, t_r = _interior_geometry(scheme, group, face)
    program = _face_point_program(scheme, group.eq, None)

    def side_jets(tables, cell):
        return scimba.xp.stack(
            [
                scimba.xp.einsum(
                    "qai,i->qa", table, _theta(scheme, family, state, t, cell)[:, 0]
                )
                for t, table in enumerate(tables)
            ],
            axis=1,
        )

    u = scimba.xp.stack([side_jets(t_l, idx_l), side_jets(t_r, idx_r)], axis=1)

    def at(u_q, xa, xb, na):
        def coeffs(u_jets):
            return program(idx_l, idx_r, w, u_jets, xa, xb, na)

        return coeffs(u_q), scimba.jacfwd(coeffs)(u_q)

    coefficients, tangent = scimba.vmap(at)(u, x_l, x_r, n)
    # (Q, 2, B, 2, S, B) -> one (Q, 2, B, 2, B) per trial space
    d = tuple(tangent[:, :, :, :, t, :] for t in range(scheme.n_spaces))
    return coefficients, d


def _dg_boundary_geometry(scheme: Any, group: EntityGroup, j: Any) -> tuple:
    """``(w, x, n_interior, cell, x_hat, geom, tables)`` of one DG boundary face."""
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        _side_tables,
    )

    batch = _dg_batches(scheme, group.eq)[group.batch]
    faces, rows_of = batch[2], batch[3]
    mesh = scheme.variables_list[scheme.equation_spaces[group.eq]].mesh
    idf = faces[j]
    cell = rows_of[j]
    idx_l, _ = mesh._face_fidx_to_neighbors_fidx(scimba.xp.asarray([idf]))
    w, x = mesh._local_weights_points_interface(idf)
    n_phys = mesh._local_unit_normals_interface(idf)
    n_interior = scimba.xp.where(idx_l[0] < 0, -1.0, 1.0) * n_phys
    needs_hat = unit_cell_quad_points(mesh) is not None
    x_hat = mesh.face_unit_cell_points(idf, "interior") if needs_hat else None
    geom = None
    bnd_exp = getattr(mesh, "_store_bnd_exp_centre", None)
    if needs_hat and bnd_exp is not None:
        pos = scimba.xp.searchsorted(scimba.xp.asarray(mesh.external_faces_idx), idf)
        geom = (bnd_exp[pos], mesh._store_bnd_exp_jac[pos])
    tables = _side_tables(scheme, cell, x, x_hat, geom)
    return w, x, n_interior, cell, tables


def _dg_boundary_values(
    scheme: Any, family: str, group: EntityGroup, state: Any, j: Any
) -> tuple:
    """``(N, D)`` of one DG boundary face: ``N (Q, 1, B)``, ``D[t] (Q, 1, B, B)``."""
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        EllipticDGscheme,
        _cell_measure,
        _face_length,
        jet_side_values,
    )
    from scimba_jax.physical_models.abstract_field_model import LazyFields
    from scimba_jax.physical_models.abstract_weak_form import (
        CellContext,
        evaluate_in_cell,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import (
        is_ghost_state_condition,
    )

    sp = scheme
    eq = group.eq
    space_s = sp.equation_spaces[eq]
    var_s = sp.variables_list[space_s]
    mesh = var_s.mesh
    dim = _dim(sp)
    bc, key, _, _, _, ghost = _dg_batches(sp, eq)[group.batch]
    masks = None if ghost is None else tuple(m for _, m in ghost)
    masks_j = (
        None if masks is None else scimba.tree_util.tree_map(lambda m: m[j], masks)
    )
    w, x, n_int, cell, tables = _dg_boundary_geometry(sp, group, j)
    u = scimba.xp.stack(
        [
            scimba.xp.einsum(
                "qai,i->qa", table, _theta(sp, family, state, t, cell)[:, 0]
            )
            for t, table in enumerate(tables)
        ],
        axis=1,
    )  # (Q, S, 1 + dim)

    if is_ghost_state_condition(bc):
        offset = sp.component_offsets[space_s]
        out_dim = sp.out_dims[space_s]
        flux = sp.flux.for_space(space_s)
        pde_fields = sp.pde.weak_form.get_fields(pde_accessor=lambda s: s.pde.weak_form)
        measure = _cell_measure(mesh, cell)
        h_face = _face_length(measure, measure, w)

        def contribution(u_jets, v_jet, xq, nq):
            u_val, v_val, gu, gv = jet_side_values(sp, eq, u_jets, v_jet)
            context = CellContext(cell, None, mesh)
            fields = LazyFields(
                pde_fields, lambda f: evaluate_in_cell(context, f, sp, xq, u_val)
            )
            fields["h_face"] = h_face
            out = flux.boundary_call(
                (u_val, v_val, gu, gv, fields),
                nq,
                EllipticDGscheme._ghost_state(
                    sp, space_s, bc, xq, u_val, ghost, masks_j
                ),
            )
            return scimba.xp.atleast_1d(out)[..., offset : offset + out_dim]

    else:

        def bc_accessor(s):
            return s.pde.boundary_conditions[key]

        def contribution(u_jets, v_jet, xq, nq):
            u_jet = u_jets[space_s]
            u_f = probe_param_function(
                var_s.trial_basis, dim, u_jet[:1], u_jet[1:][None]
            ).with_normals()
            v_f = probe_param_function(
                var_s.test_basis, dim, v_jet[:1], v_jet[1:][None]
            ).with_normals()
            total = scimba.xp.zeros(1, u_jets.dtype)
            b_func = bc._eval_bilinear_form(u_f, v_f, pde_accessor=bc_accessor)
            l_func = bc._eval_linear_form(v_f, pde_accessor=bc_accessor)
            if b_func is not None:
                total = total + scimba.xp.ravel(b_func(sp, xq, nq))
            if l_func is not None:
                total = total - scimba.xp.ravel(l_func(sp, xq, nq))
            return total

    def at(u_q, xq, nq):
        def coeffs(u_jets):
            zero = scimba.xp.zeros(1 + dim, u_jets.dtype)
            return scimba.jacrev(lambda v: contribution(u_jets, v, xq, nq))(zero)

        return coeffs(u_q), scimba.jacfwd(coeffs)(u_q)

    n, tangent = scimba.vmap(at)(u, x, n_int)  # (Q, 1, B), (Q, 1, B, S, B)
    d = tuple(tangent[:, :, :, t, :] for t in range(sp.n_spaces))
    return n, d


def _fem_boundary_geometry(scheme: Any, group: EntityGroup, j: Any) -> tuple:
    """``(w, x, n_out, h, cell, table)`` of one FEM boundary face (its own space)."""
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )

    sp = scheme
    eq = group.eq
    space_s = sp.equation_spaces[eq]
    var_s = sp.variables_list[space_s]
    mesh = var_s.mesh
    _, _, side = _fem_flux_conditions(sp, eq)[group.batch]
    faces, behind = EllipticFEscheme._faces_behind(sp, eq, side)
    idf, cell = faces[j], behind[j]
    idx_l, _ = mesh._face_fidx_to_neighbors_fidx(scimba.xp.asarray([idf]))
    w, x = mesh._local_weights_points_interface(idf)
    n_out = scimba.xp.where(
        idx_l[0] < 0, -1.0, 1.0
    ) * mesh._local_unit_normals_interface(idf)
    # h = |K| / |F|, as DG's boundary faces and the general path.
    h = scimba.lax.stop_gradient(
        scimba.xp.atleast_1d(
            scimba.xp.sum(mesh._local_weights_points(cell)[0]) / scimba.xp.sum(w)
        )
    )

    def own(functions):
        return functions if sp.n_spaces == 1 else functions[space_s]

    def jet(c, xq):
        def value(y):
            return scimba.xp.atleast_1d(
                own(sp.local_test_field_for_equation(eq, cell, c))(sp, y)
            )[0]

        return scimba.xp.concatenate([value(xq)[None], scimba.jacfwd(value)(xq)])

    zeros = scimba.xp.zeros(var_s.test_basis.nb_basis)
    table = scimba.vmap(lambda xq: scimba.jacfwd(lambda c: jet(c, xq))(zeros))(x)
    return w, x, n_out, h, cell, table


def _fem_boundary_values(
    scheme: Any, family: str, group: EntityGroup, state: Any, j: Any
) -> tuple:
    """``(N, D)`` of one FEM boundary face: ``N (Q, o, B)``, ``D[s] (Q, o, B, o B)``."""
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        _decorated,
    )

    sp = scheme
    eq = group.eq
    space_s = sp.equation_spaces[eq]
    var_s = sp.variables_list[space_s]
    dim = _dim(sp)
    key, bc, _ = _fem_flux_conditions(sp, eq)[group.batch]
    w, x, n_out, h, cell, table = _fem_boundary_geometry(sp, group, j)
    theta = _theta(sp, "fem", state, space_s, cell)  # (k, o)
    o = int(theta.shape[-1])
    blocks = scimba.xp.einsum("qbk,kr->qrb", table, theta)  # (Q, o, 1 + dim)
    field_jets = scimba.xp.concatenate(
        [blocks[..., 0], blocks[..., 1:].reshape(blocks.shape[0], -1)], axis=-1
    )

    def bc_accessor(s):
        return s.pde.boundary_conditions[key]

    def contribution(field_jet, v_jet, xq, nq):
        value, slope, _ = fa._unpack(field_jet, o, dim)
        u_f = _decorated(probe_param_function(var_s.trial_basis, dim, value, slope))
        v_f = _decorated(
            probe_param_function(
                var_s.test_basis,
                dim,
                scimba.xp.repeat(v_jet[:1], o),
                scimba.xp.tile(v_jet[1:][None], (o, 1)),
            )
        )
        total = scimba.xp.zeros(o, field_jet.dtype)
        b_func = bc._eval_bilinear_form(u_f, v_f, pde_accessor=bc_accessor)
        l_func = bc._eval_linear_form(v_f, pde_accessor=bc_accessor)
        if b_func is not None:
            total = total + scimba.xp.ravel(b_func(sp, xq, nq, h))
        if l_func is not None:
            total = total - scimba.xp.ravel(l_func(sp, xq, nq, h))
        return total

    def at(jq, xq, nq):
        def coeffs(field_jet):
            zero = scimba.xp.zeros(1 + dim, field_jet.dtype)
            return scimba.jacrev(lambda v: contribution(field_jet, v, xq, nq))(zero)

        return coeffs(jq), scimba.jacfwd(coeffs)(jq)

    n, tangent = scimba.vmap(at)(field_jets, x, n_out)  # (Q, o, B), (Q, o, B, oB)
    d = tuple(tangent if t == space_s else None for t in range(sp.n_spaces))
    return n, d


def _values_fn(family: str, kind: str) -> Any:
    if kind == "cells":
        return _cell_values
    if kind == "interior_faces":
        return _interior_values
    return _dg_boundary_values if family == "dg" else _fem_boundary_values


def make_state(scheme: Any, dofs: Any = None) -> Any:
    """The DOFs as the point programs read them, once for many entities.

    Args:
        scheme: The scheme.
        dofs: Flat or the scheme's shape; the zero DOFs if None (lifted in FEM).

    Returns:
        An opaque state for :func:`entity_values`.
    """
    return _State(scheme, check_supported(scheme), dofs)


def entity_values(
    scheme: Any, group: EntityGroup, entity: Any, dofs: Any = None, state: Any = None
) -> tuple:
    """``(N, D)`` of one entity of a group (the entity may be traced).

    With a :func:`sampled_state`, the entity must read cells of its plan
    only (no vector of the full size is then built).

    Args:
        scheme: The scheme.
        group: One of :func:`entity_groups`.
        entity: The entity's index in the group.
        dofs: Where to read the jets (flat or the scheme's shape); the zero
            DOFs if None (lifted in FEM).
        state: A :func:`make_state` or :func:`sampled_state` of the scheme, in
            place of ``dofs``.

    Returns:
        ``(N, D)``, ``D`` one tangent per trial space (None where not read).

    Raises:
        NotImplementedError: If the form needs a second derivative.
    """
    family = check_supported(scheme)
    state = _State(scheme, family, dofs) if state is None else state
    try:
        return _values_fn(family, group.kind)(scheme, family, group, state, entity)
    except JetOrderError as error:
        raise NotImplementedError(
            "pointwise tangents read value and gradient jets: this form needs "
            "a second derivative"
        ) from error


# ----------------------------------------------------------------------------
# All the points
# ----------------------------------------------------------------------------


class PointwiseTangents(ScimbaPytree):
    """``N`` and ``D`` at every quadrature point, group by group.

    ``values[g] = (N, D)`` for group ``groups[g]``, the leading axis the
    group's entities, ``D`` one tangent per trial space (None where the group
    does not read that space). Shapes: cells ``N (C, Q, E, B)``,
    ``D[t] (C, Q, E, B, J_t)``; interior faces ``N (F, Q, 2, B)``,
    ``D[t] (F, Q, 2, B, 2, B)`` (test side, trial side); boundary faces as
    cells. ``E`` equations of the group's space, ``B`` its test jet, ``J_t``
    the trial jet of space ``t``.

    Args:
        groups: The :class:`EntityGroup` of each entry (static).
        values: One ``(N, D)`` per group.
    """

    def __init__(self, groups: tuple, values: tuple):
        self.groups = tuple(groups)
        self.values = tuple(values)

    def kind(self, kind: str) -> list:
        """The indices of the groups of one kind.

        Args:
            kind: One of :data:`KINDS`.

        Returns:
            Group indices.
        """
        return [g for g, group in enumerate(self.groups) if group.kind == kind]

    def with_values(self, values: tuple) -> "PointwiseTangents":
        """The same groups with other values.

        Args:
            values: One ``(N, D)`` per group, same structure.

        Returns:
            A new object.
        """
        return PointwiseTangents(self.groups, values)


def pointwise(scheme: Any, dofs: Any = None) -> PointwiseTangents:
    """``N`` and ``D`` at every quadrature point of a scheme (vmappable).

    Args:
        scheme: A FEM or DG scheme (see :func:`check_supported`).
        dofs: Where to read the jets (flat or the scheme's shape); the zero
            DOFs if None (the Dirichlet lifting in FEM).

    Returns:
        The :class:`PointwiseTangents`.

    Raises:
        NotImplementedError: If the form needs a second derivative.
    """
    family = check_supported(scheme)
    state = _State(scheme, family, dofs)
    groups = entity_groups(scheme)
    values = []
    try:
        for group in groups:
            fn = _values_fn(family, group.kind)
            values.append(
                scimba.vmap(
                    lambda e, _g=group, _f=fn: _f(scheme, family, _g, state, e)
                )(scimba.xp.arange(group.n))
            )
    except JetOrderError as error:
        raise NotImplementedError(
            "pointwise tangents read value and gradient jets: this form needs "
            "a second derivative"
        ) from error
    return PointwiseTangents(groups, tuple(values))


# ----------------------------------------------------------------------------
# Operators and residuals from given fields
# ----------------------------------------------------------------------------


def _all(fn: Any, scheme: Any, group: EntityGroup) -> Any:
    return scimba.vmap(lambda e: fn(scheme, group, e))(scimba.xp.arange(group.n))


def _live(table: Any) -> tuple:
    return ("live", table, None, None)


def _contract(scheme: Any, s: int, t: int, w: Any, t_s: Any, t_t: Any, d: Any) -> Any:
    """Blocks ``(n, k_s, E, k_t, o_t)`` of ``sum_q w T_s^T D T_t`` (point by point)."""
    layouts = _layouts(scheme)
    return fa._pair_blocks(
        fa.PairPlan(t, "point", ()),
        layouts[s],
        layouts[t],
        _live(t_s),
        _live(t_t),
        w,
        d,
        None,
        _dim(scheme),
    )


def _zero_block(scheme: Any, s: int, t: int, n: int, dtype: Any) -> Any:
    layouts = _layouts(scheme)
    o_s = int(scheme.variables_list[s].dofsl.shape[-1])
    o_t = int(scheme.variables_list[t].dofsl.shape[-1])
    return scimba.xp.zeros((n, layouts[s].k, o_s, layouts[t].k, o_t), dtype)


class TangentOperator(ScimbaPytree):
    """``x -> A x`` from blocks assembled out of given tangents.

    The scheme's own block product (``_block_apply``: gather, cell products,
    scatter; FEM constrained rows as the identity). Applies to one vector
    ``(N,)`` or to columns ``(N, m)``.

    Args:
        scheme: The scheme the blocks belong to.
        blocks: In the scheme's multi-space format (FEM ``blocks[eq][t]``, DG
            ``(cells, couplings)``).
    """

    def __init__(self, scheme: Any, blocks: Any):
        self.scheme = scheme
        self.blocks = blocks

    def _apply(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
            EllipticDGscheme,
        )
        from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
            EllipticFEscheme,
        )

        cls = EllipticFEscheme if _family(self.scheme) == "fem" else EllipticDGscheme
        shape = self.scheme._initial_dofs().shape
        return cls._block_apply.core(
            self.scheme, self.blocks, x.reshape(shape)
        ).reshape(-1)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``A x``.

        Args:
            x: ``(N,)`` or ``(N, m)``.

        Returns:
            Same shape.
        """
        if x.ndim == 1:
            return self._apply(x)
        return scimba.vmap(self._apply, in_axes=1, out_axes=1)(x)


def _fem_blocks(scheme: Any, tangents: PointwiseTangents) -> tuple:
    state = _State(scheme, "fem", None)
    variables = scheme.variables_list
    scale = scheme.boundary_scale
    blocks = []
    for eq in range(scheme.n_equations):
        s = scheme.equation_spaces[eq]
        row = [None] * scheme.n_spaces
        for g, group in enumerate(tangents.groups):
            if group.eq != eq:
                continue
            _, d = tangents.values[g]
            if group.kind == "cells":
                w, _, tables = _all(_cell_geometry, scheme, group)
                for t in range(scheme.n_spaces):
                    if d[t] is None:
                        continue
                    slopes = state.slopes[t][variables[t].connectivity]
                    block = _contract(scheme, s, t, w, tables[s], tables[t], d[t])
                    block = block * slopes[:, None, None, :, :]
                    row[t] = block if row[t] is None else row[t] + block
            else:
                key = group.key
                w, _, _, _, cells, table = _all(_fem_boundary_geometry, scheme, group)
                slopes = state.slopes[s][variables[s].connectivity[cells]]
                block = _contract(scheme, s, s, w, table, table, d[s])
                block = scale[key] * block * slopes[:, None, None, :, :]
                n_cells = int(variables[s].mesh.n_cells_total)
                if row[s] is None:
                    row[s] = _zero_block(scheme, s, s, n_cells, block.dtype)
                row[s] = scimba.at(row[s])[cells].add(block)
        n_cells = int(variables[s].mesh.n_cells_total)
        dtype = scimba.xp.zeros(()).dtype
        blocks.append(
            tuple(
                _zero_block(scheme, s, t, n_cells, dtype) if b is None else b
                for t, b in enumerate(row)
            )
        )
    return tuple(blocks)


def _dg_neighbours(mesh: Any) -> tuple:
    if mesh._store_int_nb is not None:
        return tuple(np.asarray(t) for t in mesh._store_int_nb)
    return mesh.face_neighbors_numpy(mesh.internal_faces_idx)


def _dg_blocks(scheme: Any, tangents: PointwiseTangents) -> tuple:
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        _face_blocks,
    )

    n_spaces = scheme.n_spaces
    scale = scheme.boundary_scale
    cells_all, couplings_all = [], []
    for eq in range(scheme.n_equations):
        s = scheme.equation_spaces[eq]
        mesh = scheme.variables_list[s].mesh
        n_cells = int(mesh.n_cells_total)
        dtype = scimba.xp.zeros(()).dtype
        cells = [_zero_block(scheme, s, t, n_cells, dtype) for t in range(n_spaces)]
        couplings = [() for _ in range(n_spaces)]
        for g, group in enumerate(tangents.groups):
            if group.eq != eq:
                continue
            _, d = tangents.values[g]
            if group.kind == "cells":
                w, _, tables = _all(_cell_geometry, scheme, group)
                for t in range(n_spaces):
                    cells[t] = cells[t] + _contract(
                        scheme, s, t, w, tables[s], tables[t], d[t]
                    )
            elif group.kind == "interior_faces":
                nb_l, nb_r = _dg_neighbours(mesh)
                idx_l, idx_r = scimba.xp.asarray(nb_l), scimba.xp.asarray(nb_r)
                _, _, w, _, _, _, t_l, t_r = _all(_interior_geometry, scheme, group)
                full = scimba.xp.stack(d, axis=-2)  # (F, Q, 2, B, 2, S, B)
                from_left, from_right = _face_blocks(w, full, t_l, t_r, s, n_spaces)
                for t in range(n_spaces):
                    ll, lr = from_left[t], from_left[n_spaces + t]
                    rl, rr = from_right[t], from_right[n_spaces + t]
                    cells[t] = scimba.at(scimba.at(cells[t])[idx_l].add(ll))[idx_r].add(
                        rr
                    )
                    couplings[t] = ((nb_l, nb_r, lr), (nb_r, nb_l, rl))
            else:
                key = group.key
                w, _, _, rows_of, tables = _all(_dg_boundary_geometry, scheme, group)
                for t in range(n_spaces):
                    block = _contract(scheme, s, t, w, tables[s], tables[t], d[t])
                    cells[t] = scimba.at(cells[t])[rows_of].add(scale[key] * block)
        cells_all.append(tuple(cells))
        couplings_all.append(tuple(couplings))
    return tuple(cells_all), tuple(couplings_all)


def assemble_from_tangents(scheme: Any, tangents: PointwiseTangents) -> TangentOperator:
    """The scheme's block operator assembled from given tangents ``D``.

    ``A = sum_entities sum_q w_q T_s^T D T_t`` in the scheme's own block
    format (FEM: the Dirichlet lifting's slopes on the columns and identity
    constrained rows; DG: cell blocks and face couplings), boundary scales
    applied. With the tangents of the scheme at some DOFs, it is the scheme's
    Jacobian there.

    Args:
        scheme: The scheme (its geometry and topology; its model is not read).
        tangents: ``D`` (and ``N``, unread) on :func:`entity_groups`.

    Returns:
        The :class:`TangentOperator`.
    """
    family = check_supported(scheme)
    if family == "fem":
        return TangentOperator(scheme, _fem_blocks(scheme, tangents))
    return TangentOperator(scheme, _dg_blocks(scheme, tangents))


def _fem_residual(scheme: Any, tangents: PointwiseTangents, dofs: Any) -> Any:
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )

    state = _State(scheme, "fem", dofs)
    variables = scheme.variables_list
    scale = scheme.boundary_scale
    out = []
    for eq in range(scheme.n_equations):
        s = scheme.equation_spaces[eq]
        var_s = variables[s]
        res = scimba.xp.zeros((var_s.n_nodes_total, scheme.out_dims[s]))
        for g, group in enumerate(tangents.groups):
            if group.eq != eq:
                continue
            n, _ = tangents.values[g]
            if group.kind == "cells":
                w, _, tables = _all(_cell_geometry, scheme, group)
                rows = fa._rows("live", tables[s], None, None, w, n)
                res = res + EllipticFEscheme._scatter_rows(scheme, eq, rows)
            else:
                w, _, _, _, cells, table = _all(_fem_boundary_geometry, scheme, group)
                rows = scale[group.key] * fa._rows("live", table, None, None, w, n)
                res = scimba.at(res)[var_s.connectivity[cells].reshape(-1)].add(
                    rows.reshape(-1, res.shape[1])
                )
        out.append(
            EllipticFEscheme._finish_residual(scheme, state.dofs, state.lifted, eq, res)
        )
    return scimba.xp.concatenate(out)


def _dg_residual(scheme: Any, tangents: PointwiseTangents) -> Any:
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        _face_rows,
    )

    scale = scheme.boundary_scale
    out = []
    for eq in range(scheme.n_equations):
        s = scheme.equation_spaces[eq]
        mesh = scheme.variables_list[s].mesh
        res = scimba.xp.zeros(scheme._dof_shapes[s])
        for g, group in enumerate(tangents.groups):
            if group.eq != eq:
                continue
            n, _ = tangents.values[g]
            if group.kind == "cells":
                w, _, tables = _all(_cell_geometry, scheme, group)
                res = res + fa._rows("live", tables[s], None, None, w, n)
            elif group.kind == "interior_faces":
                nb_l, nb_r = _dg_neighbours(mesh)
                _, _, w, _, _, _, t_l, t_r = _all(_interior_geometry, scheme, group)
                flux_l, flux_r = _face_rows(w, n, t_l, t_r, s)
                res = scimba.at(scimba.at(res)[nb_l].add(flux_l))[nb_r].add(flux_r)
            else:
                w, _, _, rows_of, tables = _all(_dg_boundary_geometry, scheme, group)
                rows = fa._rows("live", tables[s], None, None, w, n)
                res = scimba.at(res)[rows_of].add(scale[group.key] * rows)
        out.append(res.reshape(-1))
    return scimba.xp.concatenate(out)


def assemble_from_flux(
    scheme: Any, tangents: PointwiseTangents, dofs: Any = None
) -> scimba.xp.ndarray:
    """The scheme's residual assembled from a given flux ``N``.

    ``r = sum_entities sum_q w_q T_s^T N``, boundary scales applied; FEM
    constrained rows as the scheme writes them at ``dofs`` (``u_i - g_i``).
    With the flux of the scheme at ``dofs``, it is the scheme's residual there.

    Args:
        scheme: The scheme.
        tangents: ``N`` (and ``D``, unread) on :func:`entity_groups`.
        dofs: The DOFs of the FEM constrained rows; zero if None.

    Returns:
        The flat residual.
    """
    family = check_supported(scheme)
    if family == "fem":
        return _fem_residual(scheme, tangents, dofs)
    return _dg_residual(scheme, tangents)
