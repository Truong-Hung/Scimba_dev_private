"""Conservative cell-centred finite-volume assembly."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.linear_approximation.finite_volume.face_layout import face_layout_of
from scimba_jax.linear_approximation.finite_volume.flux import FVFaceContext
from scimba_jax.linear_approximation.finite_volume.reconstruction import (
    MUSCLReconstruction,
)
from scimba_jax.linear_approximation.galerkin.galerkin import Galerkin
from scimba_jax.linear_approximation.scheme_api import OneArrayScheme
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Transmissive,
    Wall,
    boundary_faces,
    make_boundary_scale,
)
from scimba_jax.utils.scimba_pytree import StaticRef


class FiniteVolumeScheme(OneArrayScheme, Galerkin):
    """Assemble a conservative PDE from selected physical FV terms.

    Cell residual ``first_order + second_order + reaction - source``; fluxes
    return a density per unit face measure. The four flags are static.

    First order in space by default: the first-order flux sees the two cell
    averages. With a ``reconstruction`` it sees the reconstructed states at
    each face quadrature point (second-order MUSCL, see
    :mod:`~scimba_jax.linear_approximation.finite_volume.reconstruction`);
    the diffusive flux and the volume terms keep the cell averages.

    Args:
        model: Conservative physical model supplying the fluxes and source.
        variables: Variables container holding the mesh, the cell state and
            the number of variables.
        flux: Numerical flux object providing the first- and second-order
            interior and boundary fluxes.
        assemble_first_order: Include the first-order flux terms.
        assemble_second_order: Include the second-order (diffusive) flux
            terms.
        assemble_reaction: Include the reaction volume term.
        assemble_source: Include the source volume term.
        boundary_scale: Weights of the boundary fluxes, a list in the model's
            order or a ``BoundaryScale`` (keyed by name); defaults to ones.
        reconstruction: None (first order), ``"muscl"`` (the default
            :class:`MUSCLReconstruction`) or a :class:`MUSCLReconstruction`.

    Raises:
        ValueError: For an unknown ``reconstruction`` string.
    """

    #: The face-state reconstruction, prepared on the mesh (None: first order).
    reconstruction: Any = None
    #: The host face tables of the mesh (see ``face_layout.py``).
    face_layout: Any = None

    #: Face and volume geometry, as ``EllipticDGscheme``.
    STORAGE_NEEDS = "all"
    #: The dense reference Jacobian (small verification problems) by ``jacrev``.
    _DENSE_JACOBIAN = "jacrev"

    # -- The model, and who owns it (the same rule as `Galerkin.pde`) --------

    @property
    def model(self) -> Any:
        """The physical model (unboxed if a container owns it).

        Returns:
            The model.
        """
        held = self.__dict__.get("_model")
        return held.value if isinstance(held, StaticRef) else held

    @model.setter
    def model(self, value: Any) -> None:
        self._model = StaticRef(value) if self.model_owned_by_parent else value

    @property
    def model_owned_by_parent(self) -> bool:
        """Whether a container owns this scheme's model.

        Returns:
            True when the model is held out of the pytree.
        """
        return isinstance(self.__dict__.get("_model"), StaticRef)

    @model_owned_by_parent.setter
    def model_owned_by_parent(self, owned: bool) -> None:
        model = self.model
        self._model = StaticRef(model) if owned else model

    def __init__(
        self,
        model: AbstractPhysicalConservativeModel,
        variables: Any,
        flux: Any,
        *,
        assemble_first_order: bool = True,
        assemble_second_order: bool = True,
        assemble_reaction: bool = True,
        assemble_source: bool = True,
        boundary_scale: Any = None,
        reconstruction: Any = None,
    ):
        self.model = model
        self.variables = variables
        self.flux = flux
        self.assemble_first_order = bool(assemble_first_order)
        self.assemble_second_order = bool(assemble_second_order)
        self.assemble_reaction = bool(assemble_reaction)
        self.assemble_source = bool(assemble_source)
        self.boundary_scale = make_boundary_scale(
            boundary_scale, model.boundary_conditions
        )
        # The scheme says what it reads; the mesh decides.
        mesh = getattr(variables, "mesh", None)
        if mesh is not None and hasattr(mesh, "request_storage"):
            # Before the request, which fills the tables: no basis, no F^-1.
            mesh.wants_face_expansion = False
            mesh.request_storage(type(self).STORAGE_NEEDS)
        if isinstance(reconstruction, str):
            if reconstruction != "muscl":
                raise ValueError(
                    f"reconstruction is None, 'muscl' or a MUSCLReconstruction, "
                    f"not {reconstruction!r}"
                )
            reconstruction = MUSCLReconstruction()
        #: Host face tables (topology, aux_data): Cartesian shifts or indexed
        #: faces; None for a mesh without host face tables.
        self.face_layout = face_layout_of(mesh)
        if reconstruction is not None and not reconstruction.prepared:
            reconstruction = reconstruction.prepare(mesh, self.face_layout)
        self.reconstruction = reconstruction

    @staticmethod
    def _state_function(scheme_pytree: Any, dofsl: Any, cell: int):
        """Represent one cell state as a constant ParamFunction."""
        dims = {"x": scheme_pytree.model.dim, "mu": 0}

        def value(_scheme, _x):
            return dofsl[cell]

        if scheme_pytree.variables.nb_variables == 1:
            return ParamScalarFunction(dims, value, f_type="x")
        return ParamVecFunction(
            scheme_pytree.variables.nb_variables, dims, value, f_type="x"
        )

    @staticmethod
    def _constant_state_function(scheme_pytree: Any, state: Any):
        """Represent a prescribed face state as a constant ParamFunction."""
        dims = {"x": scheme_pytree.model.dim, "mu": 0}
        state = scimba.xp.asarray(state).reshape(scheme_pytree.variables.nb_variables)

        def value(_scheme, _x):
            return state

        if scheme_pytree.variables.nb_variables == 1:
            return ParamScalarFunction(dims, value, f_type="x")
        return ParamVecFunction(
            scheme_pytree.variables.nb_variables, dims, value, f_type="x"
        )

    @staticmethod
    def _as_state(value: Any, n_variables: int):
        """Normalise scalar and vector ParamFunction values to a cell state."""
        return scimba.xp.asarray(value).reshape(n_variables)

    @staticmethod
    def _pde_accessor(scheme_pytree: Any):
        """Accessor used by conservative PDE constructors' dynamic fields."""
        return lambda sp: sp.model.conservative_pde

    @staticmethod
    def _context(
        scheme_pytree: Any,
        point: scimba.xp.ndarray,
        normal: scimba.xp.ndarray,
        u_left: Any,
        center_left: Any,
        u_right: Any = None,
        center_right: Any = None,
        exterior_state: Any = None,
        state_left: Any = None,
        state_right: Any = None,
    ) -> FVFaceContext:
        """Build physical face data, including the live diffusion coefficient.

        ``u_left`` / ``u_right``: the cell averages (``u_right`` None on a
        boundary face); ``state_left`` / ``state_right``: reconstructed face
        states the physical fluxes are evaluated at, instead of the averages.
        """
        pde = scheme_pytree.model.conservative_pde
        accessor = FiniteVolumeScheme._pde_accessor(scheme_pytree)
        constant = FiniteVolumeScheme._constant_state_function
        distance_left = scimba.xp.abs(scimba.xp.dot(point - center_left, normal))
        a_left = None
        if scheme_pytree.assemble_second_order:
            a_left_fn = pde._eval_A(constant(scheme_pytree, u_left), accessor)
            a_left = None if a_left_fn is None else a_left_fn(scheme_pytree, point)
        # A PDE overriding `normal_flux` gives F.n directly. The tensor fields stay
        # filled for custom fluxes that read them; XLA drops them when unused.
        fast = scheme_pytree.assemble_first_order and pde.has_fast_normal_flux
        f_left = None
        n_left = None
        if fast:
            n_left = pde.normal_flux(
                u_left if state_left is None else state_left, normal
            )
        if scheme_pytree.assemble_first_order:
            seen = u_left if state_left is None else state_left
            f_left_fn = pde._eval_F(constant(scheme_pytree, seen), accessor)
            f_left = None if f_left_fn is None else f_left_fn(scheme_pytree, point)
        if u_right is None:
            f_right = None
            n_right = None
            if exterior_state is not None and fast:
                n_right = pde.normal_flux(
                    scimba.xp.asarray(exterior_state).reshape(u_left.shape), normal
                )
            if exterior_state is not None and scheme_pytree.assemble_first_order:
                f_right_fn = pde._eval_F(
                    constant(scheme_pytree, exterior_state), accessor
                )
                f_right = (
                    None if f_right_fn is None else f_right_fn(scheme_pytree, point)
                )
            return FVFaceContext(
                point,
                normal,
                center_left,
                distance_left,
                diffusion_left=a_left,
                physical_flux_left=f_left,
                physical_flux_right=f_right,
                normal_flux_left=n_left,
                normal_flux_right=n_right,
            )
        distance_right = scimba.xp.abs(scimba.xp.dot(center_right - point, normal))
        a_right = None
        if scheme_pytree.assemble_second_order:
            a_right_fn = pde._eval_A(constant(scheme_pytree, u_right), accessor)
            a_right = None if a_right_fn is None else a_right_fn(scheme_pytree, point)
        f_right = None
        n_right = None
        if fast:
            n_right = pde.normal_flux(
                u_right if state_right is None else state_right, normal
            )
        if scheme_pytree.assemble_first_order:
            seen = u_right if state_right is None else state_right
            f_right_fn = pde._eval_F(constant(scheme_pytree, seen), accessor)
            f_right = None if f_right_fn is None else f_right_fn(scheme_pytree, point)
        return FVFaceContext(
            point,
            normal,
            center_left,
            distance_left,
            center_right,
            distance_right,
            a_left,
            a_right,
            f_left,
            f_right,
            normal_flux_left=n_left,
            normal_flux_right=n_right,
        )

    @staticmethod
    def _quadrature_sum(one: Any, weights: Any, *at_points: Any) -> Any:
        """``sum_q w_q one(x_q, ...)`` over the quadrature points of one face.

        One point (static): ``one`` is called directly, with no size-1 vmap
        axis. That axis let XLA:CPU write a fusion in place over the gathered
        cell states it still read through a bitcast (garbage fluxes, see
        NOTES.md, "HLLC in scalars").
        """
        if weights.shape[0] == 1:
            return one(*(values[0] for values in at_points)) * weights[0]
        values = scimba.vmap(one)(*at_points)
        return scimba.xp.sum(values * weights[:, None], axis=0)

    @staticmethod
    def _interior_face_rows(
        scheme_pytree: Any,
        u_left: Any,
        u_right: Any,
        center_left: Any,
        center_right: Any,
        weights: scimba.xp.ndarray,
        points: scimba.xp.ndarray,
        normals: scimba.xp.ndarray,
        states_left: Any = None,
        states_right: Any = None,
    ):
        """Integrated flux of one face, its two cell states and geometry given.

        ``states_left`` / ``states_right``: ``(n_q, n_variables)`` reconstructed
        states at the face points, seen by the first-order flux.
        """

        def one(point, normal, s_left=None, s_right=None):
            context = FiniteVolumeScheme._context(
                scheme_pytree,
                point,
                normal,
                u_left,
                center_left,
                u_right,
                center_right,
                state_left=s_left,
                state_right=s_right,
            )
            total = scimba.xp.zeros_like(u_left)
            if scheme_pytree.assemble_first_order:
                a = u_left if s_left is None else s_left
                b = u_right if s_right is None else s_right
                total = total + scheme_pytree.flux.first_order(
                    scheme_pytree.model, a, b, context
                )
            if scheme_pytree.assemble_second_order:
                total = total + scheme_pytree.flux.second_order(
                    scheme_pytree.model, u_left, u_right, context
                )
            return total

        if states_left is None:
            return FiniteVolumeScheme._quadrature_sum(one, weights, points, normals)
        return FiniteVolumeScheme._quadrature_sum(
            one, weights, points, normals, states_left, states_right
        )

    @staticmethod
    def _interior_geometry(mesh: Any, interior: Any):
        """``(left, right, weights, points, normals)`` of every interior face."""
        stored = getattr(mesh, "_store_int_nb", None)
        if mesh.stores_faces and stored is not None:
            # Indexed by position in `internal_faces_idx`, as the scatter.
            return (
                scimba.xp.asarray(stored[0]),
                scimba.xp.asarray(stored[1]),
                scimba.xp.asarray(mesh._store_int_face_wts),
                scimba.xp.asarray(mesh._store_int_face_pts),
                scimba.xp.asarray(mesh._store_int_face_nrm),
            )
        left, right = mesh._face_fidx_to_neighbors_fidx(interior)
        weights, points = scimba.vmap(mesh._local_weights_points_interface)(interior)
        normals = scimba.vmap(mesh._local_unit_normals_interface)(interior)
        return left, right, weights, points, normals

    @staticmethod
    def _cell_centers(mesh: Any):
        """``mesh.cell_centroid`` of every cell, ``(n_cells, dim)``.

        Read by the face context (the centre-to-face distances of a two-point
        flux); dead code, removed by XLA, for a flux that ignores them.
        """
        return scimba.vmap(mesh.cell_centroid)(scimba.xp.arange(mesh.n_cells_total))

    @staticmethod
    def _boundary_geometry(mesh: Any, face: Any):
        """``(inside, weights, points, outward normals)`` of one boundary face."""
        left, right = mesh._face_fidx_to_neighbors_fidx(scimba.xp.asarray([face]))
        left, right = left[0], right[0]
        inside = scimba.xp.where(left < 0, right, left)
        sign = scimba.xp.where(left < 0, -1.0, 1.0)
        weights, points = mesh._local_weights_points_interface(face)
        normals = sign * mesh._local_unit_normals_interface(face)
        return inside, weights, points, normals

    @staticmethod
    def _boundary_part_geometry(scheme_pytree: Any, faces: Any):
        """``(inside, weights, points, outward normals)`` of boundary faces.

        From the stored face tables when the mesh has them (``inside`` is then
        a host array), else recomputed face by face.
        """
        mesh = scheme_pytree.variables.mesh
        layout = scheme_pytree.face_layout
        stored = getattr(mesh, "_store_ext_face_wts", None)
        if layout is not None and mesh.stores_faces and stored is not None:
            # Indexed by position in `external_faces_idx`, as the storage.
            positions = layout.positions(faces)
            normals = scimba.xp.asarray(mesh._store_ext_face_nrm)[positions]
            sign = scimba.xp.asarray(
                layout.outward_sign[positions], dtype=normals.dtype
            )
            return (
                layout.inside[positions],
                scimba.xp.asarray(stored)[positions],
                scimba.xp.asarray(mesh._store_ext_face_pts)[positions],
                sign[:, None, None] * normals,
            )
        return scimba.vmap(
            lambda face: FiniteVolumeScheme._boundary_geometry(mesh, face)
        )(scimba.xp.asarray(faces))

    @staticmethod
    def _boundary_face_rows(
        scheme_pytree: Any,
        condition: Any,
        u_inside: Any,
        center_inside: Any,
        weights: Any,
        points: Any,
        normals: Any,
        states: Any = None,
    ):
        """Integrated flux of one boundary face, its cell state and geometry given.

        ``states``: ``(n_q, n_variables)`` reconstructed interior states at the
        face points; the exterior state is built from them.
        """

        def one(point, normal, state=None):
            trace = u_inside if state is None else state
            exterior_state = None
            if scheme_pytree.assemble_first_order and isinstance(condition, Dirichlet):
                exterior_state = condition.value(point)
            elif scheme_pytree.assemble_first_order and isinstance(
                condition, Transmissive
            ):
                exterior_state = trace
            elif scheme_pytree.assemble_first_order and isinstance(condition, Wall):
                # The physics gives the mirror state; the flux sees a ghost.
                exterior_state = scheme_pytree.model.conservative_pde.reflect(
                    trace, normal
                )
            context = FiniteVolumeScheme._context(
                scheme_pytree,
                point,
                normal,
                u_inside,
                center_inside,
                exterior_state=exterior_state,
                state_left=state,
            )
            total = scimba.xp.zeros_like(u_inside)
            if scheme_pytree.assemble_first_order:
                total = total + scheme_pytree.flux.boundary_first_order(
                    scheme_pytree.model, trace, condition, context
                )
            if scheme_pytree.assemble_second_order:
                total = total + scheme_pytree.flux.boundary_second_order(
                    scheme_pytree.model, u_inside, condition, context
                )
            return total

        if states is None:
            return FiniteVolumeScheme._quadrature_sum(one, weights, points, normals)
        return FiniteVolumeScheme._quadrature_sum(one, weights, points, normals, states)

    @staticmethod
    def _volume_term(scheme_pytree: Any, dofsl: Any, cell: int):
        """Integrated reaction minus source in one cell."""
        mesh = scheme_pytree.variables.mesh
        pde = scheme_pytree.model.conservative_pde
        weights, points = mesh._local_weights_points(cell)
        n_variables = scheme_pytree.variables.nb_variables
        total = scimba.xp.zeros((n_variables,), dtype=dofsl.dtype)
        accessor = FiniteVolumeScheme._pde_accessor(scheme_pytree)
        if scheme_pytree.assemble_reaction:
            state = FiniteVolumeScheme._state_function(scheme_pytree, dofsl, cell)
            reaction = pde._eval_R(state, pde_accessor=accessor)
            if reaction is not None:
                values = scimba.vmap(
                    lambda point: FiniteVolumeScheme._as_state(
                        reaction(scheme_pytree, point), n_variables
                    )
                )(points)
                total = total + scimba.xp.sum(weights[:, None] * values, axis=0)
        if scheme_pytree.assemble_source:
            source = pde._eval_rhs(pde_accessor=accessor)
            if source is not None:
                values = scimba.vmap(
                    lambda point: FiniteVolumeScheme._as_state(
                        source(scheme_pytree, point), n_variables
                    )
                )(points)
                total = total - scimba.xp.sum(weights[:, None] * values, axis=0)
        return total

    @staticmethod
    def _interior_faces(scheme_pytree: Any):
        """``(pairs, accumulate, weights, points, normals)`` of the interior faces.

        ``pairs(values)`` gives the left and right values of every face (two
        slices of the cell grid on a structured layout, gathers otherwise) and
        ``accumulate(fluxes)`` their conservative sum per cell; None when the
        mesh has no interior face.
        """
        mesh = scheme_pytree.variables.mesh
        interior = scimba.xp.asarray(mesh.internal_faces_idx)
        if not interior.shape[0]:
            return None
        left, right, weights, points, normals = FiniteVolumeScheme._interior_geometry(
            mesh, interior
        )
        layout = scheme_pytree.face_layout
        if layout is not None:
            return layout.interior_pairs, layout.accumulate, weights, points, normals
        n_cells = mesh.n_cells_total

        def pairs(values):
            return values[left], values[right]

        def accumulate(fluxes):
            total = scimba.xp.zeros(
                (n_cells,) + tuple(fluxes.shape[1:]), dtype=fluxes.dtype
            )
            return scimba.at(scimba.at(total)[left].add(fluxes))[right].add(-fluxes)

        return pairs, accumulate, weights, points, normals

    @staticmethod
    def _assembly_scheme_pure(scheme_pytree: Any, dofsl: Any):
        """Integrated conservative residual over every cell."""
        mesh = scheme_pytree.variables.mesh
        n_cells = mesh.n_cells_total
        if scheme_pytree.assemble_reaction or scheme_pytree.assemble_source:
            cells = scimba.xp.arange(n_cells)
            residual = scimba.vmap(
                lambda cell: FiniteVolumeScheme._volume_term(scheme_pytree, dofsl, cell)
            )(cells)
        else:
            # No volume term: not even the cell geometry, which an eager backend
            # would evaluate at every call (XLA drops it as dead code)
            residual = scimba.xp.zeros(
                (n_cells, scheme_pytree.variables.nb_variables), dtype=dofsl.dtype
            )

        if (
            scheme_pytree.reconstruction is not None
            and scheme_pytree.assemble_first_order
        ):
            return FiniteVolumeScheme._reconstructed_faces(
                scheme_pytree, dofsl, residual
            ).reshape(-1)

        centers = FiniteVolumeScheme._cell_centers(mesh)
        inner = FiniteVolumeScheme._interior_faces(scheme_pytree)
        if inner is not None:
            pairs, accumulate, weights, points, normals = inner
            fluxes = scimba.vmap(
                lambda ua, ub, ca, cb, w, x, n: FiniteVolumeScheme._interior_face_rows(
                    scheme_pytree, ua, ub, ca, cb, w, x, n
                )
            )(*pairs(dofsl), *pairs(centers), weights, points, normals)
            residual = residual + accumulate(fluxes)

        # By name: `boundary_conditions` is reordered on every jit boundary.
        for name, condition in scheme_pytree.model.boundary_conditions.items():
            faces = boundary_faces(mesh, name)
            if not len(faces):
                continue
            inside, weights, points, normals = (
                FiniteVolumeScheme._boundary_part_geometry(scheme_pytree, faces)
            )
            fluxes = scimba.vmap(
                lambda u, c, w, x, n, bc=condition: (
                    FiniteVolumeScheme._boundary_face_rows(
                        scheme_pytree, bc, u, c, w, x, n
                    )
                )
            )(dofsl[inside], centers[inside], weights, points, normals)
            residual = scimba.at(residual)[inside].add(
                scheme_pytree.boundary_scale[name] * fluxes
            )
        return residual.reshape(-1)

    @staticmethod
    def _boundary_ghost(scheme_pytree: Any, dofsl: Any, condition: Any, geometry: Any):
        """``(states, at_face)`` the reconstruction reads behind boundary faces.

        One state per face, at its centroid with its (first) outward normal:
        the Dirichlet value (a value AT the face), the mirror state of a wall
        or the cell state of a transmissive side (ghost cells), else None.
        """
        inside, weights, points, normals = geometry
        u_inside = dofsl[inside]
        if isinstance(condition, Dirichlet):
            centre = scimba.xp.sum(weights[..., None] * points, axis=1) / scimba.xp.sum(
                weights, axis=1, keepdims=True
            )
            values = scimba.vmap(condition.value)(centre)
            return values.reshape(u_inside.shape), True
        if isinstance(condition, Wall):
            reflect = scheme_pytree.model.conservative_pde.reflect
            return scimba.vmap(reflect)(u_inside, normals[:, 0]), False
        if isinstance(condition, Transmissive):
            return u_inside, False
        return None, False

    @staticmethod
    def _reconstruction_inputs(scheme_pytree: Any, dofsl: Any):
        """``(boundaries, ghosts)`` of a reconstructed assembly.

        ``(name, condition, positions, geometry)`` per boundary part (the
        positions of its faces in ``external_faces_idx``) and the ghosts, in
        the form ``MUSCLReconstruction.cell_states`` reads.
        """
        mesh = scheme_pytree.variables.mesh
        layout = scheme_pytree.face_layout
        ghosts, boundaries = [], []
        # By name: `boundary_conditions` is reordered on every jit boundary.
        for name, condition in scheme_pytree.model.boundary_conditions.items():
            faces = boundary_faces(mesh, name)
            if not len(faces):
                continue
            positions = layout.positions(faces)
            geometry = FiniteVolumeScheme._boundary_part_geometry(scheme_pytree, faces)
            boundaries.append((name, condition, positions, geometry))
            states, at_face = FiniteVolumeScheme._boundary_ghost(
                scheme_pytree, dofsl, condition, geometry
            )
            if states is not None:
                ghosts.append((positions, states, at_face))
        return boundaries, ghosts

    @staticmethod
    def _reconstructed_side_states(scheme_pytree: Any, dofsl: Any):
        """``(boundaries, interior states, boundary states)``, all reconstructed.

        One reconstruction pass, cell by cell over the face slots; then the
        two sides of every interior face and the inside of every boundary face
        of each part, in the order of ``boundaries``.
        """
        layout = scheme_pytree.face_layout
        boundaries, ghosts = FiniteVolumeScheme._reconstruction_inputs(
            scheme_pytree, dofsl
        )
        cell_states = scheme_pytree.reconstruction.cell_states(
            scheme_pytree.model.conservative_pde, dofsl, ghosts
        )
        interior = layout.interior_slot_states(cell_states)
        on_boundary = [
            layout.boundary_slot_states(cell_states, positions)
            for _, _, positions, _ in boundaries
        ]
        return boundaries, interior, on_boundary

    @staticmethod
    def _reconstructed_faces(scheme_pytree: Any, dofsl: Any, residual: Any):
        """The face fluxes added to ``residual``, on reconstructed face states."""
        mesh = scheme_pytree.variables.mesh
        boundaries, interior, on_boundary = (
            FiniteVolumeScheme._reconstructed_side_states(scheme_pytree, dofsl)
        )
        centers = FiniteVolumeScheme._cell_centers(mesh)
        inner = FiniteVolumeScheme._interior_faces(scheme_pytree)
        if inner is not None:
            pairs, accumulate, weights, points, normals = inner
            fluxes = scimba.vmap(
                lambda ua, ub, ca, cb, w, x, n, sa, sb: (
                    FiniteVolumeScheme._interior_face_rows(
                        scheme_pytree, ua, ub, ca, cb, w, x, n, sa, sb
                    )
                )
            )(*pairs(dofsl), *pairs(centers), weights, points, normals, *interior)
            residual = residual + accumulate(fluxes)
        for (name, condition, _, geometry), states in zip(boundaries, on_boundary):
            inside, weights, points, normals = geometry
            fluxes = scimba.vmap(
                lambda u, c, w, x, n, s, bc=condition: (
                    FiniteVolumeScheme._boundary_face_rows(
                        scheme_pytree, bc, u, c, w, x, n, s
                    )
                )
            )(dofsl[inside], centers[inside], weights, points, normals, states)
            residual = scimba.at(residual)[inside].add(
                scheme_pytree.boundary_scale[name] * fluxes
            )
        return residual

    def boundary_face_states(self, name: str, dofsl: Any = None) -> tuple:
        """The interior states the first-order flux sees on one boundary part.

        The cell averages at first order; with a reconstruction, the
        reconstructed values at the face quadrature points, with the same
        ghosts as the assembly (a post-processing reads the wall pressure
        from them).

        Args:
            name: The boundary label.
            dofsl: Cell states; defaults to the stored state.

        Returns:
            ``(inside, weights, points, states)``: the cell behind each face
            ``(n_f,)``, the face quadrature ``(n_f, n_q)`` and ``(n_f, n_q,
            dim)``, and the states ``(n_f, n_q, n_variables)``.

        Raises:
            KeyError: If ``name`` is not a boundary condition of the model.
        """
        dofsl = self.variables.dofsl if dofsl is None else dofsl
        if name not in self.model.boundary_conditions:
            raise KeyError(f"no boundary condition named {name!r}")
        if self.reconstruction is None:
            mesh = self.variables.mesh
            inside, weights, points, _ = FiniteVolumeScheme._boundary_part_geometry(
                self, boundary_faces(mesh, name)
            )
            states = scimba.xp.broadcast_to(
                dofsl[inside][:, None, :], points.shape[:2] + dofsl.shape[1:]
            )
            return inside, weights, points, states
        boundaries, _, on_boundary = FiniteVolumeScheme._reconstructed_side_states(
            self, dofsl
        )
        for (label, _, _, geometry), states in zip(boundaries, on_boundary):
            if label == name:
                inside, weights, points, _ = geometry
                return inside, weights, points, states
        raise KeyError(f"boundary {name!r} has no face")

    def spatial_rhs(self, dofsl: Any = None):
        """Return the cell-average time RHS ``-assembled_residual / |K|``.

        Args:
            dofsl: Cell state to assemble at; defaults to the stored state.

        Returns:
            The cell-average time RHS at the given cell state.
        """
        dofsl = self.variables.dofsl if dofsl is None else dofsl
        volumes = self.variables.mesh.cell_measures()
        return (
            -self._assembly_scheme_pure(self, dofsl).reshape(dofsl.shape)
            / volumes[:, None]
        )


class EllipticFVScheme(FiniteVolumeScheme):
    """Naming alias for a stationary conservative FV problem.

    Use the second-order, source and reaction terms with :class:`TPFADiffusionFlux`.
    """
