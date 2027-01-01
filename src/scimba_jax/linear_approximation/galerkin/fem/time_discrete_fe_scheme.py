"""Time-discrete CG-FEM scheme with Runge-Kutta (Butcher tableau) stages.

Each stage is the stationary problem ``mass(u, v) + a_ii dt a(u, v) = (known
data)``, handed as a weak form to the unmodified ``EllipticFEschemeMonoSpace``.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.fem import tensor_assembly
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    _lift_dirichlet as _lift_dirichlet_spaces,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (
    EllipticFEschemeMonoSpace,
    _lift_dirichlet,
)
from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (
    TimeDiscreteGalerkinScheme,
    _ConstantFactory,
    prepared_now,
    stand_in,
)
from scimba_jax.linear_approximation.solvers.newton import deprecated_solver_options
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.time_discrete.butcher_tableau import (
    ButcherTableau,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef, dynamic


def _as_field(weight: Callable, dim: int) -> ParamScalarFunction:
    """Wrap a callable ``x -> scalar`` as a :class:`ParamScalarFunction` of ``x``."""
    return ParamScalarFunction(
        dims={"x": dim, "mu": 0},
        fn=lambda _scheme, x: weight(x),
        f_type="x",
    )


def _weight_factor(weight: Any, dim: int) -> Any:
    """A multiplicative factor for a mass pairing weight."""
    if callable(weight):
        return _as_field(weight, dim)
    return float(weight)


def _mass_form(u: Any, v: Any, weights: tuple | None = None) -> Any:
    """The L2 pairing ``u . v``, one entry per component (never summed)."""
    dim = u.dims["x"]
    if isinstance(u, ParamScalarFunction):
        if weights is None:
            return u * v
        return u * v * _weight_factor(weights[0], dim)
    us, vs = u.components(), v.components()
    if weights is None:
        return ParamVecFunction.cat([ui * vi for ui, vi in zip(us, vs)])
    return ParamVecFunction.cat(
        [ui * vi * _weight_factor(w, dim) for ui, vi, w in zip(us, vs, weights)]
    )


def _has_mass_form(factory: Any) -> bool:
    """Whether the spatial weak form (or a factory's form at ``t = 0``) has one."""
    form = factory if isinstance(factory, AbstractWeakForm) else factory(0.0)
    return getattr(form, "mass_form", None) is not None


def _lumped_mass_diagonal(variables: VariablesFE) -> scimba.xp.ndarray:
    """Row-sum (lumped) mass diagonal, one scalar per node."""
    mesh = variables.mesh
    connectivity = variables.connectivity

    def local_row_sum(idx):
        w, x = mesh._local_weights_points(idx)  # (n_quad,), (n_quad, dim)
        phi_test = variables.test_basis(idx, x)[:, :, 0]  # (n_quad, nb_basis)
        phi_trial_sum = scimba.xp.sum(variables.trial_basis(idx, x)[:, :, 0], axis=1)
        return scimba.xp.einsum("q,qi->i", w * phi_trial_sum, phi_test)  # (nb_basis,)

    local = scimba.vmap(local_row_sum)(scimba.xp.arange(mesh.n_cells_total))
    lumped = scimba.at(scimba.xp.zeros(variables.n_nodes_total))[
        connectivity.reshape(-1)
    ].add(local.reshape(-1))
    return lumped[:, None]


def _solve_lumped_explicit_stage(
    scheme: EllipticFEschemeMonoSpace, lumped_mass: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Solve ``mass(u, v) = linear_form(v)`` with ``mass`` replaced by its lump."""
    variables = scheme.variables
    zeros = scimba.xp.zeros_like(variables.dofsl)
    cells = scimba.xp.arange(variables.mesh.n_cells_total)
    _, l_rows = scimba.vmap(
        lambda c: EllipticFEschemeMonoSpace._assembly_local_volume_cell_pure(
            scheme, zeros, c
        )
    )(cells)  # (n_cells, nb_basis, out_dim)
    rhs = scimba.at(scimba.xp.zeros_like(variables.dofsl))[
        variables.connectivity.reshape(-1)
    ].add(l_rows.reshape(-1, variables.dofsl.shape[1]))
    return _lift_dirichlet(scheme, rhs / lumped_mass)


class _RKStageWeakForm(AbstractWeakForm):
    """The weak form solved for one Runge-Kutta stage's unknown ``U_i``.

    ``mass(U_i, v) + a_ii dt a(U_i, v) = mass(u_n, v) + a_ii dt l(v, t_i)
    - dt sum_j w_j (a(U_j, v) - l(v, t_j))``, the known ``U_j`` read as fields.

    Args:
        spatial_weak_form_i: The spatial weak form at ``t_i`` (unused if ``a_ii == 0``).
        variables: The FE space, shared by every stage.
        u_n_dofsl: DOFs of ``u_n``.
        known: ``(weight, dofsl_j, spatial_weak_form_j)`` of the known stages.
        a_ii: The (possibly zero) diagonal coefficient of this stage.
        dt: The time step.
        mass_weights: Per-component weights of the mass pairing, or ``None``;
            an entry may be a float or a callable ``x -> scalar`` (a field).
        l2_pairing: Pair with the L2 product even if the spatial form has a
            ``mass_form`` (the projection of an initial condition).
    """

    #: A leaf: another time step runs the same executable.
    dt: Any = dynamic()
    #: Only the known data (:meth:`known_form`).
    known_only: bool = False

    def __init__(
        self,
        spatial_weak_form_i: AbstractWeakForm,
        variables: VariablesFE,
        u_n_dofsl: scimba.xp.ndarray,
        known: list[tuple[float, scimba.xp.ndarray, AbstractWeakForm]],
        a_ii: float,
        dt: float,
        mass_weights: tuple | None = None,
        l2_pairing: bool = False,
    ):
        super().__init__(dim=spatial_weak_form_i.dim)
        self.spatial_weak_form_i = spatial_weak_form_i
        self.variables = variables
        self.u_n_dofsl = u_n_dofsl
        self.known_weights = [float(w) for w, _, _ in known]
        self.known_dofsl = [d for _, d, _ in known]
        self.known_spatial_forms = [f for _, _, f in known]
        self.a_ii = float(a_ii)
        self.dt = dt
        self.mass_weights = None if mass_weights is None else tuple(mass_weights)
        self.l2_pairing = bool(l2_pairing)

    def _known_field(self, dofsl: scimba.xp.ndarray):
        """An already-solved stage as a function of ``x``, through ``known_field``."""
        return self.known_field(self.variables, dofsl)

    def _mass(self, u, v):
        """The mass pairing of the unknown(s) with the test function(s)."""
        if (
            not self.l2_pairing
            and getattr(self.spatial_weak_form_i, "mass_form", None) is not None
        ):
            spatial = self._inner(
                self.spatial_weak_form_i, lambda st: st.spatial_weak_form_i
            )
            return spatial.mass_form(u, v)
        return _mass_form(u, v, self.mass_weights)

    def _inner(self, form: AbstractWeakForm, path: Callable) -> AbstractWeakForm:
        """``form`` reading its fields through this stage's accessor, then ``path``."""
        outer = getattr(self, "_current_pde_accessor", None)
        if outer is None:
            return form
        return form._with_accessor(lambda f: f, lambda pytree: path(outer(pytree)))

    def bilinear_form(self, u, v):
        mass = self._mass(u, v)
        if self.known_only:
            return 0.0 * mass
        if self.a_ii == 0.0:
            return mass
        spatial = self._inner(
            self.spatial_weak_form_i, lambda st: st.spatial_weak_form_i
        )
        return mass + self.a_ii * self.dt * spatial.bilinear_form(u, v)

    def known_form(self) -> "_RKStageWeakForm":
        """The known data alone (``u_n`` and the known stages) as a form.

        Its residual is minus the load of :attr:`EllipticFEscheme.load`, whatever the
        DOFs.

        Returns:
            The form.
        """
        form = copy.copy(self)
        form.known_only = True
        return form

    def level_form(self) -> "_RKStageWeakForm":
        """This stage on a coarse level: its operator, without the known data.

        ``u_n`` and the known stages live on the fine space. A linear cycle
        reads the operator alone; a FAS coarse level solves ``F_H(v) =
        F_H(R u) + R r``, where any source cancels.

        Returns:
            The stage form whose ``u_n`` is zero, with no known stage.
        """
        form = copy.copy(self)
        form.u_n_dofsl = None
        form.known_weights, form.known_dofsl = [], []
        form.known_spatial_forms = []
        return form

    def linear_form(self, v):
        if self.u_n_dofsl is None:
            spatial = self._inner(
                self.spatial_weak_form_i, lambda st: st.spatial_weak_form_i
            )
            return self.a_ii * self.dt * spatial.linear_form(v)
        total = self._mass(self._known_field(self.u_n_dofsl), v)
        if self.a_ii != 0.0 and not self.known_only:
            spatial = self._inner(
                self.spatial_weak_form_i, lambda st: st.spatial_weak_form_i
            )
            total = total + self.a_ii * self.dt * spatial.linear_form(v)
        for j, (w, dofsl_j, swf_j) in enumerate(
            zip(self.known_weights, self.known_dofsl, self.known_spatial_forms)
        ):
            swf_j = self._inner(swf_j, lambda st, j=j: st.known_spatial_forms[j])
            u_j = self._known_field(dofsl_j)
            res_j = swf_j.bilinear_form(u_j, v) - swf_j.linear_form(v)
            total = total - self.dt * w * res_j
        return total


def _is_vector_element(space: Any) -> bool:
    """A space whose DOFs are scalar moments of vector shape functions (RT, Nedelec)."""
    return getattr(space.trial_basis, "dof_layout", None) is not None


def _value_width(space: Any) -> int:
    """Components of a space's values: a vector element has fewer DOFs per entity."""
    if _is_vector_element(space):
        return int(space.trial_basis.out_dim) * int(getattr(space, "n_fields", 1))
    return int(space.dofsl.shape[1])


def _split_flat(spaces: list, dofsl: scimba.xp.ndarray) -> list:
    """The flat DOF vector of several spaces, back into one array per space."""
    out, start = [], 0
    for space in spaces:
        shape = tuple(space.dofsl.shape)
        size = math.prod(shape)
        out.append(dofsl[start : start + size].reshape(shape))
        start += size
    return out


class _RKStageWeakFormMultiSpace(_RKStageWeakForm):
    """The stage weak form on several spaces, the DOFs one flat vector.

    ``variables`` is the list of the spaces. The unknown and the test function
    are lists (one entry per space), as an ``EllipticFEscheme`` on several
    spaces hands them; the mass pairs each space with its own test function,
    the spatial form is the user's multi-space form.
    """

    def _known_field(self, dofsl: scimba.xp.ndarray):
        """An already-solved stage, one function per space."""
        return [
            self.known_field(space, part)
            for space, part in zip(self.variables, _split_flat(self.variables, dofsl))
        ]

    def _mass(self, u, v):
        widths = [int(space.dofsl.shape[1]) for space in self.variables]
        weights, start = [], 0
        for width in widths:
            weights.append(
                None
                if self.mass_weights is None
                else self.mass_weights[start : start + width]
            )
            start += width
        terms = []
        for space, ui, vi, wi in zip(self.variables, u, v, weights):
            if _is_vector_element(space):
                # One row per (scalar) DOF: the pairing u . w, as an RT/Nedelec form.
                term = ui.dot(vi)
                if wi is None:
                    terms.append(term)
                else:
                    dim = ui.dims["x"]
                    terms.append(term * _weight_factor(wi[0], dim))
            else:
                terms.append(_mass_form(ui, vi, wi))
        return ParamVecFunction.cat(terms)


class _FESpaces(ScimbaPytree):
    """Several FE spaces seen as one state, for the time loop.

    The state is every space's DOFs flattened and concatenated in order, the layout of a
    multi-space ``EllipticFEscheme`` (``_concat_dofs``).

    Args:
        spaces: The ``VariablesFE`` of each space, on one refinement of one domain.
    """

    def __init__(self, spaces: list):
        self.spaces = list(spaces)

    @property
    def dofsl(self) -> scimba.xp.ndarray:
        """All DOFs, flat."""
        return scimba.xp.concatenate([space.dofsl.reshape(-1) for space in self.spaces])

    @dofsl.setter
    def dofsl(self, value: scimba.xp.ndarray) -> None:
        for space, part in zip(self.spaces, _split_flat(self.spaces, value)):
            space.dofsl = part

    def project_jit(self, f: Callable) -> None:
        """Project ``f`` (batched, all components) space by space.

        Each space receives its own components.

        Args:
            f: ``(n, dim) -> (n, total components)``; a vector element takes as many
                components as its values have (3 for a field on a surface).
        """
        start = 0
        for space in self.spaces:
            width = _value_width(space)
            space.project_jit(lambda x, a=start, b=start + width: f(x)[:, a:b])
            start += width


@scimba.jit
def _stage_jvp(scheme_pytree: Any, dofsl: scimba.xp.ndarray, v: scimba.xp.ndarray):
    """The stage operator's action ``J v``, matrix-free."""
    return scimba.jvp(
        lambda z: type(scheme_pytree)._assembly_scheme_pure(scheme_pytree, z),
        (dofsl,),
        (v,),
    )[1]


def stage_scheme(
    spatial_weak_form: AbstractWeakForm,
    variables: VariablesFE,
    a_ii: float,
    dt: float,
    dirichlet: Callable | None = None,
    mass_weights: tuple | None = None,
) -> EllipticFEschemeMonoSpace:
    """The stationary scheme ``mass + a_ii dt a`` of one Runge-Kutta stage.

    A probe (no stage is advanced), valid for the whole run at fixed ``dt`` and
    ``a_ii``; ``a_ii = 0`` gives the mass operator.

    Args:
        spatial_weak_form: The spatial weak form given to :class:`TimeDiscreteFEscheme`.
        variables: The FE space the stage is solved on.
        a_ii: The tableau's diagonal coefficient for this stage.
        dt: The time step.
        dirichlet: The Dirichlet datum ``x -> g``, or None.
        mass_weights: Per-component weights of the mass pairing, as given to the scheme.

    Returns:
        The :class:`EllipticFEschemeMonoSpace` for that stage operator.
    """
    stage_weak_form = _RKStageWeakForm(
        spatial_weak_form_i=spatial_weak_form,
        variables=variables,
        u_n_dofsl=scimba.xp.zeros_like(variables.dofsl),
        known=[],
        a_ii=a_ii,
        dt=dt,
        mass_weights=mass_weights,
    )
    stage_pde = AbstractPhysicalWeakModel.from_weak_form(
        stage_weak_form, dirichlet=dirichlet
    )
    return EllipticFEschemeMonoSpace(stage_pde, variables)


def stage_coefficients(scheme: Any, *names: str) -> tuple:
    """``a_ii dt`` of a stage scheme, and fields of its spatial weak form.

    What a block preconditioner reads off the stage being solved (its factors
    then follow the time step and the parameters of a batch):
    ``stage_coefficients(scheme, "viscosity")``.

    Args:
        scheme: The stage scheme handed to the solver.
        *names: Attributes of the spatial weak form.

    Returns:
        ``(a_ii dt, field, ...)``.
    """
    form = scheme.pde.weak_forms["main"]
    spatial = form.spatial_weak_form_i
    return (form.a_ii * form.dt, *(getattr(spatial, name) for name in names))


class TimeDiscreteFEscheme(TimeDiscreteGalerkinScheme):
    """Time-steps a CG-FEM spatial weak form with an explicit or implicit RK method.

    Args:
        spatial_weak_form_factory: See :class:`TimeDiscreteGalerkinScheme`.
        variables: The FE space (mesh + basis), shared by every stage.
        butcher_tableau: See :class:`TimeDiscreteGalerkinScheme`.
        dt: The fixed time step.
        dirichlet: The Dirichlet datum ``x -> g`` on the whole boundary, or one per
            side, ``{side: x -> g}`` (the keys of a physical model's boundary
            conditions, ``"<space>/<side>"`` with several spaces), imposed
            strongly at every stage.
        dirichlet_factory: The same at each time, ``t -> (x -> g)`` or
            ``t -> {side: x -> g}``; exclusive with ``dirichlet``.
        mass_lumping: Solve the stages with ``a_ii == 0`` on the row-sum lumped
            mass; it changes the scheme's accuracy, hence off by default.
        stage_transforms: See :class:`TimeDiscreteGalerkinScheme`.
        linearization: ``"blocks"`` (default, also for ``None``) or ``"jvp"``,
            for every stage scheme.
        linear_operator: Declares that ``a(u, v)`` does not depend on ``u`` (not
            checked: a wrong declaration solves the wrong system). ``"blocks"`` only.
        mass_weights: One weight per component, ``None`` for all ones; ``0``
            makes a component algebraic and is refused on an explicit stage.
            A weight may also be a callable ``x -> scalar`` (a field, e.g. a
            porosity), giving the field-weighted mass pairing on that
            component; a constant callable is equivalent to the float.
        jacobian_steps: Time steps between two looks at the stage operator
            (``1``: assemble at every step).
        jacobian_tol: At a look, reassemble only if the kept operator drifted
            past this (``0``: always).
        jacobian_newton: Newton iterations on the kept operator before a fresh
            one within a stage (``0``: never refresh).
        solver: The stage solver; ``NewtonKrylov()`` by default.
        verbose: Print each stage solve's iterations.
        **options: Deprecated flat settings of the default solver
            (``max_iter``, ``tol``, ``matrix_free``...): pass ``solver=`` instead.

    Raises:
        ValueError: If ``mass_weights`` is combined with ``mass_lumping``.
    """

    #: Stored operators of ``linearization="blocks"``, dynamic for a stable treedef.
    _mass_blocks: Any = dynamic()
    _linear_store: Any = dynamic()
    #: Pinned stage operators of ``jacobian_steps > 1``, one per implicit ``a_ii``.
    _pinned_stage_blocks: Any = dynamic()

    def __init__(
        self,
        spatial_weak_form_factory: AbstractWeakForm
        | Callable[[float], AbstractWeakForm],
        variables: VariablesFE,
        butcher_tableau: ButcherTableau,
        dt: float,
        dirichlet: Callable | None = None,
        dirichlet_factory: Callable[[float], Callable] | None = None,
        mass_lumping: bool = False,
        stage_transforms: dict | None = None,
        linearization: str | None = None,
        linear_operator: bool = False,
        mass_weights: tuple | None = None,
        jacobian_steps: int = 1,
        jacobian_tol: float = 0.0,
        jacobian_newton: int = 0,
        solver: Any = None,
        verbose: bool = False,
        **options: Any,
    ):
        if isinstance(dirichlet, dict):
            # hashable, compared by value: static data of the scheme
            dirichlet = tuple(dirichlet.items())
        # stage_transforms is named so that **options cannot swallow it.
        super().__init__(
            spatial_weak_form_factory,
            variables,
            butcher_tableau,
            dt,
            dirichlet=dirichlet,
            dirichlet_factory=dirichlet_factory,
            stage_transforms=stage_transforms,
        )
        self._hold_solver(
            deprecated_solver_options(type(self).__name__, solver, options)
        )
        self.verbose = verbose
        self.mass_lumping = mass_lumping
        if linearization is None:
            linearization = tensor_assembly.default_linearization(variables, None)
        self.linearization = linearization
        self.linear_operator = linear_operator
        self.mass_weights = None if mass_weights is None else tuple(mass_weights)
        if self.mass_weights is not None and self.mass_lumping:
            raise ValueError("mass_weights and mass_lumping cannot be combined")
        if self.mass_lumping and _has_mass_form(spatial_weak_form_factory):
            raise ValueError(
                "mass_lumping lumps the L2 mass; this weak form defines its own "
                "mass_form, which the lumped diagonal would ignore"
            )
        self.jacobian_steps = int(jacobian_steps)
        self.jacobian_tol = float(jacobian_tol)
        self.jacobian_newton = int(jacobian_newton)
        if self.jacobian_steps < 1:
            raise ValueError(
                f"jacobian_steps must be at least 1, got {jacobian_steps}."
            )
        if self.jacobian_steps > 1 and self.linearization != "blocks":
            raise ValueError(
                "jacobian_steps > 1 needs linearization='blocks': there is no "
                "assembled operator to keep otherwise."
            )
        if self.jacobian_newton < 0:
            raise ValueError(
                f"jacobian_newton must not be negative, got {jacobian_newton}."
            )
        self._pinned_stage_blocks = None
        self._lumped_mass_cache: scimba.xp.ndarray | None = None
        # Mass blocks from `_before_solve`; `None` until then keeps the treedef.
        self._mass_blocks = None
        # Raw M, A and source of a linear autonomous problem, assembled once.
        self._linear_store = None
        # Template stage scheme the others copy (see `_elliptic_scheme`), built
        # now, while everything is concrete: a scheme first solved inside a
        # trace (an optimiser's step) could not prepare it (see the NOTES).
        self._bnd_geometry_cache: StaticRef | None = None
        self._stage_scheme_at(0.0, self.variables.dofsl, 0.0)

    #: The weak form of one stage (see :class:`_RKStageWeakForm`).
    _STAGE_FORM = _RKStageWeakForm

    #: Assemble a stage's known data once (its load), not at every residual.
    SEPARATE_LOAD = True

    def _algebraic_dofs(self) -> np.ndarray | None:
        """The mask of the components of mass weight 0, in the layout of the DOFs."""
        if self.mass_weights is None or 0.0 not in self.mass_weights:
            return None
        zero = np.array([w == 0.0 for w in self.mass_weights])
        return np.broadcast_to(zero, tuple(self.variables.dofsl.shape))

    def _known_load(self, stage_form: _RKStageWeakForm) -> scimba.xp.ndarray:
        """The load of a stage's known data, in the residual's flat layout."""
        scheme = self._elliptic_scheme(self._stage_model(stage_form.known_form(), None))
        zeros = scimba.xp.zeros_like(stage_form.u_n_dofsl)
        return -type(scheme)._assembly_scheme_pure(scheme, zeros).reshape(-1)

    # -- What depends on the number of spaces (see TimeDiscreteFEschemeMultiSpace) --

    def _stage_spaces(self) -> Any:
        """The space(s) the stage form reads its known fields on."""
        return self.variables

    def _make_elliptic(self, stage_pde: AbstractPhysicalWeakModel) -> Any:
        """A stationary scheme for one stage."""
        return EllipticFEschemeMonoSpace(
            stage_pde,
            self.variables,
            linearization=self.linearization,
        )

    def _attach_spaces(self, scheme: Any) -> None:
        """Point a copied stage scheme at this scheme's space(s)."""
        scheme.variables = self.variables

    @staticmethod
    def _scheme_dofs(scheme: Any) -> scimba.xp.ndarray:
        """The DOFs a solved stage scheme holds, in the time loop's layout."""
        return scheme.variables.dofsl

    @staticmethod
    def _lift(scheme: Any, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``dofsl`` with the Dirichlet data substituted."""
        return _lift_dirichlet(scheme, dofsl)

    def _stage_model(
        self, form: AbstractWeakForm, dirichlet: Callable | None
    ) -> AbstractPhysicalWeakModel:
        """The model of one stage: ``form``, and ``dirichlet`` (whole or per side)."""
        if not isinstance(dirichlet, (dict, tuple)):
            return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=dirichlet)
        model = AbstractPhysicalWeakModel.from_weak_form(form)
        for side, datum in dict(dirichlet).items():
            model.add_boundary_condition(side, Dirichlet(datum))
        return model

    def _solve_scheme(self, scheme: Any, initial: scimba.xp.ndarray) -> Any:
        """Solve a stage scheme from ``initial``; its DOFs in the loop's layout."""
        solved, report = type(scheme).solve(
            scheme,
            dofsl_init=initial,
            solver=self.stage_solver,
            verbose=self.verbose,
            return_report=True,
        )
        self._keep_report(report)
        return self._scheme_dofs(solved)

    def _keep_report(self, report: Any) -> None:
        """Hand a stage solve's report to the observed step, if there is one."""
        if self._stage_reports is not None:
            self._stage_reports.append(report)

    def stage_probe(self, t: float = 0.0, dofsl: Any = None) -> Any:
        """The stationary scheme of the first implicit stage, without known stage.

        For a preconditioner or a hierarchy set up once (the levels of a FAS
        cycle): no stage is advanced.

        Args:
            t: The time at which the form's and the Dirichlet data are read.
            dofsl: The DOFs of ``u_n``; zero by default.

        Returns:
            The stage scheme.
        """
        bt = self.butcher_tableau
        a_ii = next(
            float(bt.compute_a_imp_ii(stage))
            for stage in range(1, bt.n_stages + 1)
            if float(bt.compute_a_imp_ii(stage)) != 0.0
        )
        dofsl = scimba.xp.zeros_like(self.variables.dofsl) if dofsl is None else dofsl
        return self._stage_scheme_at(t, dofsl, a_ii)

    def reaction(
        self, dofsl: scimba.xp.ndarray, rate: scimba.xp.ndarray, t: float
    ) -> scimba.xp.ndarray:
        """``M rate + A(u) - l(t)``, no Dirichlet condition imposed.

        Zero on the free rows of a solved step (``StepRecord.dofsl``,
        ``StepRecord.rate``); on the constrained ones, the reaction of the
        constraint: summed over an obstacle's DOFs, the force the obstacle exerts
        on the fluid, the inertia term included.

        Args:
            dofsl: DOFs of ``u`` at ``t``.
            rate: DOFs of ``d_t u`` at ``t``.
            t: The time at which the form's data are read.

        Returns:
            The residual, in the layout of the DOFs.
        """
        # the stage form with dt = a_ii = 1 around u - rate: M rate + A(u) - l
        form = self._STAGE_FORM(
            spatial_weak_form_i=self.spatial_weak_form_factory(t),
            variables=self._stage_spaces(),
            u_n_dofsl=dofsl - rate,
            known=[],
            a_ii=1.0,
            dt=scimba.xp.ones_like(self.dt),
            mass_weights=self.mass_weights,
        )
        scheme = self._elliptic_scheme(self._stage_model(form, None))
        return type(scheme)._assembly_scheme_pure(scheme, dofsl)

    def _stage_data(self, t: float, ctx: None) -> AbstractWeakForm:
        """The spatial weak form at time ``t``."""
        return self.spatial_weak_form_factory(t)

    def initialize(self, u0: Callable, t0: float = 0.0) -> scimba.xp.ndarray:
        """``u0`` projected with ``u_h = g(t0)`` on the Dirichlet DOFs.

        Interior DOFs solve ``M_II u_I = b_I - M_IB g_B``.

        Args:
            u0: The initial condition, pointwise ``x -> value``.
            t0: The initial time, at which the Dirichlet datum is read.

        Returns:
            The DOFs of the projection (also left on ``self.variables.dofsl``).
        """
        dofsl = super().initialize(u0)
        if self.dirichlet_factory is None:
            return dofsl
        # No mass_weights and the L2 pairing: algebraic components are
        # projected too, also under a form's own (possibly degenerate) mass.
        projection = self._STAGE_FORM(
            spatial_weak_form_i=self.spatial_weak_form_factory(t0),
            variables=self._stage_spaces(),
            u_n_dofsl=dofsl,
            known=[],
            a_ii=0.0,
            dt=self.dt,
            l2_pairing=True,
        )
        scheme = self._elliptic_scheme(
            self._stage_model(projection, self.dirichlet_factory(t0))
        )
        # Without the stage preconditioner: it is built for the stage operator,
        # and applied to this mass it can diverge (a block Schur sweep did).
        solved = type(scheme).solve(
            scheme, dofsl_init=dofsl, solver=self.solver, verbose=self.verbose
        )
        self.variables.dofsl = self._scheme_dofs(solved)
        return self.variables.dofsl

    def _elliptic_scheme(
        self, stage_pde: AbstractPhysicalWeakModel
    ) -> EllipticFEschemeMonoSpace:
        """Build the per-stage scheme as a copy of a cached template."""
        if self._bnd_geometry_cache is None:
            self._bnd_geometry_cache = StaticRef(self._make_template(stage_pde))
        scheme = copy.copy(self._bnd_geometry_cache.value)
        scheme.pde = stage_pde
        self._attach_spaces(scheme)
        scheme.stored_blocks = None
        scheme.stored_residual = None
        scheme.load = None
        return scheme

    def _make_template(self, stage_pde: AbstractPhysicalWeakModel) -> Any:
        """The stage scheme every stage copies: concrete, and prepared."""
        stage_pde = self._template_stage_pde(stage_pde)
        with scimba.ensure_compile_time_eval():
            template = self._make_elliptic(stand_in(stage_pde))
        return prepared_now(template)

    def _template_stage_pde(
        self, stage_pde: AbstractPhysicalWeakModel
    ) -> AbstractPhysicalWeakModel:
        """The model of the first implicit stage at ``t = 0``, else ``stage_pde``."""
        bt = self.butcher_tableau
        implicit = [
            float(bt.compute_a_imp_ii(stage))
            for stage in range(1, bt.n_stages + 1)
            if self.is_implicit and float(bt.compute_a_imp_ii(stage)) != 0.0
        ]
        if not implicit:
            return stage_pde
        dirichlet = self.dirichlet_factory(0.0) if self.dirichlet_factory else None
        return self._stage_model(
            self._STAGE_FORM(
                spatial_weak_form_i=self.spatial_weak_form_factory(0.0),
                variables=self._stage_spaces(),
                u_n_dofsl=self.variables.dofsl,
                known=[],
                a_ii=implicit[0],
                dt=self.dt,
                mass_weights=self.mass_weights,
            ),
            dirichlet,
        )

    def _solve_stage(
        self,
        known: list[tuple[float, scimba.xp.ndarray, AbstractWeakForm]],
        dofsl_n: scimba.xp.ndarray,
        a_ii: float,
        t_i: float,
        data_i: AbstractWeakForm,
        ctx: None,
        guess: scimba.xp.ndarray | None = None,
        adjoint_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        if a_ii == 0.0 and self.mass_weights is not None and 0.0 in self.mass_weights:
            raise ValueError(
                "an algebraic component (mass weight 0) cannot be advanced by an "
                "explicit stage: use an implicit tableau (implicit Euler, "
                "Crank-Nicolson, a DIRK)"
            )
        stage_weak_form = self._STAGE_FORM(
            spatial_weak_form_i=data_i,
            variables=self._stage_spaces(),
            u_n_dofsl=dofsl_n,
            known=known,
            a_ii=a_ii,
            dt=self.dt,
            mass_weights=self.mass_weights,
        )
        dirichlet = self.dirichlet_factory(t_i) if self.dirichlet_factory else None
        load = None
        if self.SEPARATE_LOAD and a_ii != 0.0 and self._linear_store is None:
            load = self._known_load(stage_weak_form)
            stage_weak_form = stage_weak_form.level_form()
        stage_pde = self._stage_model(stage_weak_form, dirichlet)
        scheme = self._elliptic_scheme(stage_pde)
        scheme.load = load
        pinned = (
            None
            if self._pinned_stage_blocks is None
            else self._pinned_stage_blocks.get(a_ii)
        )
        if pinned is not None:
            # Kept iteration matrix: the stage assembles its residual only.
            scheme.stored_blocks = pinned
        if self._linear_store is not None:
            self._pin_affine_stage(scheme, known, dofsl_n, a_ii)
        elif self._mass_blocks is not None and a_ii == 0.0:
            scheme.stored_blocks = self._mass_blocks
        if self.mass_lumping and a_ii == 0.0:
            if self._lumped_mass_cache is None:
                self._lumped_mass_cache = _lumped_mass_diagonal(self.variables)
            return _solve_lumped_explicit_stage(scheme, self._lumped_mass_cache)
        # A predicted guess is lifted onto the Dirichlet data before the solve.
        initial = dofsl_n if guess is None else self._lift(scheme, guess)
        if pinned is None or self.jacobian_newton <= 0:
            if adjoint_init is not None:
                dofsl, report = type(scheme).solve_pure(
                    scheme,
                    dofsl_init=initial,
                    adjoint_init=adjoint_init,
                    solver=self.stage_solver,
                )
                self._keep_report(report)
                return dofsl
            return self._solve_scheme(scheme, initial)
        return self._solve_stage_with_refresh(scheme, stage_pde, initial)

    def _pin_affine_stage(
        self,
        scheme: EllipticFEschemeMonoSpace,
        known: list,
        dofsl_n: scimba.xp.ndarray,
        a_ii: float,
    ) -> None:
        """Write the stage's operator and residual-at-zero onto ``scheme``."""
        store = self._linear_store
        zeros = scimba.xp.zeros_like(dofsl_n)
        offset = _lift_dirichlet(scheme, zeros)
        slope = _lift_dirichlet(scheme, scimba.xp.ones_like(dofsl_n)) - offset
        connectivity = scheme.variables.connectivity
        raw = EllipticFEschemeMonoSpace._raw_block_apply
        # `M + a dt A` is composed in `_before_solve`, once per distinct a_ii.
        stage = store["stages"][float(a_ii)]
        # J's columns see the lifted unknown: offset + slope * U (slope = 1
        # without Dirichlet data: the stored stage blocks themselves, not a
        # copy of their size per stage)
        constrained = any(
            isinstance(c, Dirichlet) for c in scheme.pde.boundary_conditions.values()
        )
        scheme.stored_blocks = (
            stage * slope[connectivity][:, None, None, :, :] if constrained else stage
        )
        at_zero = (
            raw(scheme, stage, offset)
            - raw(scheme, store["M"], dofsl_n)
            - (a_ii * self.dt) * store["b"]
        )
        for weight, dofsl_j, _form in known:
            at_zero = at_zero + (self.dt * weight) * (
                raw(scheme, store["A"], dofsl_j) - store["b"]
            )
        # The constrained rows at U = 0, by name (see `boundary_scale`).
        scale = scheme.boundary_scale
        for name, constraint in scheme.pde.boundary_conditions.items():
            if not isinstance(constraint, Dirichlet):
                continue
            bnd, positions = scheme._boundary_nodes(name)
            values = scheme.variables.dirichlet_trace_values(
                constraint.value, positions, indices=bnd
            )
            s_name = scale[name]
            at_zero = scimba.at(at_zero)[bnd].set(
                s_name * (0.0 - values) + (1.0 - s_name) * at_zero[bnd]
            )
        scheme.stored_residual = at_zero

    def _jacobian_drift(
        self, scheme: EllipticFEschemeMonoSpace, blocks: Any, dofsl: scimba.xp.ndarray
    ) -> float:
        """How far the kept operator has drifted, from one matrix-free product."""
        key = scimba.random.key(0)
        v = scimba.random.normal(key, dofsl.shape)

        exact = _stage_jvp(scheme, dofsl, v).reshape(dofsl.shape)
        kept = type(scheme)._block_apply(scheme, blocks, v)
        return float(scimba.xp.linalg.norm(exact - kept) / scimba.xp.linalg.norm(exact))

    def _refresh_stage_jacobian(self, dofsl: scimba.xp.ndarray, t: float) -> None:
        """Assemble the implicit stages' operators at ``dofsl``, and keep them."""
        bt = self.butcher_tableau
        coefficients = sorted(
            {
                float(bt.compute_a_imp_ii(stage))
                for stage in range(1, bt.n_stages + 1)
                if float(bt.compute_a_imp_ii(stage)) != 0.0
            }
        )
        spatial = self.spatial_weak_form_factory(t)
        dirichlet = self.dirichlet_factory(t) if self.dirichlet_factory else None
        kept = self._pinned_stage_blocks or {}
        blocks = {}
        for a_ii in coefficients:
            # The operator of `stage_scheme`, on this scheme's space(s).
            scheme = self._elliptic_scheme(
                self._stage_model(
                    self._STAGE_FORM(
                        spatial_weak_form_i=spatial,
                        variables=self._stage_spaces(),
                        u_n_dofsl=scimba.xp.zeros_like(dofsl),
                        known=[],
                        a_ii=a_ii,
                        dt=self.dt,
                        mass_weights=self.mass_weights,
                    ),
                    dirichlet,
                )
            )
            assemble = type(scheme)._make_linearisation_blocks_fn()
            old = kept.get(a_ii)
            if (
                old is not None
                and self.jacobian_tol > 0.0
                and self._jacobian_drift(scheme, old, dofsl) <= self.jacobian_tol
            ):
                blocks[a_ii] = old
                continue
            blocks[a_ii] = scimba.block_until_ready(assemble(scheme, dofsl)[0])
        self._pinned_stage_blocks = blocks

    def solve(
        self,
        dofsl_init: scimba.xp.ndarray,
        t0: float,
        nt: int,
        verbose: bool = False,
        no_tqdm: bool = False,
        keep_history: bool = True,
        observe: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, Any]:
        """Time-step, refreshing the kept iteration matrix every ``jacobian_steps``.

        Above 1 the loop runs as scans of ``jacobian_steps`` steps, each after one
        eager assembly; the residual stays exact, so only Newton's path changes.

        Args:
            dofsl_init: DOFs of the initial condition, at ``t0``.
            t0: Initial time.
            nt: Number of time steps.
            verbose: Print progress.
            no_tqdm: Disable the ``jax_tqdm`` progress bar.
            keep_history: Also return every intermediate state.
            observe: ``StepRecord -> pytree``, see the base class.

        Returns:
            ``(dofsl_final, history)``, as the base class returns them.
        """
        if self.jacobian_steps <= 1:
            return super().solve(
                dofsl_init, t0, nt, verbose, no_tqdm, keep_history, observe
            )
        dofsl, history, done = dofsl_init, [], 0
        # One host progress bar; the scan's own would print one per chunk.
        bar = None
        if not no_tqdm and not verbose:
            try:
                from tqdm import tqdm

                bar = tqdm(total=nt, desc=f"Running for {nt} iterations")
            except ImportError:
                bar = None
        while done < nt:
            n = min(self.jacobian_steps, nt - done)
            self._refresh_stage_jacobian(dofsl, t0 + done * self.dt)
            dofsl, tail = super().solve(
                dofsl, t0 + done * self.dt, n, verbose, True, keep_history, observe
            )
            if tail is not None:
                history.append(tail)
            done += n
            if bar is not None:
                bar.update(n)
        if bar is not None:
            bar.close()
        if not history:
            return dofsl, None
        return dofsl, scimba.tree.map(
            lambda *parts: scimba.xp.concatenate(parts), *history
        )

    def _solve_stage_with_refresh(
        self,
        scheme: EllipticFEschemeMonoSpace,
        stage_pde: AbstractPhysicalWeakModel,
        initial: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """``jacobian_newton`` steps on the kept operator, then a fresh one."""
        solver = self.stage_solver
        # the first round caps a copy of the solver
        short = dataclasses.replace(solver, max_iter=self.jacobian_newton)
        kept = type(scheme).solve(
            scheme, dofsl_init=initial, solver=short, verbose=self.verbose
        )
        dofsl = self._scheme_dofs(kept)
        fresh = self._elliptic_scheme(stage_pde)
        fresh.load = scheme.load
        residual = type(fresh)._assembly_scheme_pure(fresh, dofsl)
        return scimba.lax.cond(
            scimba.xp.linalg.norm(residual) <= solver.tol,
            lambda d: d,
            lambda d: self._scheme_dofs(
                type(fresh).solve(
                    fresh, dofsl_init=d, solver=solver, verbose=self.verbose
                )
            ),
            dofsl,
        )

    def _stage_scheme_at(
        self, t0: float, dofsl: scimba.xp.ndarray, a_ii: float
    ) -> EllipticFEschemeMonoSpace:
        """The stage scheme at ``t0`` from ``dofsl``, with no known stage."""
        stage_weak_form = self._STAGE_FORM(
            spatial_weak_form_i=self.spatial_weak_form_factory(t0),
            variables=self._stage_spaces(),
            u_n_dofsl=dofsl,
            known=[],
            a_ii=a_ii,
            dt=self.dt,
            mass_weights=self.mass_weights,
        )
        dirichlet = self.dirichlet_factory(t0) if self.dirichlet_factory else None
        return self._elliptic_scheme(self._stage_model(stage_weak_form, dirichlet))

    def _before_solve(self, dofsl_init: scimba.xp.ndarray, t0: float) -> None:
        """Warm the boundary-geometry and lumped-mass caches eagerly."""
        if self.mass_lumping and self._lumped_mass_cache is None:
            self._lumped_mass_cache = _lumped_mass_diagonal(self.variables)

        def stage_scheme_at(a_ii):
            return self._stage_scheme_at(t0, dofsl_init, a_ii)

        if self._bnd_geometry_cache is None:
            stage_scheme_at(0.0)
        autonomous = isinstance(self.spatial_weak_form_factory, _ConstantFactory)
        if (
            self.linearization == "blocks"
            and self.linear_operator
            and autonomous
            and self._linear_store is None
        ):
            # Linear autonomous: raw M, A and b (no Dirichlet), assembled once.
            zeros = scimba.xp.zeros_like(dofsl_init)
            spatial = self.spatial_weak_form_factory(t0)
            raw_stiffness = EllipticFEschemeMonoSpace(
                AbstractPhysicalWeakModel.from_weak_form(spatial),
                self.variables,
                linearization="blocks",
            )
            raw_mass = EllipticFEschemeMonoSpace(
                AbstractPhysicalWeakModel.from_weak_form(
                    _RKStageWeakForm(
                        spatial,
                        self.variables,
                        zeros,
                        [],
                        0.0,
                        self.dt,
                        mass_weights=self.mass_weights,
                    )
                ),
                self.variables,
                linearization="blocks",
            )
            assemble = EllipticFEschemeMonoSpace._make_element_matrices_fn()
            stiffness, minus_b = assemble(raw_stiffness, zeros)
            mass, _ = assemble(raw_mass, zeros)
            bt = self.butcher_tableau
            coefficients = {0.0}
            if self.is_implicit:
                stages = range(1, bt.n_stages + 1)
                coefficients |= {float(bt.compute_a_imp_ii(stage)) for stage in stages}
            self._linear_store = {
                "M": scimba.block_until_ready(mass),
                "A": scimba.block_until_ready(stiffness),
                "b": scimba.block_until_ready(-minus_b.reshape(zeros.shape)),
                # `M + a dt A` per distinct a_ii: an axpy on the blocks, once.
                # (a_ii = 0 is the mass itself: not a copy)
                "stages": {
                    a_ii: mass
                    if a_ii == 0.0
                    else scimba.block_until_ready(mass + (a_ii * self.dt) * stiffness)
                    for a_ii in sorted(coefficients)
                },
            }
        elif (
            self.linearization == "blocks"
            and self._linear_store is None
            and self._mass_blocks is None
        ):
            # Not affine: only the mass (explicit stages' operator) is stored.
            scheme = stage_scheme_at(0.0)
            blocks = type(scheme)._make_linearisation_blocks_fn()(
                scheme, scimba.xp.zeros_like(dofsl_init)
            )[0]
            self._mass_blocks = scimba.block_until_ready(blocks)


class TimeDiscreteFEschemeMultiSpace(TimeDiscreteFEscheme):
    """Time-steps a CG-FEM weak form whose variables live on several spaces.

    Each stage is solved by the multi-space :class:`EllipticFEscheme` (one
    basis per variable on one refinement, e.g. ``Q2`` velocity and ``Q1``
    pressure); this class only tells :class:`TimeDiscreteFEscheme` how to build
    and read that scheme. The weak form reads one function per space, as for
    ``EllipticFEscheme``. The state of the time loop is the flat vector of all
    spaces' DOFs, in order; ``mass_weights`` has one weight per component of
    all spaces, in the same order.

    Dirichlet data name the space and the side (``"0/inlet"``); a constraint such
    as ``div u = 0`` is an algebraic component (weight 0) and takes an implicit
    tableau, stiffly accurate for the pressure to be the one of ``t_{n+1}``.

    Not yet supported: mass lumping and a declared linear operator (each raises).

    Args:
        spatial_weak_form_factory: See :class:`TimeDiscreteFEscheme`.
        variables_list: One ``VariablesFE`` per space.
        butcher_tableau: See :class:`TimeDiscreteFEscheme`.
        dt: The fixed time step.
        **kwargs: The other arguments of :class:`TimeDiscreteFEscheme`.

    Raises:
        NotImplementedError: For mass lumping or ``linear_operator``.
    """

    _STAGE_FORM = _RKStageWeakFormMultiSpace

    def __init__(
        self,
        spatial_weak_form_factory: AbstractWeakForm
        | Callable[[float], AbstractWeakForm],
        variables_list: list,
        butcher_tableau: ButcherTableau,
        dt: float,
        **kwargs: Any,
    ):
        for name in ("mass_lumping", "linear_operator"):
            if kwargs.get(name):
                raise NotImplementedError(
                    f"{name} is not supported on several spaces yet."
                )
        super().__init__(
            spatial_weak_form_factory,
            _FESpaces(variables_list),
            butcher_tableau,
            dt,
            **kwargs,
        )

    def _stage_spaces(self) -> list:
        return self.variables.spaces

    def _algebraic_dofs(self) -> np.ndarray | None:
        if self.mass_weights is None or 0.0 not in self.mass_weights:
            return None
        masks, start = [], 0
        for space in self.variables.spaces:
            shape = tuple(space.dofsl.shape)
            weights = self.mass_weights[start : start + shape[1]]
            start += shape[1]
            zero = np.array([w == 0.0 for w in weights])
            masks.append(np.broadcast_to(zero, shape).reshape(-1))
        return np.concatenate(masks)

    def _make_elliptic(self, stage_pde: AbstractPhysicalWeakModel) -> EllipticFEscheme:
        return EllipticFEscheme(
            stage_pde,
            list(self.variables.spaces),
            linearization=self.linearization,
        )

    def _attach_spaces(self, scheme: EllipticFEscheme) -> None:
        # A NEW list: a shallow copy of the scheme shares the template's.
        scheme.variables_list = list(self.variables.spaces)

    @staticmethod
    def _scheme_dofs(scheme: EllipticFEscheme) -> scimba.xp.ndarray:
        return scheme._concat_dofs([space.dofsl for space in scheme.variables_list])

    @staticmethod
    def _lift(scheme: EllipticFEscheme, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scheme._concat_dofs(
            _lift_dirichlet_spaces(scheme, scheme._split_dofs(dofsl))
        )


class _ProjectionWeakForm(AbstractWeakForm):
    """``(u, v) = (u0, v)``: the L2 projection of ``u0`` as a weak form.

    Args:
        u0: The function, pointwise ``x -> value``.
        dim: The spatial dimension.
    """

    def __init__(self, u0: Callable, dim: int):
        super().__init__(dim=dim)
        self.u0 = u0

    def bilinear_form(self, u, v):
        return _mass_form(u, v)

    def linear_form(self, v):
        return _mass_form(self.get_fields()["u0"], v)


class _ContainerState(ScimbaPytree):
    """The time loop's state on a container: the global DOFs, the stage container.

    Args:
        container: The container every stage scheme copies (a pytree child,
            so its geometry is an argument of the compiled loop).
        dofsl: The global DOFs, flat.
    """

    def __init__(self, container: Any, dofsl: scimba.xp.ndarray):
        self.container = container
        self.dofsl = dofsl


class TimeDiscreteFEschemeContainer(TimeDiscreteFEscheme):
    """Time-steps a CG-FEM weak form on a conforming multi-patch container.

    Each stage is solved by a :class:`ConformingBlockStructuredFEscheme` on the
    patches of ``container`` (C^0 gluing or any extraction ``E``, C^1 included);
    the stages, tableaux and stage solves are those of
    :class:`TimeDiscreteFEscheme`. The state is the container's global DOF
    vector; the known stages are read on each patch as ``E_p g``
    (``container.known_space``). The patches must share one model, whose
    Dirichlet conditions name the Dirichlet sides: ``dirichlet`` /
    ``dirichlet_factory`` replace their data, else the model's data hold.

    Not yet supported: mass lumping, ``linear_operator``, ``jacobian_steps > 1``,
    boundary conditions other than Dirichlet, a learned geometry.

    Args:
        spatial_weak_form_factory: See :class:`TimeDiscreteFEscheme`.
        container: The :class:`ConformingBlockStructuredFEscheme`; its patches'
            spaces, scales and extraction are kept, its model is replaced.
        butcher_tableau: See :class:`TimeDiscreteFEscheme`.
        dt: The fixed time step.
        dirichlet: The Dirichlet datum ``x -> g`` on the model's Dirichlet sides.
        dirichlet_factory: ``t -> (x -> g)``, the same, time-dependent.
        **kwargs: The other arguments of :class:`TimeDiscreteFEscheme`.

    Raises:
        NotImplementedError: For what is not supported yet.
        ValueError: If the patches carry models of their own, or a datum is
            given without a Dirichlet side.
    """

    def __init__(
        self,
        spatial_weak_form_factory: AbstractWeakForm
        | Callable[[float], AbstractWeakForm],
        container: Any,
        butcher_tableau: ButcherTableau,
        dt: float,
        dirichlet: Callable | None = None,
        dirichlet_factory: Callable[[float], Callable] | None = None,
        **kwargs: Any,
    ):
        for name in ("mass_lumping", "linear_operator"):
            if kwargs.get(name):
                raise NotImplementedError(
                    f"{name} is not supported on a container yet."
                )
        if int(kwargs.get("jacobian_steps", 1)) > 1:
            raise NotImplementedError(
                "jacobian_steps > 1 is not supported on a container yet."
            )
        if getattr(container, "shared_pde", None) is None:
            raise ValueError(
                "the patches must share ONE model object: it names the Dirichlet "
                "sides of every patch (with boundary_scale choosing the physical "
                "ones), and each stage replaces it as a whole"
            )
        conditions = container.pde.boundary_conditions
        others = [n for n, c in conditions.items() if not isinstance(c, Dirichlet)]
        if others:
            raise NotImplementedError(
                f"boundary conditions {others}: only Dirichlet conditions are "
                "supported by the container time loop yet"
            )
        if (dirichlet is not None or dirichlet_factory is not None) and not conditions:
            raise ValueError(
                "a Dirichlet datum was given, but the patches' model names no "
                "Dirichlet side: add Dirichlet conditions on the physical sides"
            )
        self._conditions = StaticRef(dict(conditions))
        self._source = StaticRef(container)
        linearization = kwargs.pop("linearization", None) or container.linearization
        super().__init__(
            spatial_weak_form_factory,
            _ContainerState(container, scimba.xp.zeros(container.n_dofs)),
            butcher_tableau,
            dt,
            dirichlet=dirichlet,
            dirichlet_factory=dirichlet_factory,
            linearization=linearization,
            **kwargs,
        )

    #: The container's residual has no load yet: the stage form carries the data.
    SEPARATE_LOAD = False

    # -- The hooks of TimeDiscreteFEscheme ---------------------------------------

    def _stage_spaces(self) -> Any:
        return self.variables.container.known_space

    def _stage_model(
        self, form: AbstractWeakForm, dirichlet: Callable | None
    ) -> AbstractPhysicalWeakModel:
        """``form``, and the model's Dirichlet sides (``dirichlet`` as their datum)."""
        model = AbstractPhysicalWeakModel(dim=form.dim)
        model.add_weak_form("main", form)
        per_side = dict(dirichlet) if isinstance(dirichlet, (dict, tuple)) else None
        for name, condition in self._conditions.value.items():
            datum = dirichlet if per_side is None else per_side.get(name)
            model.add_boundary_condition(
                name, condition if datum is None else Dirichlet(datum)
            )
        return model

    def _make_elliptic(self, stage_pde: AbstractPhysicalWeakModel) -> Any:
        """The container on the source's patches, all reading ``stage_pde``."""
        from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (  # noqa: E501
            ConformingBlockStructuredFEscheme,
        )

        source = self._source.value
        patches = [
            EllipticFEschemeMonoSpace(
                stage_pde,
                patch.variables,
                boundary_scale=patch.boundary_scale,
                linearization=self.linearization,
                assembly=getattr(patch, "_assembly", None),
            )
            for patch in source.schemes
        ]
        return ConformingBlockStructuredFEscheme(
            source.block_mesh, patches, extraction=source.apply_extraction
        )

    def _make_template(self, stage_pde: AbstractPhysicalWeakModel) -> Any:
        """The stage container every stage copies, without a model."""
        stage_pde = self._template_stage_pde(stage_pde)
        with scimba.ensure_compile_time_eval():
            template = self._make_elliptic(stand_in(stage_pde))
        for patch in template.schemes:
            prepared_now(patch)
        template.shared_pde = None
        return template

    def _elliptic_scheme(self, stage_pde: AbstractPhysicalWeakModel) -> Any:
        """A copy of the stage container reading ``stage_pde``."""
        if self._bnd_geometry_cache is None:
            template = self._make_template(stage_pde)
            self._bnd_geometry_cache = StaticRef(template)
            self.variables.container = template
        scheme = copy.copy(self.variables.container)
        scheme.shared_pde = stage_pde
        return scheme

    def _attach_spaces(self, scheme: Any) -> None:
        """Nothing: the stage container is a copy of the state's."""

    @staticmethod
    def _scheme_dofs(scheme: Any) -> scimba.xp.ndarray:
        return scheme.gather_global()

    @staticmethod
    def _lift(scheme: Any, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        values = scimba.xp.reshape(dofsl, (scheme.n_nodes_global, scheme.out_dim))
        return type(scheme)._lift_global(scheme, values).reshape(dofsl.shape)

    def _solve_scheme(self, scheme: Any, initial: scimba.xp.ndarray) -> Any:
        """The container's solve from ``initial``, without storing."""
        dofsl, report = type(scheme).solve_pure(
            scheme, dofsl_init=initial, solver=self.stage_solver
        )
        self._keep_report(report)
        return dofsl

    def _before_solve(self, dofsl_init: scimba.xp.ndarray, t0: float) -> None:
        """Nothing to warm: the stage container was built with the scheme."""

    def initialize(self, u0: Callable, t0: float = 0.0) -> scimba.xp.ndarray:
        """The L2 projection of ``u0`` onto the container's space, constrained.

        One solve of ``(U, v) = (u0, v)`` with ``U = g(t0)`` on the Dirichlet
        DOFs (the model's data without ``dirichlet``/``dirichlet_factory``).

        Args:
            u0: The initial condition, pointwise ``x -> value``.
            t0: The initial time, at which the Dirichlet datum is read.

        Returns:
            The global DOFs (also left on ``self.variables.dofsl``).
        """
        dirichlet = self.dirichlet_factory(t0) if self.dirichlet_factory else None
        dim = self.spatial_weak_form_factory(t0).dim
        scheme = self._elliptic_scheme(
            self._stage_model(_ProjectionWeakForm(u0, dim), dirichlet)
        )
        self.variables.dofsl = self._solve_scheme(
            scheme, scimba.xp.zeros_like(self.variables.dofsl)
        )
        return self.variables.dofsl
