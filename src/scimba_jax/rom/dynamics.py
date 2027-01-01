"""The reduced model of a time-dependent problem, ``generic`` structure (phase T1).

``u = lifting + Phi z`` and the Galerkin field of plan 3.2,

    z' = -(Phi^T X Phi)^{-1} Phi^T R(lifting + Phi z, t, mu),

where ``R`` is the stationary residual of the problem at time ``t`` and the
mass ``X`` is the product of the basis. Time is one more entry of the
parameter: ``Phi^T R`` and its Jacobian come from a hyper-reduction of phases
A and B (``hyper_reduction.galerkin(problem, {"mu", "t"}, z)``), fitted on the
``(mu_j, t_k)`` pairs of the training :class:`~scimba_jax.rom.time_snapshots.
TimeSnapshots`; online it reads a few cells and faces only.

The field is a plain pytree callable ``(t, z, mu)``: the ``vector_field`` of
any flow of ``ode_approx`` (``Rk4Flow``, ``ImplicitEulerFlow``...) with
``state_var="z"``, composed by the single engine ``utils.rollout``.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    ExponentialEulerFlow,
    ImexEulerFlow,
    ImexExponentialFlow,
)
from scimba_jax.ode_approx.symplec_discrete_ode_nets import (
    DegenerateVariationalIntegratorFlow,
    SymplecticEulerFlowNonSep,
    SymplecticEulerFlowSep,
    VerletFlowNonSep,
    VerletFlowSep,
)
from scimba_jax.rom.detect import detect
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.hyperreduction.base import HyperReduction, TrainingData
from scimba_jax.rom.hyperreduction.operator_eim import OperatorEIM
from scimba_jax.rom.hyperreduction.quadrature import EmpiricalQuadrature
from scimba_jax.rom.hyperreduction.residual_deim import NonlinearTermDEIM
from scimba_jax.rom.linear import _check_no_zero_mode, apply_mask
from scimba_jax.rom.manifold.base import resolve_manifold
from scimba_jax.rom.nonlinear import _free, _pointwise_states
from scimba_jax.rom.problem import first_item, pointwise_batch
from scimba_jax.rom.semilinear import (
    ExplicitPart,
    ImplicitPart,
    ModalField,
    ModalStep,
    SemilinearField,
    SemilinearTimeProblem,
)
from scimba_jax.rom.snapshots import _item
from scimba_jax.rom.time_snapshots import (
    FlowStep,
    TimeProblem,
    TimeSnapshots,
    extend,
    trajectories_batch,
)
from scimba_jax.rom.time_structures import (
    CanonicalVectorPotential,
    DVIStep,
    MinusVectorPotential,
    PhaseHamiltonian,
    PhasePotentials,
    PhaseStep,
    ReducedEnergy,
    ReducedGradientFlowSpace,
    ReducedHamiltonianSpace,
    ReducedNonCanonicalSpace,
    ReducedPotentials,
    canonical_matrix,
)
from scimba_jax.utils.padded_batch import concrete_jit
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = ["STRUCTURES", "ReducedModel", "ReducedVectorField"]

#: The structures of a time model.
STRUCTURES = ("generic", "semilinear", "gradient_flow", "hamiltonian", "noncanonical")

#: The structures whose scalar (energy or Hamiltonian) is hyper-reduced.
ENERGY_STRUCTURES = ("gradient_flow", "hamiltonian", "noncanonical")

#: The phase-space flows of ``ode_approx`` (``q`` and ``p`` kept separate).
SEPARABLE_FLOWS = (VerletFlowSep, SymplecticEulerFlowSep)
PHASE_FLOWS = (
    VerletFlowSep,
    SymplecticEulerFlowSep,
    VerletFlowNonSep,
    SymplecticEulerFlowNonSep,
)


class ReducedVectorField(ScimbaPytree):
    """``(t, z, mu) -> -M_r^{-1} Phi^T R(lifting + Phi z, t, mu)``, hyper-reduced.

    What the online stage passes to a flow: no array of the full size.

    Args:
        problem: The ``ParametricProblem`` (inner one, no FOM preconditioner).
        hyper_reduction: The fitted hyper-reduction (online view).
        mass_inverse: ``(n, n)``, the inverse of the reduced mass (the
            identity on the masked unknowns).
        mask: ``(n,)``, or None.
    """

    def __init__(
        self, problem: Any, hyper_reduction: Any, mass_inverse: Any, mask: Any = None
    ):
        self.problem = problem
        self.hyper_reduction = hyper_reduction
        self.mass_inverse = mass_inverse
        self.mask = mask

    def residual(self, t: Any, z: Any, mu: Any) -> Any:
        """The reduced Galerkin residual ``Phi^T R`` (hyper-reduced, masked).

        Args:
            t: The time (a scalar or a one-entry array).
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        r, _ = self.hyper_reduction.galerkin(self.problem, extend(mu, t), z)
        return r if self.mask is None else r * self.mask

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The reduced right-hand side ``z'``.

        Args:
            t: The time (a scalar or a one-entry array).
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return -(self.mass_inverse @ self.residual(t, z, mu))

    def coordinates(self, z: Any) -> Any:
        """The coordinates the time term is linear in: ``z`` itself for a basis.

        Args:
            z: ``(n,)``.

        Returns:
            ``z``.
        """
        return z

    def n_entity_programs(self) -> int:
        """Entity programs per evaluation (the hyper-reduction's).

        Returns:
            The count.
        """
        return int(self.hyper_reduction.n_entity_programs())


def _hyper(choice: Any, structure: Any) -> HyperReduction:
    """The hyper-reduction object of a ``build`` argument."""
    if isinstance(choice, HyperReduction):
        return choice
    linear = structure.linear
    if choice is None or choice == "auto":
        if linear:
            return OperatorEIM(exact=True) if structure.affine else OperatorEIM()
        return EmpiricalQuadrature()
    if choice == "ecsw":
        return EmpiricalQuadrature()
    if choice == "deim" and not linear:
        return NonlinearTermDEIM()
    raise TypeError(
        f"hyper_reduction={choice!r}: a HyperReduction, None/'auto', 'ecsw' "
        "or (nonlinear problems) 'deim'"
    )


def _fit_part(
    inner: Any,
    basis: Any,
    phi: Any,
    mask: Any,
    pairs: Any,
    values: Any,
    lifting: Any,
    hyper_reduction: Any,
    start: float,
    projection: str = "galerkin",
    structure_info: Any = None,
    norm: Any = None,
) -> tuple:
    """Fit a hyper-reduction on the ``(mu, t)`` pairs of one inner problem (eager).

    Returns ``(fitted, linear, t_data, t_fit)``.
    """
    batch0 = pointwise_batch(inner, pairs)
    if structure_info is None:
        structure_info = detect(inner, pairs, batch=batch0)
    hyper = _hyper(hyper_reduction, structure_info)
    linear = bool(structure_info.linear)
    if linear:
        batch, states, state_mus, coefficients = batch0, None, None, None
    else:
        states = lifting + values
        state_mus = pairs
        coefficients = basis.coefficients(values.T).T
        batch = _pointwise_states(inner, state_mus, states)
    data = TrainingData(
        problem=inner,
        basis=basis,
        mus=pairs,
        structure=structure_info,
        template=first_item(batch),
        batch=batch,
        scheme=inner.scheme(_item(pairs, 0)),
        phi=phi,
        free=_free(inner, _item(pairs, 0)),
        projection=projection,
        norm=norm,
        linear=linear,
        states=states,
        state_mus=state_mus,
        coefficients=coefficients,
        snapshots=None if linear else values.T,
        time_mass=None if norm is None else basis.full_inner_product(),
    )
    t_data = time.perf_counter() - start
    fitted = hyper.fit(data)
    t_fit = time.perf_counter() - start - t_data
    return fitted, linear, t_data, t_fit


class ConstantMatrix(ScimbaPytree):
    """``(t, z, mu) -> A`` (a constant matrix), the metric of a gradient flow.

    Args:
        matrix: ``(n, n)``.
    """

    def __init__(self, matrix: Any):
        self.matrix = matrix

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The matrix, flattened row-major (the layout of a matrix potential).

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n^2,)``.
        """
        return self.matrix.reshape(-1)


def _semilinear_field(
    problem: Any,
    basis: Any,
    phi: Any,
    mask: Any,
    pairs: Any,
    values: Any,
    lifting: Any,
    nonlinear_choice: Any,
    linear_choice: Any,
    mass_inverse: Any,
    mu0: Any,
    t0: float,
    start: float,
) -> tuple:
    """The split field: the linear part interpolated, the reaction hyper-reduced."""
    if not isinstance(problem, SemilinearTimeProblem):
        raise TypeError(
            "structure='semilinear' takes a SemilinearTimeProblem (a linear and "
            "a nonlinear TimeProblem on one space)"
        )
    problem.nonlinear.prepare(mu0, t0)
    lin, lin_linear, d1, f1 = _fit_part(
        problem.problem,
        basis,
        phi,
        mask,
        pairs,
        values,
        lifting,
        linear_choice,
        time.perf_counter(),
    )
    if not lin_linear:
        raise ValueError(
            "the linear part of a semilinear problem must be linear in u "
            "(detect found it nonlinear)"
        )
    nonlinear, nl_linear, d2, f2 = _fit_part(
        problem.nonlinear.problem,
        basis,
        phi,
        mask,
        pairs,
        values,
        lifting,
        nonlinear_choice,
        time.perf_counter(),
    )
    field = SemilinearField(
        ImplicitPart(
            problem.problem.without_fom_preconditioner(),
            lin.online(),
            mass_inverse,
            mask,
        ),
        ExplicitPart(
            problem.nonlinear.problem.without_fom_preconditioner(),
            nonlinear.online(),
            mass_inverse,
            mask,
        ),
    )
    return field, bool(nl_linear), nonlinear, d1 + d2, f1 + f2


@scimba.jit
def _potential_defect(energy: Any, t: Any, z: Any, mu: Any) -> Any:
    return energy.defect(t, z, mu)


def _energy(
    structure: str,
    field: Any,
    fitted: Any,
    linear: bool,
    basis: Any,
    mass_r: Any,
    n_nodes: int,
    pairs: Any,
    values: Any,
    mus: Any,
    snapshots: Any,
) -> tuple:
    """The reduced energy of an energy structure, after its hypotheses are checked."""
    from scimba_jax.rom.hyperreduction.operator_eim import OperatorEIM
    from scimba_jax.rom.symplectic import symplectic_defect

    if isinstance(fitted, EmpiricalQuadrature):
        weights = [np.asarray(scimba.device_get(w)) for w in fitted.weights]
        lowest = min((float(w.min()) for w in weights if w.size), default=0.0)
        if lowest < 0.0:
            raise ValueError(
                f"structure={structure!r} needs nonnegative quadrature weights "
                f"(got {lowest:.2e})"
            )
    elif not (linear and isinstance(fitted, OperatorEIM)):
        raise ValueError(
            f"structure={structure!r} hyper-reduces the energy with nonnegative "
            "ECSW weights (or exactly, for a linear problem): got "
            f"{type(fitted).__name__}"
        )
    n = int(basis.n_reduced)
    extra: dict = {}
    rotation = None
    if structure != "gradient_flow":
        defect = symplectic_defect(basis)
        if defect > 1e-8:
            raise ValueError(
                f"structure={structure!r} needs a symplectic basis (SymplecticPOD): "
                f"Phi^T J Phi - J_r = {defect:.2e}"
            )
        if np.abs(np.asarray(scimba.device_get(mass_r)) - np.eye(n)).max() > 1e-8:
            raise ValueError(
                "a canonical Hamiltonian model needs an X-orthonormal basis "
                "(reduced mass = identity)"
            )
        rotation = canonical_matrix(n)
        extra["symplectic_defect"] = defect
    energy = ReducedEnergy(field, rotation, n_nodes)
    # the Jacobian of S g at a training state: symmetric iff E_r exists
    k = int(values.shape[0] // 2)
    z = basis.coefficients(values[k])
    t = pairs["t"][k : k + 1]
    potential = float(_potential_defect(energy, t, z, pairs["mu"][k]))
    if potential > 1e-8:
        raise ValueError(
            f"structure={structure!r}: the reduced residual is not the gradient "
            f"of an energy (Jacobian asymmetry {potential:.2e}); the FOM "
            "residual must be variational"
        )
    extra["potential_defect"] = potential
    return energy, extra


class ReducedModel(ScimbaPytree):
    """The reduced model of a time problem (``generic`` structure).

    Build it with :meth:`build`. Every value is a child (a new parameter,
    ``dt``, weights, snapshot values of the same sizes: no recompilation);
    the sampled entities and the sizes are static.

    Args:
        field: The :class:`ReducedVectorField`.
        basis: The reduced basis.
        initial: ``(shared, mu) -> (N,)``, the initial full DOFs (static).
        params_dim: The size of ``mu``.
        linear: Whether the problem is linear in ``u``.
        structure: ``"generic"``.
        t0: The initial time the model was built for (reads the lifting).
        energy_rotation: ``S`` of the reduced energy (``J_r`` for a Hamiltonian
            model, None for a gradient flow).
        theta: The vector potential ``A_theta`` of a ``noncanonical`` model.
        energy_nodes: Gauss nodes of the energy (0: the model has no energy).
            The energy is built from the field on demand (:attr:`energy`):
            the field's weights are held once in the model.
        unit_metric: Whether the reduced mass is the identity (a static flag,
            so that a flow can be built under a trace).

    Raises:
        ValueError: On an unknown structure.
    """

    def __init__(
        self,
        field: ReducedVectorField,
        basis: Any,
        initial: Any,
        params_dim: int,
        linear: bool,
        structure: str = "generic",
        t0: float = 0.0,
        energy_rotation: Any = None,
        theta: Any = None,
        energy_nodes: int = 0,
        unit_metric: bool = True,
    ):
        if structure not in STRUCTURES:
            raise ValueError(f"structure={structure!r}: pick one of {STRUCTURES}")
        self.field = field
        self.basis = basis
        self.initial_fn = initial
        self.params_dim = int(params_dim)
        self.linear = bool(linear)
        self.structure = structure
        self.t0 = float(t0)
        self.energy_rotation = energy_rotation
        self.energy_nodes = int(energy_nodes)
        self.unit_metric = bool(unit_metric)
        self.theta = theta

    # ------------------------------------------------------------------
    # Offline
    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        problem: TimeProblem,
        basis: Any,
        snapshots: TimeSnapshots,
        *,
        hyper_reduction: Any = "auto",
        structure: str = "generic",
        time_stride: int = 1,
        return_report: bool = False,
        linear_hyper_reduction: Any = "auto",
        theta: Any = None,
        energy_nodes: int = 3,
        projection: str = "galerkin",
        manifold: Any = None,
        residual_metric: Any = None,
        proxy_rank: int = 16,
    ) -> Any:
        """The hyper-reduced model from training time snapshots (eager).

        The hyper-reduction is fitted on the ``(mu_j, t_k)`` pairs of
        ``snapshots`` (every ``time_stride``-th stored time): the pointwise
        data at the zero DOFs (a linear problem) or at the snapshot states
        (a nonlinear one).

        Args:
            problem: The :class:`TimeProblem`.
            basis: The reduced basis of the homogeneous snapshots (or a
                ``LinearManifold``; None with ``manifold=``).
            snapshots: The training :class:`TimeSnapshots`.
            hyper_reduction: A ``HyperReduction`` (unfitted), ``"auto"`` /
                None (exact operator interpolation of a linear problem, ECSW
                of a nonlinear one), ``"ecsw"`` or ``"deim"``.
            structure: ``"generic"``; ``"semilinear"`` (a
                :class:`~scimba_jax.rom.semilinear.SemilinearTimeProblem`: the
                linear part is interpolated by ``linear_hyper_reduction``, the
                reaction by ``hyper_reduction``); ``"gradient_flow"`` (the
                residual is the gradient of an energy; ECSW weights must be
                nonnegative, or the problem linear and exact); ``"hamiltonian"``
                (a ``(q, p)`` system and a symplectic basis, ``z = [a; b]``);
                ``"noncanonical"`` (the Hamiltonian ROM with the vector
                potential ``theta``).
            time_stride: Keep every ``time_stride``-th stored time to fit.
            return_report: Also return a dict of offline measurements.
            linear_hyper_reduction: The hyper-reduction of the linear part of a
                semilinear problem (``"auto"``: exact operator interpolation).
            theta: The vector potential ``(t, z, mu) -> (n/2,)`` of a
                ``noncanonical`` model (default: the canonical one).
            energy_nodes: Gauss nodes of the energy's line integral.
            projection: ``"galerkin"``, or ``"lspg"`` to fit a hyper-reduction
                that gives the residual in the ``X^{-1}`` norm (a
                ``ResidualDEIM``): it serves the LSPG
                :class:`~scimba_jax.rom.time_scheme.ReducedTimeScheme`.
            manifold: A trial manifold in place of ``basis`` (``basis=`` is
                the shortcut of a ``LinearManifold``, bitwise). A nonlinear
                manifold (phase M4, ``rom/manifold/time.py``): the training
                states are the snapshots with ``z = encode(u)``; with stored
                modes every hyper-reduction is fitted on the feature basis
                ``B``; without, ``projection="lspg"`` with a
                ``CollocatedResidual`` or ``hyper_reduction="none"`` (the full
                decode, ``O(N)``). Structures ``generic`` and
                ``gradient_flow``.
            residual_metric: With ``projection="lspg"``, the metric the
                residual is measured in (default: the L2 mass of the spaces,
                ``X^{-1}``): an ``InnerProduct`` or a
                :class:`~scimba_jax.rom.residual_metric.PreconditionedMetric`
                (``Y = P^T P``). Applied OFFLINE to the residual modes; the
                :class:`~scimba_jax.rom.time_scheme.ReducedTimeScheme` then
                minimises ``||X (v - v_n) / dt + R||_Y`` with the maps built
                here (``S^T Y S``, ``S^T Y U``, ``S = X Phi``).
            proxy_rank: A manifold without stored modes: the size of the proxy
                basis the sample is chosen on (``closure_fit``).

        Returns:
            The model, or ``(model, report)``.

        Raises:
            ValueError: On an unknown structure, a time-dependent Dirichlet
                lifting, a basis with zero modes, or a structure whose
                hypotheses fail (negative weights, non-symplectic basis,
                non-potential residual). A semilinear model of a plain
                problem raises ``TypeError``.
        """
        if structure not in STRUCTURES:
            raise ValueError(f"structure={structure!r}: pick one of {STRUCTURES}")
        basis, manifold = resolve_manifold(basis, manifold)
        if manifold is not None:
            from scimba_jax.rom.manifold.time import check_structure

            check_structure(structure)
        start = time.perf_counter()
        mus = snapshots.mus
        mu0 = mus[0]
        t0 = float(snapshots.times[0])
        problem.prepare(mu0, t0)
        _check_static_lifting(snapshots)
        inner = problem.problem
        pairs = snapshots.extended_parameters(time_stride)
        values, lifting = snapshots.pooled_states(time_stride)
        mass_r = None
        if manifold is None:
            phi = basis.full_modes()
            mask = basis.reduced_mask()
            _check_no_zero_mode(phi, mask)

            mass = basis.full_inner_product().apply(phi)
            mass_r = phi.T @ mass
            mass_r, _ = apply_mask(mass_r, scimba.xp.zeros(mass_r.shape[0]), mask)
            mass_inverse = scimba.xp.linalg.inv(mass_r)
        extra: dict = {}
        if manifold is not None:
            from scimba_jax.rom.manifold.time import fit_manifold_time

            field, fitted, t_data, t_fit, _ = fit_manifold_time(
                inner,
                manifold,
                pairs,
                values,
                lifting,
                hyper_reduction,
                projection,
                residual_metric,
                proxy_rank,
                start,
            )
            linear = False
        elif structure == "semilinear":
            field, linear, fitted, t_data, t_fit = _semilinear_field(
                problem,
                basis,
                phi,
                mask,
                pairs,
                values,
                lifting,
                hyper_reduction,
                linear_hyper_reduction,
                mass_inverse,
                mu0,
                t0,
                start,
            )
        else:
            fitted, linear, t_data, t_fit = _fit_part(
                inner,
                basis,
                phi,
                mask,
                pairs,
                values,
                lifting,
                hyper_reduction,
                start,
                projection,
                norm=residual_metric,
            )
            field = ReducedVectorField(
                inner.without_fom_preconditioner(),
                fitted.online(),
                mass_inverse,
                mask,
            )
        energy = None
        if structure in ENERGY_STRUCTURES:
            energy, extra = _energy(
                structure,
                field,
                fitted,
                linear,
                basis if manifold is None else manifold,
                mass_r,
                energy_nodes,
                pairs,
                values,
                mus,
                snapshots,
            )
            if structure == "noncanonical" and theta is None:
                theta = CanonicalVectorPotential()
        rom = cls(
            field,
            basis,
            problem.initial,
            int(mus.shape[1]),
            linear,
            structure,
            t0,
            None if energy is None else energy.rotation,
            theta,
            0 if energy is None else energy_nodes,
            mass_r is not None
            and bool(
                np.allclose(
                    np.asarray(scimba.device_get(mass_r)),
                    np.eye(mass_r.shape[0]),
                    atol=1e-12,
                )
            ),
        )
        if not return_report:
            return rom
        report = {
            **fitted.report(),
            **({} if manifold is None else _manifold_report(manifold)),
            "linear": linear,
            **extra,
            "pairs": int(pairs["t"].shape[0]),
            "time_data": t_data,
            "time_hyper_reduction": t_fit,
            "time_total": time.perf_counter() - start,
        }
        return rom, report

    # ------------------------------------------------------------------
    # Online
    # ------------------------------------------------------------------
    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns.

        Returns:
            ``n``.
        """
        manifold = self.manifold
        if manifold is not None:
            return int(manifold.n_reduced)
        return int(self.basis.n_reduced)

    @property
    def manifold(self) -> Any:
        """The nonlinear trial manifold (held by the field), or None for a basis.

        Returns:
            The manifold, or None.
        """
        return getattr(self.field, "manifold", None)

    @manifold.setter
    def manifold(self, value: Any) -> None:
        field = copy.copy(self.field)
        field.manifold = value
        self.field = field

    @property
    def energy(self) -> Any:
        """The reduced energy (Hamiltonian) ``(t, z, mu) -> (1,)``, or None.

        A :class:`~scimba_jax.rom.time_structures.ReducedEnergy` on this model's
        field (built on demand, so that the field's leaves are held once).

        Returns:
            The energy, or None for a model without one.
        """
        if not self.energy_nodes:
            return None
        return ReducedEnergy(self.field, self.energy_rotation, self.energy_nodes)

    @property
    def vector_field(self) -> ReducedVectorField:
        """The reduced right-hand side ``(t, z, mu) -> z'``, a pytree callable.

        Returns:
            The :class:`ReducedVectorField`.
        """
        return self.field

    def rhs(self, t: Any, z: Any, mu: Any) -> Any:
        """The reduced right-hand side ``z'``.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        return self.field(t, z, mu)

    def flow(
        self,
        flow_cls: type,
        dt: float,
        structured: bool | None = None,
        **options: Any,
    ) -> Any:
        """A flow of ``ode_approx`` advancing the reduced model.

        ``dt`` is an array (a pytree leaf): a new value does not recompile. The
        flow class decides what it reads from the model:

        - a one-step flow (``Rk4Flow``, ``ImplicitEulerFlow``...): for a model
          with an energy (by default, or ``structured=True``) the ``ode_approx``
          vector field space of the structure (``GradientFlowVectorFieldSpace``,
          ``HamiltonianVectorFieldSpace``,
          ``NonCanonicalHamiltonianVectorFieldSpace``) built on the reduced
          energy, its gradient read exactly (same values and cost as the
          Galerkin field); ``structured=False``, or a model without energy:
          the Galerkin field;
        - ``ImexEulerFlow``: the implicit linear part and the explicit
          reaction of a semilinear model;
        - ``ExponentialEulerFlow`` / ``ImexExponentialFlow``: the same split in
          the eigenbasis of the symmetric linear part (:meth:`step` brings
          the state in and out of it);
        - ``VerletFlowSep`` / ``SymplecticEulerFlowSep`` (the ``[K, U]``
          restrictions of the energy) and the ``NonSep`` ones: the reduced
          Hamiltonian;
        - ``DegenerateVariationalIntegratorFlow``: the Hamiltonian and the
          vector potential of a ``noncanonical`` model.

        Args:
            flow_cls: The flow class.
            dt: The time step.
            structured: One-step flows: read the structure's vector field
                space; None (default): when the model has an energy.
            **options: Extra arguments of the flow (``newton_iter``...).

        Returns:
            The flow, with ``state_var="z"`` (``q``, ``p`` for phase flows); a
            ``ValueError`` names the flow when the structure does not offer
            what it reads.
        """
        dt = scimba.xp.asarray(dt, dtype=float)
        n, p = self.n_reduced, self.params_dim
        common = {"dt": dt, "time_dependent": True, "params_dim": p}
        if issubclass(flow_cls, PHASE_FLOWS):
            energy = self._energy_for(("hamiltonian", "noncanonical"), flow_cls)
            if issubclass(flow_cls, SEPARABLE_FLOWS):
                return flow_cls(
                    dim=n, potentials_net=PhasePotentials(energy), **common, **options
                )
            return flow_cls(
                dim=n, hamiltonian_net=PhaseHamiltonian(energy), **common, **options
            )
        if issubclass(flow_cls, DegenerateVariationalIntegratorFlow):
            energy = self._energy_for(("noncanonical",), flow_cls)
            space = ReducedPotentials(self.theta, energy, n, p, self.t0)
            return flow_cls(
                dim=n,
                potentials_hamiltonian_space=space,
                dt=dt,
                time_dependent=False,
                **options,
            )
        if issubclass(flow_cls, ImexEulerFlow):
            self._require_split(flow_cls)
            return flow_cls(
                dim=n,
                implicit_field=self.field.implicit_part,
                explicit_field=self.field.explicit_part,
                state_var="z",
                **common,
                **options,
            )
        if issubclass(flow_cls, (ExponentialEulerFlow, ImexExponentialFlow)):
            self._require_split(flow_cls)
            split = issubclass(flow_cls, ImexExponentialFlow)
            return flow_cls(
                dim=n,
                vector_field=ModalField(self.field, split),
                state_var="z",
                **common,
                **options,
            )
        if structured is None:
            structured = self.energy is not None
        field = self.vector_field_space() if structured else self.field
        return flow_cls(dim=n, vector_field=field, state_var="z", **common, **options)

    def _energy_for(self, structures: tuple, flow_cls: type) -> Any:
        """The reduced energy, or a refusal naming the flow."""
        if self.structure not in structures:
            raise ValueError(
                f"{flow_cls.__name__} reads the energy of a model of structure "
                f"{structures}, this one is {self.structure!r}"
            )
        return self.energy

    def _require_split(self, flow_cls: type) -> None:
        if not isinstance(self.field, SemilinearField):
            raise ValueError(
                f"{flow_cls.__name__} needs a semilinear model (structure="
                f"'semilinear'), this one is {self.structure!r}"
            )

    def vector_field_space(self) -> Any:
        """The ``ode_approx`` vector field space of the structure, on the energy.

        ``gradient_flow``: ``GradientFlowVectorFieldSpace`` (metric ``M_r^-1``
        unless the mass is the identity); ``hamiltonian``:
        ``HamiltonianVectorFieldSpace`` (``z = [a; b]``); ``noncanonical``:
        ``NonCanonicalHamiltonianVectorFieldSpace`` (``phi = -[A_theta; 0]``).

        Returns:
            The space, with ``state_var="z"``.

        Raises:
            ValueError: For a model without an energy.
        """
        if self.energy is None:
            raise ValueError(
                f"structure={self.structure!r} has no reduced energy "
                "(gradient_flow, hamiltonian or noncanonical)"
            )
        n, p = self.n_reduced, self.params_dim
        common = {"time_dependent": True, "params_dim": p, "state_var": "z"}
        if self.structure == "gradient_flow":
            if self.manifold is not None:
                from scimba_jax.rom.manifold.time import ManifoldMetric

                metric = ManifoldMetric(self.field)
            else:
                metric = (
                    None
                    if self.unit_metric
                    else ConstantMatrix(self.field.mass_inverse)
                )
            return ReducedGradientFlowSpace(
                dim=n, energy=self.energy, metric=metric, **common
            )
        if self.structure == "hamiltonian":
            return ReducedHamiltonianSpace(dim=n, hamiltonian=self.energy, **common)
        return ReducedNonCanonicalSpace(
            dim=n,
            phi=MinusVectorPotential(self.theta),
            hamiltonian=self.energy,
            **common,
        )

    def step(self, flow: Any) -> Any:
        """The ``step(t, state, mu)`` the rollout engine composes for a flow.

        Args:
            flow: A flow of :meth:`flow`.

        Returns:
            :class:`~scimba_jax.rom.time_snapshots.FlowStep` for a one-step flow;
            a phase-space, modal or window adapter for the others.
        """
        if isinstance(flow, PHASE_FLOWS):
            return PhaseStep(flow)
        if isinstance(flow, DegenerateVariationalIntegratorFlow):
            return DVIStep(flow)
        if isinstance(flow, (ExponentialEulerFlow, ImexExponentialFlow)):
            return ModalStep(flow, self.field)
        return FlowStep(flow)

    def energy_function(self, time_dependent: bool = True) -> Any:
        """The reduced energy (or Hamiltonian) as a scalar ``ParamFunction`` of ``z``.

        Its gradient in ``z`` (``fn.gradient("z")``, the ParamFunction algebra)
        is ``S g`` of :class:`~scimba_jax.rom.time_structures.ReducedEnergy`:
        the field up to the structure's rotation and metric (level 3 of plan
        3.3).

        Args:
            time_dependent: Signature ``"t_z_mu"`` (True) or ``"z_mu"``
                (the time is the build's ``t0``).

        Returns:
            A ``ParamScalarFunction`` called as ``fn(rom, [t,] z, mu)``.

        Raises:
            ValueError: For a model without an energy.
        """
        if self.energy is None:
            raise ValueError(f"structure={self.structure!r} has no reduced energy")
        n, p = self.n_reduced, self.params_dim
        if time_dependent:
            dims = {"t": 1, "z": n, "mu": p}

            def fn(model: Any, t: Any, z: Any, mu: Any) -> Any:
                return model.energy(t, z, mu)[0]

            return ParamScalarFunction(dims, fn, "t_z_mu")
        dims = {"z": n, "mu": p}

        def fn0(model: Any, z: Any, mu: Any) -> Any:
            return model.energy(scimba.xp.asarray([model.t0]), z, mu)[0]

        return ParamScalarFunction(dims, fn0, "z_mu")

    def reduced_operator(self, mu: Any, t: Any = None) -> tuple:
        """``(K_r(mu), f_r(mu, t))``: the linear part of the reduced residual.

        For a model whose residual is affine in ``z`` (a linear problem, or the
        linear part of a semilinear one) ``K_r z + f_r = Phi^T R``; level 3 of
        plan 3.3 writes functions in ``z`` with it.

        Args:
            mu: The parameter.
            t: The time (the build's ``t0`` if None).

        Returns:
            ``((n, n), (n,))``.

        Raises:
            ValueError: For a nonlinear model.
        """
        t = scimba.xp.asarray(self.t0 if t is None else t, dtype=float)
        if isinstance(self.field, SemilinearField):
            return self.field.linear_system(t, mu)
        if not self.linear or self.manifold is not None:
            raise ValueError("a nonlinear model has no constant reduced operator")
        k, f = self.field.hyper_reduction.linear_system(
            self.field.problem, extend(mu, t)
        )
        return k, f

    def initial(self, mu: Any, t0: Any = None, initial: Any = "encode") -> Any:
        """The reduced initial state (``O(N)``).

        Args:
            mu: The parameter.
            t0: The time of the lifting (the build's ``t0`` if None).
            initial: ``"encode"`` (``Phi^T X (u0(mu) - lifting)`` for a basis,
                ``encode`` of the manifold), ``"project"`` (a nonlinear
                manifold: ``PROJECT_ITERATIONS`` Gauss-Newton steps on
                ``||decode(z) - (u0 - lifting)||_X`` from the encoding; the
                encoding for a basis), an ``(n,)`` array, or a function
                ``mu -> (n,)``.

        Returns:
            ``(n,)``.

        Raises:
            ValueError: On an unknown name.
        """
        if not isinstance(initial, str):
            return initial(mu) if callable(initial) else scimba.xp.asarray(initial)
        if initial not in ("encode", "project"):
            raise ValueError(
                f"initial={initial!r}: 'encode', 'project', an array or a function "
                "of mu"
            )
        z = self.encode(self.initial_dofs(mu), mu, t0)
        if initial == "project" and self.manifold is not None:
            from scimba_jax.rom.manifold.time import PROJECT_ITERATIONS, project_initial

            v = self.homogeneous(self.initial_dofs(mu), mu, t0)
            z = project_initial(self.field, v, z, PROJECT_ITERATIONS)
        return z

    def initial_dofs(self, mu: Any) -> Any:
        """The full DOFs of the initial state (the high-fidelity encoder).

        Args:
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        return self.initial_fn(self.field.problem.shared, mu)

    def encode(self, dofs: Any, mu: Any, t0: Any = None) -> Any:
        """The reduced coordinates ``Phi^T X (u - lifting) * free`` of full DOFs.

        Args:
            dofs: ``(N,)``, the full DOFs.
            mu: The parameter.
            t0: The time of the lifting (the build's ``t0`` if None).

        Returns:
            ``(n,)``.
        """
        v = self.homogeneous(dofs, mu, t0)
        manifold = self.manifold
        if manifold is not None:
            return manifold.encode(v, mu)
        return self.basis.coefficients(v)

    def homogeneous(self, dofs: Any, mu: Any, t0: Any = None) -> Any:
        """``(u - lifting) * free``, the state the coders read.

        Args:
            dofs: ``(N,)``, the full DOFs.
            mu: The parameter.
            t0: The time of the lifting (the build's ``t0`` if None).

        Returns:
            ``(N,)``.
        """
        t0 = self.t0 if t0 is None else t0
        problem = self.field.problem
        p = extend(mu, t0)
        return (dofs - problem.lifting(p)) * problem.free(p)

    def decode_dofs(self, z: Any, mu: Any, t: Any = None) -> Any:
        """The full DOFs ``lifting(mu) + Phi z``.

        Args:
            z: ``(n,)``.
            mu: The parameter.
            t: The time of the lifting (the build's ``t0`` if None).

        Returns:
            ``(N,)``.
        """
        t = self.t0 if t is None else t
        lifting = self.field.problem.lifting(extend(mu, t))
        manifold = self.manifold
        if manifold is not None:
            return lifting + manifold.decode(z, mu)
        return lifting + self.basis.reconstruct(z)

    def initial_batch(self, mus: Any, initial: Any = "encode") -> Any:
        """:meth:`initial` over a batch (one program).

        Args:
            mus: ``(B, p)``.
            initial: As :meth:`initial`; an array may also be ``(B, n)``.

        Returns:
            ``(B, n)``.
        """
        if not isinstance(initial, str):
            if callable(initial):
                return scimba.vmap(initial)(mus)
            z0 = scimba.xp.asarray(initial)
            if z0.ndim == 1:
                z0 = scimba.xp.broadcast_to(z0, (mus.shape[0],) + z0.shape)
            return z0
        if initial == "project" and self.manifold is not None:
            return _initial_batch_projected(self, mus)
        if initial not in ("encode", "project"):
            return self.initial(mus[0], initial=initial)  # raises
        return _initial_batch(self, mus)

    def trajectories(
        self,
        flow: Any,
        mus: Any,
        t0: float,
        dt: float,
        n: int,
        keep: Any = "all",
        z0: Any = None,
        initial: Any = "encode",
    ) -> Any:
        """The reduced trajectories of a batch of parameters (``vmap`` of the rollout).

        Args:
            flow: A flow of :meth:`flow`.
            mus: ``(B, p)``.
            t0: The initial time.
            dt: The time increment between steps (the flow's ``dt``).
            n: The number of steps (static).
            keep: ``"all"`` or an int ``k``: every k-th state is kept.
            z0: ``(B, n)``, the initial states, or None (``initial``).
            initial: The initial states when ``z0`` is None (see
                :meth:`initial_batch`).

        Returns:
            ``(B, T, n)``, the initial state included.
        """
        mus = scimba.xp.asarray(mus)
        if z0 is None:
            z0 = self.initial_batch(mus, initial)
        if isinstance(flow, DegenerateVariationalIntegratorFlow):
            return self._window_trajectories(flow, z0, mus, t0, dt, n, keep)
        return trajectories_batch(
            self.step(flow),
            z0,
            scimba.xp.asarray([t0], dtype=float),
            scimba.xp.asarray(dt, dtype=float),
            mus,
            n,
            keep,
        )

    def _window_trajectories(
        self, flow: Any, z0: Any, mus: Any, t0: float, dt: float, n: int, keep: Any
    ) -> Any:
        """The trajectories of a two-step flow: an RK4 step starts the window."""
        if keep != "all":
            raise NotImplementedError("the two-step window keeps every state")
        from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow

        starter = self.flow(Rk4Flow, dt)
        t0a = scimba.xp.asarray([t0], dtype=float)
        first = scimba.vmap(lambda z, mu: starter.step(starter, t0a, z, mu))(z0, mus)
        window0 = scimba.xp.concatenate([first, z0], axis=1)
        states = trajectories_batch(
            self.step(flow),
            window0,
            t0a + scimba.xp.asarray(dt, dtype=float),
            scimba.xp.asarray(dt, dtype=float),
            mus,
            n - 1,
            "all",
        )
        return scimba.xp.concatenate(
            [z0[:, None, :], states[..., : self.n_reduced]], axis=1
        )

    def decode(self, z: Any, mu: Any, t: Any = None) -> ReducedField:
        """``Phi z + lifting(mu, t)`` as a field in the FE/DG space.

        Args:
            z: ``(n,)`` or ``(B, n)``.
            mu: The parameter (one, or stacked like ``z``).
            t: The time (the build's ``t0`` if None; the lifting is static).

        Returns:
            The :class:`~scimba_jax.rom.field.ReducedField`.
        """
        t = self.t0 if t is None else t
        problem = self.field.problem
        if z.ndim == 2:
            lifting = scimba.vmap(lambda m: problem.lifting(extend(m, t)))(mu)
        else:
            lifting = problem.lifting(extend(mu, t))
        manifold = self.manifold
        return ReducedField(self.basis if manifold is None else manifold, z, lifting)

    def decode_states(self, z: Any, mu: Any) -> Any:
        """The full DOFs ``lifting + Phi z`` of a trajectory ``(T, n)``.

        Args:
            z: ``(T, n)`` or ``(B, T, n)``.
            mu: The parameter, or the stack ``(B, p)``.

        Returns:
            ``(T, N)`` or ``(B, T, N)``.
        """
        if self.manifold is not None:
            return _decode_states(self, z, mu)
        return _basis_states(self, z, mu)

    def reduced_residual(self, test: str = "galerkin", form: str = "weak") -> Any:
        """The reduced residual as a function of ``z`` (level 1 of plan 3.3).

        Args:
            test: ``"galerkin"``, ``"lspg"``, ``"petrov"`` or ``"collocation"``
                (the sampled rows of a ``CollocatedResidual``).
            form: ``"weak"`` (``Phi^T R``) or ``"rhs"`` (the field ``F_r``).

        Returns:
            A ``ParamVecFunction`` of signature ``"t_z_mu"``.
        """
        from scimba_jax.rom.residual import reduced_residual

        return reduced_residual(self, test=test, form=form)

    def learned(
        self,
        propagator: Any,
        dt: Any,
        flow_cls: type | None = None,
        **flow_options: Any,
    ) -> Any:
        """This model's coders with a learned propagator (phase T3).

        Args:
            propagator: A ``LearnedReducedField``, ``LearnedClosure``,
                ``LearnedReducedFlow`` or ``ReducedTimeScheme(closure=...)``.
            dt: The time step (the training data's).
            flow_cls: The flow of a continuous slot (``Rk4Flow`` if None).
            **flow_options: Extra arguments of the flow.

        Returns:
            The :class:`~scimba_jax.rom.learned_dynamics.LearnedReducedModel`.
        """
        from scimba_jax.rom.learned_dynamics import LearnedReducedModel

        return LearnedReducedModel(self, propagator, dt, flow_cls, flow_options)

    def n_entity_programs(self) -> int:
        """Entity programs per evaluation of the field (the online cost).

        Returns:
            The count.
        """
        return int(self.field.n_entity_programs())


@scimba.jit
def _initial_batch(model: ReducedModel, mus: Any) -> Any:
    return scimba.vmap(model.initial)(mus)


@scimba.jit
def _initial_batch_projected(model: ReducedModel, mus: Any) -> Any:
    return scimba.vmap(lambda mu: model.initial(mu, initial="project"))(mus)


@scimba.jit
def _decode_states(model: ReducedModel, z: Any, mu: Any) -> Any:
    """``lifting + decode`` of every state of ``(T, r)`` or ``(B, T, r)``."""
    if z.ndim == 2:
        return scimba.vmap(lambda s: model.decode_dofs(s, mu))(z)
    return scimba.vmap(
        lambda traj, m: scimba.vmap(lambda s: model.decode_dofs(s, m))(traj)
    )(z, mu)


def _basis_states_eager(model: ReducedModel, z: Any, mu: Any) -> Any:
    """``lifting + z Phi^T`` of ``(T, n)`` or ``(B, T, n)`` (the basis path)."""
    phi = model.basis.full_modes()
    problem = model.field.problem
    if z.ndim == 2:
        return problem.lifting(extend(mu, model.t0)) + z @ phi.T
    lifts = scimba.vmap(lambda m: problem.lifting(extend(m, model.t0)))(mu)
    return lifts[:, None, :] + z @ phi.T


#: One program per shape when the arguments are concrete (eager: one per op).
_basis_states = concrete_jit(_basis_states_eager)


def _manifold_report(manifold: Any) -> dict:
    """The keys a time model on a nonlinear manifold adds to the build report."""
    from scimba_jax.rom.nonlinear import decodes_in_full

    out = {"manifold": type(manifold).__name__}
    if decodes_in_full(manifold):
        out["online_cost"] = (
            "O(N): the decoder evaluates every DOF (no masked last layer)"
        )
    if not manifold.decode_is_exact:
        out.update(manifold.report())
    return out


def _check_static_lifting(snapshots: TimeSnapshots) -> None:
    """Refuse a Dirichlet lifting that moves with ``t`` (T1 limit)."""
    lifting = np.asarray(snapshots.lifting)
    if lifting.shape[1] > 1 and np.ptp(lifting, axis=1).max() > 0.0:
        raise ValueError(
            "T1: the Dirichlet data must not depend on t (the lifting may "
            "depend on mu); its time derivative is not in the reduced field"
        )
