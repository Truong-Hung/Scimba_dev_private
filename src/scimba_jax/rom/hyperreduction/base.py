"""The interface every hyper-reduction of a reduced model follows.

A hyper-reduction is an input of the reduced model (``LinearROM.build(...,
hyper_reduction=...)``), given unfitted (its hyper-parameters only) and
fitted by the model on its training data:

- offline, :meth:`HyperReduction.fit` receives a :class:`TrainingData` (the
  problem, the basis, the training parameters, the pointwise data over
  them, the free mask) and returns a fitted copy that holds what the online
  stage reads: reduced terms (an operator interpolation) or sampled data
  (the entities, weights and reduced maps of an empirical quadrature);
- online, :meth:`HyperReduction.galerkin` gives the reduced Galerkin
  residual at the reduced coefficients ``a`` and its Jacobian, from a few
  entities (cells, faces) only: the cost does not depend on the full size.

Everything a fit computes is a child (new values of the same sizes reuse the
compiled program); the sizes (number of terms, the sampled entities) are
static. A learned hyper-reduction (the plan's H1, H2) is a subclass that
replaces the online coefficients (:meth:`OperatorEIM.coefficients
<scimba_jax.rom.hyperreduction.operator_eim.OperatorEIM.coefficients>`) or
the weights (:meth:`EmpiricalQuadrature.entity_weights
<scimba_jax.rom.hyperreduction.quadrature.EmpiricalQuadrature.entity_weights>`)
by the output of a model whose trainable leaves the user declares.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scimba_jax.utils.scimba_pytree import ScimbaPytree


@dataclass
class TrainingData:
    """What a hyper-reduction is fitted on (built once by the reduced model).

    Args:
        problem: The ``ParametricProblem`` (prepared).
        basis: The reduced basis.
        mus: The training parameters, stacked.
        structure: The ``ProblemStructure`` of ``detect``.
        template: The pointwise data of the first parameter.
        batch: The pointwise data over ``mus`` (leading axis).
        scheme: The scheme of the first parameter (its geometry).
        phi: ``(N, n)``, the modes (``basis.full_modes()``).
        free: ``(N,)``, 1 on the free DOFs.
        projection: ``"galerkin"`` or ``"lspg"``.
        norm: The residual metric ``Y``: an ``InnerProduct`` ``X`` (``Y = X^{-1}``) or a
            ``PreconditionedMetric`` (``Y = P^T P``), or None (the L2 mass).
        residual_norm: Whether :meth:`HyperReduction.residual_norm` is asked.
        linear: The pointwise data are those of a problem linear in ``u``
            (``N`` and ``D`` at the zero DOFs). False for the nonlinear
            model: ``batch`` is then read at the training ``states``.
        states: ``(S, N)``, the training states (full DOFs, lifting
            included) of a nonlinear model, or None.
        state_mus: The parameter of each state, stacked (``S``), or None.
        coefficients: ``(S, n)``, the reduced coefficients of each state.
        snapshots: ``(N, Ns)``, the homogeneous FOM snapshots of ``mus``
            (nonlinear model), or None.
        n_unknowns: The number of reduced unknowns when it is not the number
            of columns of ``phi`` (a feature manifold: ``phi`` holds the
            ``m`` feature modes, the unknown ``z`` has ``r`` entries), or None.
        manifold: The trial manifold of a model on a nonlinear manifold, or None.
        time_mass: The FOM mass ``X`` of the discrete time residual ``X (v - v_n) / dt
            + R(v)`` (an ``InnerProduct``), or None: with a residual metric ``norm``
            and LSPG, the hyper-reduction then also builds the offline maps of
            the time-discrete Gauss-Newton system (``ResidualDEIM.time_maps``).
    """

    problem: Any
    basis: Any
    mus: Any
    structure: Any
    template: Any
    batch: Any
    scheme: Any
    phi: Any
    free: Any
    projection: str = "galerkin"
    norm: Any = None
    residual_norm: bool = False
    linear: bool = True
    states: Any = None
    state_mus: Any = None
    coefficients: Any = None
    snapshots: Any = None
    n_unknowns: int | None = None
    manifold: Any = None
    time_mass: Any = None


class HyperReduction(ScimbaPytree):
    """Base class of the hyper-reductions (see the module docstring).

    A subclass implements :meth:`fit` and :meth:`linear_system`; it may
    implement :meth:`normal_system` (LSPG) and :meth:`residual_norm`. A
    hyper-reduction fitted on the states of a nonlinear model implements
    :meth:`galerkin` (and :meth:`lspg` when it gives the residual in a norm).
    """

    def fit(self, data: TrainingData) -> "HyperReduction":
        """The fitted copy (eager).

        Args:
            data: The training data.

        Returns:
            A fitted hyper-reduction of the same class.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    @property
    def fitted(self) -> bool:
        """Whether :meth:`fit` produced this object.

        Returns:
            True once fitted.
        """
        return bool(getattr(self, "_fitted", False))

    def online(self) -> "HyperReduction":
        """What the online stage passes to its compiled programs.

        Offline data the online methods do not read (training vectors,
        collateral modes) are dropped, so that a call flattens less.

        Returns:
            ``self`` by default.
        """
        return self

    def linear_system(self, problem: Any, mu: Any) -> tuple:
        """The Galerkin reduced system ``K a + f = 0`` of a linear problem.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.

        Returns:
            ``(K (n, n), f (n,))``.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def normal_system(self, problem: Any, mu: Any) -> tuple:
        """The LSPG normal equations ``K a + f = 0`` of a linear problem.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.

        Returns:
            ``(K (n, n), f (n,))``.

        Raises:
            NotImplementedError: When the hyper-reduction does not give the
                residual in the norm of the projection.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not give the LSPG normal equations"
        )

    def residual_norm(self, problem: Any, mu: Any, a: Any) -> Any:
        """``||R(Phi a)||_{X^{-1}}``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            A scalar.

        Raises:
            NotImplementedError: When the hyper-reduction does not give it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not give the residual norm"
        )

    def galerkin(self, problem: Any, mu: Any, a: Any = None) -> tuple:
        """The reduced Galerkin residual at ``a`` and its Jacobian.

        The entry a nonlinear reduced model calls at each Newton iterate; for
        data fitted on a linear problem it is ``(K a + f, K)``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``, or None (zero).

        Returns:
            ``(r (n,), J (n, n))``.
        """
        k, f = self.linear_system(problem, mu)
        return (f if a is None else k @ a + f), k

    def galerkin_tangent(self, problem: Any, mu: Any, a: Any, tangent: Any) -> tuple:
        """The Galerkin residual at ``a`` and its Jacobian on the columns ``tangent``.

        The entry of a nonlinear manifold ``decode = B phi(z)``: ``a = phi(z)``,
        ``tangent = T = d phi / dz``. By default :meth:`galerkin` then ``T^T J
        T``; an :class:`EmpiricalQuadrature` fitted in the tangent space assembles
        ``T^T J T`` entity by entity on its ``r`` columns.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.
            tangent: ``(n, r)``.

        Returns:
            ``(r (n,), T^T J T (r, r))``.
        """
        r, k = self.galerkin(problem, mu, a)
        return r, tangent.T @ k @ tangent

    def lspg(self, problem: Any, mu: Any, a: Any) -> tuple:
        """The Gauss-Newton system of ``min_a ||R(Phi a)||`` at ``a`` (nonlinear).

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            ``(g (n,), H (n, n))``: the gradient ``J^T W R`` and the
            Gauss-Newton matrix ``J^T W J`` of the (hyper-reduced) residual.

        Raises:
            NotImplementedError: When the hyper-reduction does not give the
                residual in a norm.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not give the LSPG system of a nonlinear model"
        )

    def retarget(self, data: TrainingData) -> "HyperReduction":
        """The same sample read on another ``data.phi`` (the closure route, eager).

        A manifold with ``modes=None`` fits the sample on a proxy basis, then
        re-reads it on the selection of the sample's closure DOFs.

        Args:
            data: The training data whose ``phi`` is the new trial matrix.

        Returns:
            A fitted hyper-reduction with the same entities and weights.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError(f"{type(self).__name__}.retarget")

    def n_entity_programs(self) -> int:
        """Entity programs (one cell or face each) evaluated by one online call.

        Returns:
            The count (the online cost, besides the reduced algebra).

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def report(self) -> dict:
        """What the fit chose, for the model's build report.

        Returns:
            A dict.
        """
        return {"hyper_reduction": type(self).__name__}


def sampled_modes(scheme: Any, plan: Any, phi: Any) -> tuple:
    """The rows of ``Phi`` on the closure of a sample, in the sampled-state layout.

    What ``pointwise.sampled_state(..., dofs=...)`` takes: per space
    ``(c, k, o, n)`` (``c`` cells of the plan, ``k`` DOF nodes per cell,
    ``o`` components, ``n`` modes), so that ``einsum(".n,n", modes, a)`` is
    the reduced state ``Phi a`` on the closure (zero on the constrained FEM
    DOFs; the sampled state writes the Dirichlet data there).

    Args:
        scheme: A concrete scheme of the problem.
        plan: The ``SamplePlan`` of the sample.
        phi: ``(N, n)``, the modes on the scheme's flat DOFs.

    Returns:
        One ``(c, k, o, n)`` array per space.
    """
    import numpy as np

    import scimba

    n = int(phi.shape[1])
    out = []
    offset = 0
    for t, shape in enumerate(scheme._dof_shapes):
        size = int(np.prod(shape))
        block = phi[offset : offset + size].reshape(tuple(shape) + (n,))
        offset += size
        if plan.family == "fem":
            rows = scimba.xp.asarray(plan.nodes[t])  # (c, k) global nodes
        else:
            rows = scimba.xp.asarray(plan.cells)  # (c,): (c, k, o, n) below
        out.append(scimba.xp.take(block, rows, axis=0))
    return tuple(out)


def closure_state(modes: tuple, a: Any) -> tuple:
    """``Phi a`` on the closure, per space ``(c, k, o)`` (see :func:`sampled_modes`).

    Args:
        modes: The output of :func:`sampled_modes`.
        a: ``(n,)``.

    Returns:
        One ``(c, k, o)`` array per space.
    """
    return tuple(m @ a for m in modes)
