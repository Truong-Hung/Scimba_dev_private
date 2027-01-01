"""``DGEllipticApproximationSpace(warm_start=True)``: the FWI's warm-start contract.

The space starts each solve from its ``warm_state``; the cotangents of the two
starts are the solution and the adjoint, which is how
``Projector.project_persistent_state`` (and ``build_one_step_optim(persistent=
True)``) read the next state. A learned reaction coefficient on 3 x 3 Q2 cells,
matrix-free BiCGSTAB: the smallest case with Dirichlet rows and a Krylov solve
whose start matters.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    DGEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_inverse_linear_problem import (  # noqa: E501
    LaplacianReactionWeakFormLearnableCoeff,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual

ORDER = 2
NEWTON = {"max_iter": 1, "tol": 1e-10, "cg_solver": "bicgstab", "max_iter_linear": 500}


def _zero(x):
    return scimba.xp.zeros(1)


def _source(x):
    return scimba.xp.array(1.0)


def _space(warm_start):
    net = MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    coefficient = ApproximationSpace({"x": 2}, [(net, "scalar", None)])
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianReactionWeakFormLearnableCoeff(dim=2, c=coefficient, f=_source),
        dirichlet=_zero,
    )
    mesh = cartesian_mesh(n_cells=(3, 3), quad_order=2 * ORDER + 2)
    scheme = EllipticFEscheme(model, lagrange_space(mesh, ORDER, by_logical=False))
    return DGEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1},
        list_assemblers=[scheme],
        model_type="x_dofsl",
        matrix_free=True,
        newton_kwargs=NEWTON,
        warm_start=warm_start,
    )


def _cold_solution(space):
    scheme = space.assemblers[0]
    dofs, report = type(scheme).solve_pure(scheme, matrix_free=True, **NEWTON)
    return scheme, dofs, report


def test_the_starts_cotangents_are_the_solution_and_the_adjoint():
    """``d L / d state = (u, lambda)``, ``J^T lambda = -dL/du``, whatever ``L``.

    The sign is the backward rule's (it solves for the negated cotangent);
    what matters is that the next step's adjoint starts from the same vector.
    """
    space = _space(True)
    scheme, u, _ = _cold_solution(space)
    # Before the trace: get_intermediate_values stores its (traced) DOFs into
    # the assemblers of the space it closes over.
    jacobian = type(scheme)._jacobian_scheme(scheme, u)

    def loss(state):
        dofs = space.with_warm_state(state).get_intermediate_values()[0]
        return 0.5 * scimba.xp.sum(dofs**2)

    cotangents = scimba.grad(loss)(space.warm_state)
    new_u = cotangents["dofsl_init"][0]
    lam = cotangents["adjoint_init"][0].reshape(-1)
    # measured 0.0: the same BiCGSTAB from the same start
    assert float(scimba.xp.max(scimba.xp.abs(new_u - u))) < 1e-9
    # dL/du = u; measured 7e-12 (the adjoint BiCGSTAB at 1e-10)
    assert float(scimba.xp.max(scimba.xp.abs(jacobian.T @ lam + u.reshape(-1)))) < 1e-8


def test_a_start_at_the_solution_costs_no_iteration():
    """The state is read: started from ``u``, the Krylov has nothing to do."""
    space = _space(True)
    _, u, cold = _cold_solution(space)
    state = {"dofsl_init": (u,), "adjoint_init": space.warm_state["adjoint_init"]}
    warm = space.with_warm_state(state)
    scheme = warm.assemblers[0]
    _, report = type(scheme).solve_pure(
        scheme, warm._starts(0)[0], matrix_free=True, **NEWTON
    )
    # measured 9 cold, 0 warm
    assert int(cold.n_linear) > 5
    assert int(report.n_linear) <= 1


def test_the_warm_state_is_not_a_parameter():
    """Only the coefficient's network learns, with or without the state."""
    n_active = []
    for warm_start in (False, True):
        active, _ = auto_partition(_space(warm_start))
        n_active.append(int(scimba.xp.size(scimba.ravel(active)[0])))
    # MLP 2 -> [4] -> 1: 3 * 4 + 5 * 1
    assert n_active == [17, 17]


def test_without_warm_start_the_space_is_unchanged():
    """``warm_start=False`` (the default): no state, the cold solve's DOFs."""
    space = _space(False)
    assert space.warm_state is None
    with pytest.raises(TypeError, match="warm_start=False"):
        space.with_warm_state({})
    _, u, _ = _cold_solution(space)
    dofs = space.get_intermediate_values()[0][0]
    # same solve; GPU reductions leave 7e-18 (measured on CI)
    assert float(scimba.xp.max(scimba.xp.abs(dofs - u))) < 1e-14


class _DataFit(AbstractPhysicalModel):
    def __init__(self, data):
        super().__init__(
            main_domain=Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
        )
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x_dofsl", data=data
        )


def _target(x):
    return (0.05 * scimba.xp.sin(3.0 * x[0]) * x[1]).reshape(1)


def _persistent(chunks, epochs):
    """``chunks`` calls of ``project_persistent_state``, each ``epochs`` steps."""
    space = _space(True)
    x = scimba.xp.asarray(np.random.default_rng(0).uniform(0.1, 0.9, (10, 2)))
    model = _DataFit((x, scimba.vmap(_target)(x)))
    sampler = TensorizedSampler(
        [DomainSampler(model.main_domain)], bc=False, data_samplers=model.data_residuals
    )
    projector = Projector(model, space, sampler, optimizer="L-BFGS")
    key = scimba.random.key(0)
    for _ in range(chunks):
        key, projector = projector.project_persistent_state(
            key, projector.space, epochs, n_dl_colloc=10, scan_chunk=epochs
        )
    return np.asarray(projector.losses.losses_history["total"]).reshape(-1)


def test_a_persistent_projection_resumes_its_last_evaluation(monkeypatch):
    """Two calls of 3 steps are one call of 6: the second call resumes the
    evaluation the first ended with (the same number of solves, no
    evaluation of the same point again) and runs the step program the first
    compiled."""
    import jax

    from scimba_jax.nonlinear_approximation.numerical_solvers import projectors

    solves = []
    original = DGEllipticApproximationSpace.get_intermediate_values

    def counted(self):
        values = original(self)
        jax.debug.callback(lambda: solves.append(1))
        return values

    monkeypatch.setattr(
        DGEllipticApproximationSpace, "get_intermediate_values", counted
    )
    once = _persistent(1, 6)
    n_once = len(solves)
    size = projectors._scan_train_persistent._cache_size()
    twice = _persistent(2, 3)
    np.testing.assert_allclose(twice, once, rtol=1e-10)
    assert len(solves) - n_once == n_once
    assert projectors._scan_train_persistent._cache_size() <= size + 1
