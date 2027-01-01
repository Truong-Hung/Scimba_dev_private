r"""Training a ``ClosedScheme`` through ``GalerkinEllipticApproximationSpace``.

- the space evaluates ``u_h + g`` with ``g = G(alpha)`` read from the DOFs it
  is given (the closed solve then ``variables.evaluate``);
- the residual Jacobian ENG assembles by the chain rule (the direct path
  through ``G`` plus ``d alpha / d theta`` of the implicit solve) is the
  reverse-mode Jacobian of the values, for a non-local ``G(alpha)``;
- the data loss of ``g(x)`` (``FieldClosure``) decreases under the
  ``Projector`` (the target is the exact solution of the discretised PDE).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.closed_scheme import (
    ClosedScheme,
    FieldClosure,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    GalerkinEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    _residual_jacobians,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_postprocessing_op import ClosureOp
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual

xp = scimba.xp
pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="derivatives through the solve: JAX"
)


def _identity(x, u):
    return xp.eye(2)


def _cubic(x, u):
    return 3.0 * u[0] ** 2


def _f(x):
    """``-Delta u + 3 u^3`` of ``u = sin(pi x) sin(pi y)``."""
    u = xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1])
    return 2.0 * np.pi**2 * u + 3.0 * u**3


def _zero(x):
    return xp.zeros(1)


def _target(x):
    return (xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1])).reshape(1)


class _DataFit(AbstractPhysicalModel):
    def __init__(self, domain, data):
        super().__init__(main_domain=domain)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x_dofsl", data=data
        )


def _setup(kind):
    mesh = cartesian_mesh([3, 3], quad_order=4)
    w = VariablesFE(basis=lagrange_basis(mesh, 2), nb_variables=1)
    v = VariablesFE(
        basis=lagrange_basis(mesh, 1), nb_variables=1, post_processing=ClosureOp(w)
    )
    form = NLEllipticWeakForm(dim=2, A=_identity, c=_cubic, f=_f)
    inner = EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero), v
    )
    key = scimba.random.key(0)
    if kind == "field":
        closure = FieldClosure(MLP(2, 1, hidden_sizes=[6], key=key), w)
    else:
        n_v, n_w = int(v.dofsl.shape[0]), int(w.dofsl.shape[0])
        closure = MLP(n_v, n_w, hidden_sizes=[4], key=key)
    closed = ClosedScheme(inner, closure)
    space = GalerkinEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1},
        list_assemblers=[closed],
        model_type="x_dofsl",
        newton_kwargs={"tol": 1e-12, "max_iter": 20},
    )
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    x_obs = xp.asarray(np.random.default_rng(0).uniform(0.05, 0.95, (12, 2)))
    model = _DataFit(domain, (x_obs, scimba.vmap(_target)(x_obs)))
    sampler = TensorizedSampler(
        [DomainSampler(domain)], bc=False, data_samplers=model.data_residuals
    )
    return closed, space, Projector(model, space, sampler), sampler, x_obs


def test_the_space_evaluates_the_closed_field():
    closed, space, _, _, x_obs = _setup("alpha")
    (u_fn,) = space.create_variables()
    (dofs,) = space.get_intermediate_values()
    got = scimba.vmap(u_fn, in_axes=(None, 0, None))(space, x_obs, dofs)
    ClosedScheme.solve(closed, tol=1e-12)
    want = closed.variables.evaluate(x_obs)
    assert float(np.max(np.abs(np.asarray(got) - np.asarray(want)))) < 1e-12


def test_eng_jacobian_is_the_jacobian_through_the_solve():
    """``G(alpha)``: both paths, through ``G`` and through the solve."""
    _, space, projector, sampler, _ = _setup("alpha")
    opt = projector.optimizer
    _, samples = sampler.sample(scimba.random.key(1), 4, n_dl=12)
    (out,) = [
        o
        for o in _residual_jacobians(
            opt.evaluator, space, samples, opt.partition, opt.combine, {}
        )
        if o[0] == "data"
    ]
    jac = out[4]
    active, frozen = opt.partition(space)
    theta, unravel = scimba.ravel(active)
    (u_fn,) = space.create_variables()
    points = samples["data"][0]

    def values(t):
        moved = opt.combine(unravel(t), frozen)
        (dofs,) = moved.get_intermediate_values()
        return scimba.vmap(u_fn, in_axes=(None, 0, None))(moved, points, dofs)

    reference = scimba.jacrev(lambda t: values(t).reshape(-1))(theta)
    jac = np.asarray(jac).reshape(reference.shape)
    reference = np.asarray(reference)
    assert np.linalg.norm(jac - reference) < 1e-10 * np.linalg.norm(reference)


def test_the_data_loss_decreases():
    _, space, projector, _, _ = _setup("field")
    key, projector = projector.project(scimba.random.key(2), space, 15, n_dl_colloc=12)
    history = np.asarray(projector.losses.losses_history["total"]).reshape(-1)
    assert history[-1] < 0.2 * history[0]
