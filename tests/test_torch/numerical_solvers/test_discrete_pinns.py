import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxvSpace
from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Square2D
from scimba_torch.integration.mesh_based_quadrature import RectangleMethod
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
)
from scimba_torch.neural_nets.coordinates_based_nets.features import (
    PeriodicMLP,
    PeriodicResNet,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.neural_nets.coordinates_based_nets.res_net import GenericResNet
from scimba_torch.neural_nets.coordinates_based_nets.scimba_module import ScimbaModule
from scimba_torch.numerical_solvers.abstract_projector import (
    AbstractNonlinearProjector,
)
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
    NaturalGradientProjector,
)
from scimba_torch.numerical_solvers.temporal_pde.discrete_pinn import (
    DiscretePINN,
    DiscretePINNImplicit,
)
from scimba_torch.numerical_solvers.temporal_pde.time_discrete import (
    TimeDiscreteAnagramProjector,
    TimeDiscreteCollocationProjector,
    TimeDiscreteNaturalGradientProjector,
)
from scimba_torch.physical_models.kinetic_pde.radiative_transfer import (
    RadiativeTransfer,
)
from scimba_torch.physical_models.temporal_pde.abstract_temporal_pde import TemporalPDE
from scimba_torch.physical_models.temporal_pde.transport_equation import (
    Transport1D,
    Transport1DImplicit,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

MLPS = [PeriodicMLP, PeriodicResNet, GenericMLP, GenericResNet]

INIT_PROJS = [CollocationProjector, NaturalGradientProjector]
PROJS = [
    TimeDiscreteCollocationProjector,
    TimeDiscreteNaturalGradientProjector,
    TimeDiscreteAnagramProjector,
]

SCHEMES_EXP = ["euler_exp", "rk2", "rk4"]
SCHEMES_IMP = ["euler_imp", "crank_nicolson", "sdirk2"]


def f_rhs(w, t, x, mu):
    x_ = x.get_components()
    return 0 * x_


def f_bc(w, t, x, n, mu):
    x_ = x.get_components()
    return 0 * x_


def f_ini(x, mu):
    return exact(LabelTensor(torch.zeros_like(x.x)), x)


def exact(t, x):
    x_ = x.get_components()
    t_ = t.get_components()

    x_ = (x_ - (t_ + 1) * torch.log(t_ + 1)) % 1

    return torch.sin(2 * torch.pi * x_)


def exact_foot(t, x, mu, dt):
    x_ = x.get_components()
    x_n = (1 + t) * torch.log(1 + t)
    x_np1 = (1 + t + dt) * torch.log(1 + t + dt)
    return x_ + x_n - x_np1


def a(t, x, mu):
    return 1 + torch.log(1 + t)


def compute_error(scheme, T, n_error=10):
    x, mu = scheme.pde.space.integrator.sample(n_error)

    predictions = scheme.pde.space.evaluate(x, mu).w

    T_ = LabelTensor(torch.ones_like(x.x) * T)
    expected = exact(T_, x)

    error = torch.mean(predictions.detach().cpu() - expected.detach().cpu())
    return torch.mean(error**2) ** 0.5


def create_discrete_pinn(
    use_rectangle_method: bool,
    bool_weak_bc: bool,
    mlp: ScimbaModule,
    proj_init: TimeDiscreteCollocationProjector,
    proj: TimeDiscreteCollocationProjector,
    scheme: str,
    adaptive_matrix_regularization: bool,
) -> DiscretePINN:
    if use_rectangle_method:
        domain_x = Cuboid([(0, 1)], is_main_domain=True)
        x_sampler = RectangleMethod
    else:
        domain_x = Segment1D((0, 1), is_main_domain=True)
        x_sampler = DomainSampler

    sampler = TensorizedSampler(
        [
            x_sampler(domain_x),
            UniformParametricSampler([]),
        ]
    )

    space = NNxSpace(
        1, 0, mlp, domain_x, sampler, layer_sizes=[5, 5], layer_structure=[5, 2]
    )

    pde = Transport1D(space, init=f_ini, f=f_rhs, g=f_bc)

    # START temporary fix related to https://gitlab.inria.fr/sciml/scimba/-/issues/315

    def functional_operator_bc(self, func, x, n, mu, theta):
        return func(x, mu, theta)

    pde.functional_operator_bc = functional_operator_bc.__get__(pde)

    # END temporary fix related to https://gitlab.inria.fr/sciml/scimba/-/issues/315

    projector_init = proj_init(
        space,
        rhs=pde.initial_condition,
        bool_weak_bc=bool_weak_bc,
        adaptive_matrix_regularization=adaptive_matrix_regularization,
    )
    projector = proj(
        pde,
        rhs=pde.initial_condition,
        bc_rhs=pde.bc_rhs,
        bool_weak_bc=bool_weak_bc,
        adaptive_matrix_regularization=adaptive_matrix_regularization,
    )

    scheme = DiscretePINN(
        pde,
        projector,
        projector_init=projector_init,
        scheme=scheme,
        bool_weak_bc=bool_weak_bc,
    )

    return scheme


def f_rhs_xvmu(w, t, x, v, mu):
    x_x, _ = x.get_components()
    return 0 * x_x


def f_bc_xvmu(w, t, x, v, n, mu):
    x_x, _ = x.get_components()
    return 0 * x_x


def f_ini_xvmu(x, v, mu):
    x_x, _ = x.get_components()
    t0 = LabelTensor(torch.zeros_like(x_x))
    return exact_xvmu(t0, x, v, mu)


def exact_xvmu(t, x, v, mu):
    x_x, x_y = x.get_components()
    v_x, v_y = v.get_components()
    t_1 = t.get_components()
    return (
        torch.exp(-((x_x - v_x * t_1) ** 2 * 300))
        * torch.exp(-((x_y - v_y * t_1) ** 2 * 300))
        * torch.exp(-((v_x - 1.0) ** 2 * 0.001))
        * torch.exp(-((v_y) ** 2 * 0.001))
    )


def create_discrete_pinn_xvmu(
    bool_weak_bc: bool,
    mlp: ScimbaModule,
    proj_init: TimeDiscreteCollocationProjector,
    proj: TimeDiscreteCollocationProjector,
    scheme: str,
    adaptive_matrix_regularization: bool,
) -> DiscretePINN:
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)

    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([]),
        ]
    )
    space = NNxvSpace(
        1, 0, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[15, 15]
    )
    pde = RadiativeTransfer(
        space, TemporalPDE, init=f_ini_xvmu, f=f_rhs_xvmu, g=f_bc_xvmu
    )

    projector_init = proj(pde, bool_weak_bc=False)
    projector = proj(pde, bool_weak_bc=bool_weak_bc)
    scheme = DiscretePINN(
        pde,
        projector,
        projector_init=projector_init,
        scheme=scheme,
        bool_weak_bc=bool_weak_bc,
    )

    return scheme


def compute_error_xvmu(scheme, T, n_error=10):
    x, v, mu = scheme.pde.space.integrator.sample(n_error)

    predictions = scheme.pde.space.evaluate(x, v, mu).w

    x_, _ = x.get_components()
    T_ = LabelTensor(torch.ones_like(x_) * T)
    expected = exact_xvmu(T_, x, v, mu)

    error = torch.mean(predictions.detach().cpu() - expected.detach().cpu())
    return torch.mean(error**2) ** 0.5


@pytest.mark.parametrize(
    "use_rectangle_method,bool_weak_bc", [(False, False), (False, True), (True, False)]
)
@pytest.mark.parametrize("mlp", [GenericMLP])
@pytest.mark.parametrize("proj_init", INIT_PROJS)
@pytest.mark.parametrize("proj", PROJS)
@pytest.mark.parametrize("scheme_str", ["euler_exp"])
@pytest.mark.parametrize("adaptive_matrix_regularization", [True, False])
def test_initialize_discrete_pinn(
    use_rectangle_method: bool,
    bool_weak_bc: bool,
    mlp: ScimbaModule,
    proj_init: AbstractNonlinearProjector,
    proj: AbstractNonlinearProjector,
    scheme_str: str,
    adaptive_matrix_regularization: bool,
):
    torch.random.manual_seed(0)

    scheme = create_discrete_pinn(
        use_rectangle_method,
        bool_weak_bc,
        mlp,
        proj_init,
        proj,
        scheme_str,
        adaptive_matrix_regularization,
    )
    epochs = 15 if proj == TimeDiscreteCollocationProjector else 5
    N_c = 150 if mlp == GenericMLP else 100
    scheme.initialization(
        epochs=epochs, verbose=False, n_collocation=N_c, n_bc_collocation=N_c
    )
    assert compute_error(scheme, T=0) < 1000


RUN_CASES = (
    # every (projector, scheme) pair on the plain setting
    [(False, False, pr, sc, False) for pr in PROJS for sc in SCHEMES_EXP]
    # weak BC (rk4 raises), rectangle sampler, adaptive regularization
    + [
        (False, True, TimeDiscreteCollocationProjector, "euler_exp", False),
        (False, True, TimeDiscreteCollocationProjector, "rk4", False),
        (True, False, TimeDiscreteCollocationProjector, "rk2", False),
        (False, False, TimeDiscreteNaturalGradientProjector, "rk2", True),
    ]
)


@pytest.mark.parametrize("mlp", [GenericMLP])
@pytest.mark.parametrize(
    "use_rectangle_method,bool_weak_bc,proj,scheme_str,adaptive_matrix_regularization",
    RUN_CASES,
)
def test_run_discrete_pinn(
    use_rectangle_method: bool,
    bool_weak_bc: bool,
    mlp: ScimbaModule,
    proj: AbstractNonlinearProjector,
    scheme_str: str,
    adaptive_matrix_regularization: bool,
):
    torch.random.manual_seed(0)

    proj_init = CollocationProjector
    scheme = create_discrete_pinn(
        use_rectangle_method,
        bool_weak_bc,
        mlp,
        proj_init,
        proj,
        scheme_str,
        adaptive_matrix_regularization,
    )
    epochs = 10 if proj == TimeDiscreteCollocationProjector else 3
    scheme.initialization(
        epochs=epochs, verbose=False, n_collocation=10, n_bc_collocation=10
    )

    T_end = 0.001
    dt = T_end / 2

    if bool_weak_bc and scheme_str == "rk4":
        with pytest.raises(NotImplementedError):
            scheme.solve(
                dt=dt,
                final_time=T_end,
                epochs=epochs,
                n_collocation=10,
                n_bc_collocation=10,
                verbose=False,
            )
    else:
        scheme.solve(
            dt=dt,
            final_time=T_end,
            epochs=epochs,
            n_collocation=10,
            n_bc_collocation=10,
            verbose=False,
        )
        assert compute_error(scheme, T=T_end) < 1000


proj_xvmu_types = [TimeDiscreteCollocationProjector, TimeDiscreteAnagramProjector]


@pytest.mark.parametrize("bool_weak_bc", [True, False])
@pytest.mark.parametrize("mlp", [GenericMLP])
@pytest.mark.parametrize("proj_init", [CollocationProjector])
@pytest.mark.parametrize("proj", proj_xvmu_types)
@pytest.mark.parametrize("scheme_str", SCHEMES_EXP)
@pytest.mark.parametrize("adaptive_matrix_regularization", [False])
def test_run_discrete_pinn_xvmu(
    bool_weak_bc: bool,
    mlp: ScimbaModule,
    proj_init: AbstractNonlinearProjector,
    proj: AbstractNonlinearProjector,
    scheme_str: str,
    adaptive_matrix_regularization: bool,
):
    torch.random.manual_seed(0)

    scheme = create_discrete_pinn_xvmu(
        bool_weak_bc, mlp, proj_init, proj, scheme_str, adaptive_matrix_regularization
    )
    epochs = 10 if proj == TimeDiscreteCollocationProjector else 3
    scheme.initialization(
        epochs=epochs, verbose=False, n_collocation=10, n_bc_collocation=10
    )

    T_end = 0.001
    dt = T_end / 2

    if scheme_str == "rk4":
        with pytest.raises(NotImplementedError):
            scheme.solve(
                dt=dt,
                final_time=T_end,
                epochs=epochs,
                n_collocation=10,
                n_bc_collocation=10,
                verbose=False,
            )
    else:
        scheme.solve(
            dt=dt,
            final_time=T_end,
            epochs=epochs,
            n_collocation=10,
            n_bc_collocation=10,
            verbose=False,
        )
        assert compute_error_xvmu(scheme, T=T_end) < 1000


def create_discrete_pinn_implicit(
    use_rectangle_method: bool,
    mlp,
    proj: AbstractNonlinearProjector,
    scheme_str: str,
) -> DiscretePINNImplicit:
    if use_rectangle_method:
        domain_x = Cuboid([(0, 1)], is_main_domain=True)
        x_sampler = RectangleMethod
    else:
        domain_x = Segment1D((0, 1), is_main_domain=True)
        x_sampler = DomainSampler

    sampler = TensorizedSampler(
        [
            x_sampler(domain_x),
            UniformParametricSampler([]),
        ]
    )

    space = NNxSpace(1, 0, mlp, domain_x, sampler, layer_sizes=[5])

    pde = Transport1D(space, init=f_ini, f=f_rhs, g=f_bc)
    pde_imp = Transport1DImplicit(space, init=f_ini, f=f_rhs, g=f_bc)
    dt = 1e-3
    alpha = 1.0
    projector_init = proj(pde, rhs=f_ini)
    projector = proj(pde_imp, rhs=f_ini, dt=dt, alpha=alpha)

    scheme = DiscretePINNImplicit(
        pde,
        pde_imp,
        projector,
        projector_init=projector_init,
        type_scheme="implicit",
        scheme=scheme_str,
    )
    return scheme


@pytest.mark.parametrize("use_rectangle_method", [True, False])
@pytest.mark.parametrize("mlp", [GenericMLP])
@pytest.mark.parametrize("proj", PROJS)
@pytest.mark.parametrize("scheme_str", ["euler_imp"])
def test_initialize_discrete_pinn_implicit(use_rectangle_method, mlp, proj, scheme_str):
    torch.random.manual_seed(0)
    scheme = create_discrete_pinn_implicit(use_rectangle_method, mlp, proj, scheme_str)
    scheme.initialization(epochs=5, verbose=False, n_collocation=5, n_bc_collocation=5)
    assert compute_error(scheme, T=0) < 1e6


@pytest.mark.parametrize("use_rectangle_method", [False])
@pytest.mark.parametrize("mlp", [GenericMLP])
@pytest.mark.parametrize("proj", PROJS)
@pytest.mark.parametrize("scheme_str", SCHEMES_IMP)
def test_run_discrete_pinn_implicit(use_rectangle_method, mlp, proj, scheme_str):
    torch.random.manual_seed(0)
    scheme = create_discrete_pinn_implicit(use_rectangle_method, mlp, proj, scheme_str)
    scheme.initialization(epochs=3, verbose=False, n_collocation=5, n_bc_collocation=5)
    T_end = 0.001
    dt = T_end / 2
    scheme.solve(
        dt=dt,
        final_time=T_end,
        epochs=3,
        n_collocation=5,
        n_bc_collocation=5,
        verbose=False,
    )
    assert compute_error(scheme, T=T_end) < 1e6
