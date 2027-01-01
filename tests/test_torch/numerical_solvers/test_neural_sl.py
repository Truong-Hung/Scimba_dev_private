import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxvSpace
from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.mesh_based_quadrature import RectangleMethod
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySamplerOnCuboid,
)
from scimba_torch.neural_nets.coordinates_based_nets.features import (
    PeriodicMLP,
    PeriodicResNet,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.neural_nets.coordinates_based_nets.res_net import GenericResNet
from scimba_torch.neural_nets.coordinates_based_nets.scimba_module import ScimbaModule
from scimba_torch.numerical_solvers.abstract_projector import AbstractNonlinearProjector
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
    NaturalGradientProjector,
)
from scimba_torch.numerical_solvers.temporal_pde.neural_semilagrangian import (
    Characteristic,
    NeuralSemiLagrangian,
)
from scimba_torch.physical_models.kinetic_pde.vlasov import Vlasov
from scimba_torch.physical_models.temporal_pde.advection_diffusion_equation import (
    AdvectionReactionDiffusionDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

MLPS = [PeriodicMLP, PeriodicResNet, GenericMLP, GenericResNet]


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
    return torch.mean(error**2) ** 10


def create_space_pde(
    use_rectangle_method: bool,
    mlp: ScimbaModule,
    proj: AbstractNonlinearProjector,
    has_exact_foot: bool,
    constant_advection: bool = False,
    diffusion_coeff: float = 0.0,
    kind_diffusion: str = "directionwise",
) -> tuple[NNxSpace, AdvectionReactionDiffusionDirichletStrongForm]:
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

    k_args = {}
    if constant_advection:
        k_args["constant_advection"] = True
    else:
        k_args["a"] = a

    space = NNxSpace(1, 0, mlp, domain_x, sampler, layer_sizes=[15, 15])
    pde = AdvectionReactionDiffusionDirichletStrongForm(
        space,
        u0=f_ini,
        zero_diffusion=True,
        **k_args,
    )

    return space, pde


def create_neural_sl(
    use_rectangle_method: bool,
    mlp: ScimbaModule,
    proj: AbstractNonlinearProjector,
    has_exact_foot: bool,
    constant_advection: bool = False,
    diffusion_coeff: float = 0.0,
    kind_diffusion: str = "directionwise",
) -> NeuralSemiLagrangian:
    space, pde = create_space_pde(
        use_rectangle_method,
        mlp,
        proj,
        has_exact_foot,
        constant_advection,
        diffusion_coeff,
        kind_diffusion,
    )

    kwargs = {"periodic": True}
    if diffusion_coeff > 0.0:
        kwargs["diffusion_coefficient"] = diffusion_coeff
    if not kind_diffusion == "directionwise":
        kwargs["kind_diffusion"] = kind_diffusion
    if has_exact_foot:
        kwargs["exact_foot"] = exact_foot

    characteristic = Characteristic(pde, **kwargs)

    projector = proj(space, rhs=f_ini)
    scheme = NeuralSemiLagrangian(characteristic, projector)

    return scheme


@pytest.mark.parametrize(
    "use_rectangle_method,mlp,proj",
    [
        (False, m, pr)
        for m in MLPS
        for pr in [CollocationProjector, NaturalGradientProjector]
    ]
    + [
        (True, GenericMLP, CollocationProjector),
        (True, GenericMLP, NaturalGradientProjector),
    ],
)
def test_initialize_neural_sl(
    use_rectangle_method: bool, mlp: ScimbaModule, proj: AbstractNonlinearProjector
):
    torch.random.manual_seed(0)

    scheme = create_neural_sl(use_rectangle_method, mlp, proj, False)
    epochs = 5 if proj == NaturalGradientProjector else 15
    N_c = 150 if mlp == GenericMLP else 100
    scheme.initialization(epochs=epochs, verbose=False, n_collocation=N_c)
    assert compute_error(scheme, T=0) < 1000


RUN_SL_CASES = [
    # (time_discretization, has_exact_foot, constant_advection, diffusion_coeff, kind)
    (td, ef, ca, 0.0, "directionwise")
    for td in ["euler_exp", "rk4"]
    for ef in [False, True]
    for ca in [True, False]
] + [
    ("euler_exp", False, False, 1.0, k)
    for k in ["simplex", "directionwise", "hypercube"]
]


@pytest.mark.parametrize("proj", [NaturalGradientProjector])
@pytest.mark.parametrize(
    "time_discretization,has_exact_foot,constant_advection,diffusion_coeff,kind_diffusion",
    RUN_SL_CASES,
)
def test_run_neural_sl(
    proj: AbstractNonlinearProjector,
    time_discretization: str,
    has_exact_foot: bool,
    constant_advection: bool,
    diffusion_coeff: float,
    kind_diffusion: str,
):
    torch.random.manual_seed(0)

    scheme = create_neural_sl(
        False,
        PeriodicMLP,
        proj,
        has_exact_foot,
        constant_advection=constant_advection,
        diffusion_coeff=diffusion_coeff,
        kind_diffusion=kind_diffusion,
    )
    scheme.scheme = time_discretization
    epochs = 5 if proj == NaturalGradientProjector else 15
    scheme.initialization(epochs=epochs, verbose=False, n_collocation=100)

    T_end = 0.001
    dt = T_end / 2

    scheme.solve(
        dt=dt,
        final_time=T_end,
        epochs=epochs,
        n_collocation=100,
        verbose=False,
        scheme=time_discretization,
    )
    assert compute_error(scheme, T=T_end) < 1000


def create_neural_sl_dirichlet(dirichlet_type: str) -> NeuralSemiLagrangian:
    space, pde = create_space_pde(
        False, GenericMLP, NaturalGradientProjector, True, True
    )

    if dirichlet_type == "function":

        def dirichlet(
            w: torch.Tensor, x: LabelTensor, mu: LabelTensor, t: float, dt: float
        ) -> torch.Tensor:
            x_ = x.get_components()
            w[x_ < 0] = 1
            return w

    elif dirichlet_type == "list":

        def left_bc(x: LabelTensor, mu: LabelTensor, t: float):
            x_ = x.get_components()
            return torch.ones_like(x_)

        right_bc = None

        dirichlet = [[left_bc, right_bc]]
    else:
        raise ValueError("dirichlet_type must be 'function' or 'list'")

    characteristic = Characteristic(pde, dirichlet=dirichlet, exact_foot=exact_foot)

    projector = NaturalGradientProjector(space, rhs=f_ini)
    scheme = NeuralSemiLagrangian(characteristic, projector)

    return scheme


@pytest.mark.parametrize("dirichlet_type", ["function", "list"])
def test_initialize_neural_sl_dirichlet(dirichlet_type: str):
    torch.random.manual_seed(0)

    scheme = create_neural_sl_dirichlet(dirichlet_type)
    epochs = 5
    N_c = 150
    scheme.initialization(epochs=epochs, verbose=False, n_collocation=N_c)
    assert compute_error(scheme, T=0) < 1000


@pytest.mark.parametrize("dirichlet_type", ["function", "list"])
def test_run_neural_sl_dirichlet(dirichlet_type: str):
    torch.random.manual_seed(0)

    scheme = create_neural_sl_dirichlet(dirichlet_type)
    scheme.initialization(epochs=5, verbose=False, n_collocation=100)

    T_end = 0.001
    dt = T_end / 2

    scheme.solve(dt=dt, final_time=T_end, epochs=5, n_collocation=100, verbose=False)
    assert compute_error(scheme, T=T_end) < 1000


PI = torch.pi
SQRT_2_PI = (2 * PI) ** 0.5


def initial_condition(x, v, mu):
    v_ = v.get_components()
    return torch.exp(-(v_**2) / 2) / SQRT_2_PI


def electric_field(t, x, mu):
    x_ = x.get_components()
    return torch.sin(x_)


def create_neural_sl_kinetic(
    mlp: ScimbaModule,
    proj: AbstractNonlinearProjector,
    diffusion_coeff: float = 0.0,
    kind_diffusion: str = "directionwise",
) -> NeuralSemiLagrangian:
    domain_x = Segment1D((0, 2 * PI), is_main_domain=True)
    domain_v = Segment1D((-6, 6))
    domain_mu = []

    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySamplerOnCuboid(domain_v),
            UniformParametricSampler(domain_mu),
        ]
    )

    space = NNxvSpace(1, 0, mlp, domain_x, domain_x, sampler, layer_sizes=[15, 15])
    pde = Vlasov(
        space,
        initial_condition=initial_condition,
        electric_field=electric_field,
    )

    kwargs = {"periodic": True}
    if diffusion_coeff > 0.0:
        kwargs["diffusion_coefficient"] = diffusion_coeff
    if not kind_diffusion == "directionwise":
        kwargs["kind_diffusion"] = kind_diffusion

    characteristic = Characteristic(pde, **kwargs)

    projector = proj(space)
    scheme = NeuralSemiLagrangian(characteristic, projector)

    return scheme


@pytest.mark.parametrize("proj", [NaturalGradientProjector])
@pytest.mark.parametrize("time_discretization", ["rk4"])
@pytest.mark.parametrize("diffusion_coeff", [0.0])
@pytest.mark.parametrize("kind_diffusion", ["directionwise"])
def test_run_neural_sl_kinetic(
    proj: AbstractNonlinearProjector,
    time_discretization: str,
    diffusion_coeff: float,
    kind_diffusion: str,
):
    torch.random.manual_seed(0)

    scheme = create_neural_sl_kinetic(
        GenericMLP,
        proj,
        diffusion_coeff=diffusion_coeff,
        kind_diffusion=kind_diffusion,
    )
    scheme.scheme = time_discretization
    epochs = 5 if proj == NaturalGradientProjector else 15
    scheme.initialization(epochs=epochs, verbose=False, n_collocation=100)

    T_end = 0.001
    dt = T_end / 2

    scheme.solve(
        dt=dt, final_time=T_end, epochs=epochs, n_collocation=100, verbose=False
    )
    # assert compute_error(scheme, T=T_end) < 1000


# pde test: 2D rotating transport
def advection(t, xy, mu):
    x, y = xy.get_components()
    return torch.cat((-2 * torch.pi * y, 2 * torch.pi * x), dim=1)


def exact_solution(t, xy, mu):
    x, y = xy.get_components()
    t_ = t.get_components()
    c, v = mu.get_components()
    x_t = torch.cos(2 * torch.pi * t_)
    y_t = torch.sin(2 * torch.pi * t_)
    return 1 + torch.exp(-0.5 / v**2 * ((x - c * x_t) ** 2 + (y - c * y_t) ** 2))


def initial_condition_2d(xy, mu):
    t = LabelTensor(torch.zeros((xy.shape[0], 1)))
    return exact_solution(t, xy, mu)


def create_neural_sl_2d(
    mlp: ScimbaModule,
    proj: AbstractNonlinearProjector,
    diffusion_coeff: float = 0.0,
    kind_diffusion: str = "directionwise",
) -> NeuralSemiLagrangian:
    domain_x = Square2D([(0, 1), (0, 1)], is_main_domain=True)
    x_sampler = DomainSampler

    sampler = TensorizedSampler(
        [
            x_sampler(domain_x),
            UniformParametricSampler([(0, 1), (0, 1)]),
        ]
    )

    space = NNxSpace(1, 2, mlp, domain_x, sampler, layer_sizes=[15, 15])
    pde = AdvectionReactionDiffusionDirichletStrongForm(
        space,
        u0=initial_condition_2d,
        zero_diffusion=True,
        a=advection,
    )

    kwargs = {
        "diffusion_coefficient": diffusion_coeff,
        "kind_diffusion": kind_diffusion,
    }

    characteristic = Characteristic(pde, **kwargs)

    projector = proj(space, rhs=f_ini)
    scheme = NeuralSemiLagrangian(characteristic, projector)

    return scheme


@pytest.mark.parametrize("proj", [NaturalGradientProjector])
@pytest.mark.parametrize("time_discretization", ["rk4"])
@pytest.mark.parametrize(
    "diffusion_coeff,kind_diffusion",
    [(0.0, "directionwise"), (1.0, "simplex"), (1.0, "hypercube")],
)
def test_run_neural_sl_2d(
    proj: AbstractNonlinearProjector,
    time_discretization: str,
    diffusion_coeff: float,
    kind_diffusion: str,
):
    torch.random.manual_seed(0)

    scheme = create_neural_sl_2d(
        GenericMLP,
        proj,
        diffusion_coeff=diffusion_coeff,
        kind_diffusion=kind_diffusion,
    )
    scheme.scheme = time_discretization
    epochs = 5 if proj == NaturalGradientProjector else 15
    scheme.initialization(epochs=epochs, verbose=False, n_collocation=100)

    T_end = 0.001
    dt = T_end / 2

    scheme.solve(
        dt=dt, final_time=T_end, epochs=epochs, n_collocation=100, verbose=False
    )
