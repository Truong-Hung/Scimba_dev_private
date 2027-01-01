import uuid

import numpy
import pytest
import torch

from scimba_torch.approximation_space.abstract_space import (
    AbstractApproxSpace,
)
from scimba_torch.approximation_space.nn_space import NNxSpace, NNxvSpace
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Disk2D, Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.abstract_projector import (
    AbstractNonlinearProjector,
)
from scimba_torch.numerical_solvers.temporal_pde.time_discrete import (
    ExplicitTimeDiscreteScheme,
    TimeDiscreteAnagramProjector,
    TimeDiscreteCollocationProjector,
    TimeDiscreteNaturalGradientProjector,
)
from scimba_torch.physical_models.kinetic_pde.radiative_transfer import (
    RadiativeTransfer,
)
from scimba_torch.physical_models.temporal_pde.abstract_temporal_pde import TemporalPDE
from scimba_torch.utils.paths import get_filepath_for_save
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor

N_COLOC = 11
N_BC_COLOC = 13
NB_EPOCHS = 10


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


def initial_condition(xy, mu):
    t = LabelTensor(torch.zeros((xy.shape[0], 1)))
    return exact_solution(t, xy, mu)


class RotatingTransport(TemporalPDE):
    def __init__(self, space: AbstractApproxSpace):
        self.space = space
        self.advection = advection
        self.exact_sol = exact_solution

    def initial_condition(self, xy, mu):
        t = LabelTensor(torch.zeros((xy.shape[0], 1)))
        return self.exact_sol(t, xy, mu)

    def grad(self, w, z):
        return self.space.grad(w, z)

    def rhs(self, w, t, xy, mu):
        x, _ = xy.get_components()
        return 0 * x

    def bc_rhs(self, w, t, xy, n, mu):
        x, _ = xy.get_components()
        return 0 * x

    def bc_rhs_without_t(self, xy, n, mu):
        x, _ = xy.get_components()
        return 0 * x

    def time_operator(self, w, t, xy, mu):
        return self.grad(w, t)

    def space_operator(self, w, t, xy, mu):
        grad_u = torch.cat(list(self.grad(w.get_components(), xy)), dim=1)
        res = torch.einsum("bi,bi-> b", self.advection(t, xy, mu), grad_u)[..., None]
        return res

    def bc_operator(self, w, t, xy, n, mu):
        comp = w.get_components()
        if isinstance(comp, torch.Tensor):
            return comp
        else:
            return torch.concatenate(comp, dim=-1)

    def functional_operator_bc(self, func, x, n, mu, theta):
        return func(x, mu, theta)


def create_pde_test(layer_sizes=[8, 16, 8]):
    domain_x = Disk2D((0, 0), 1, is_main_domain=True)
    domain_mu = [[0.3, 0.3], [0.1, 0.1]]

    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )
    space = NNxSpace(1, 2, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    pde = RotatingTransport(space)
    return pde


def f_rhs(w, t, x, v, mu):
    x_x, x_y = x.get_components()
    return 0 * x_x


def f_bc(w, t, x, v, n, mu):
    x1 = x.get_components()
    return 0 * x1


def f_ini(x, v, mu):
    x_x, _ = x.get_components()
    t0 = LabelTensor(torch.zeros_like(x_x))
    return exact(t0, x, v, mu)


def exact(t, x, v, mu):
    x_x, x_y = x.get_components()
    v_x, v_y = v.get_components()
    t_1 = t.get_components()
    return (
        torch.exp(-((x_x - v_x * t_1) ** 2 * 300))
        * torch.exp(-((x_y - v_y * t_1) ** 2 * 300))
        * torch.exp(-((v_x - 1.0) ** 2 * 0.001))
        * torch.exp(-((v_y) ** 2 * 0.001))
    )


def create_pde_xvmu_test(layer_sizes=[8, 16, 8]):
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
        1, 0, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[40, 40]
    )
    pde = RadiativeTransfer(space, TemporalPDE, init=f_ini, f=f_rhs, g=f_bc)

    return pde


def plot_results(f, sampler, T, iter=None, n_visu=3):
    # print("\n\nYES\n\n")
    assert callable(f)
    assert callable(sampler)
    assert isinstance(T, float)
    if iter is not None:
        assert isinstance(iter, int)
    assert isinstance(n_visu, int)

    data = sampler(n_visu)
    assert isinstance(data, tuple)
    assert all(isinstance(v, LabelTensor) for v in data)
    predictions = f(*data)
    assert isinstance(predictions, MultiLabelTensor)


bool_weak_bc_s = [True, False]


@pytest.mark.parametrize("bool_weak_bc", bool_weak_bc_s)
def test_TimeDiscreteCollocationProjector_init(bool_weak_bc):
    pde = create_pde_test()
    projector = TimeDiscreteCollocationProjector(pde, rhs=initial_condition)

    assert projector.pde is pde
    assert projector.rhs is initial_condition
    assert not projector.bool_weak_bc
    assert hasattr(projector, "bc_weight")
    assert projector.type_projection == "L2"
    assert len(projector.losses.losses_dict) == 1

    projector = TimeDiscreteCollocationProjector(pde, bool_weak_bc=bool_weak_bc)

    assert projector.bool_weak_bc is bool_weak_bc
    assert projector.type_projection == "L2"
    assert len(projector.losses.losses_dict) == 2 if bool_weak_bc else 1

    projector = TimeDiscreteCollocationProjector(
        pde, bool_weak_bc=bool_weak_bc, type_projection="L2"
    )

    assert projector.bool_weak_bc is bool_weak_bc
    assert projector.type_projection == "L2"
    assert len(projector.losses.losses_dict) == 2 if bool_weak_bc else 1

    projector = TimeDiscreteCollocationProjector(
        pde, bool_weak_bc=bool_weak_bc, type_projection="L1"
    )

    assert projector.bool_weak_bc is bool_weak_bc
    assert projector.type_projection == "L1"
    assert len(projector.losses.losses_dict) == 2 if bool_weak_bc else 1

    projector = TimeDiscreteCollocationProjector(
        pde, bool_weak_bc=bool_weak_bc, type_projection="H1"
    )

    assert projector.bool_weak_bc is bool_weak_bc
    assert projector.type_projection == "H1"
    assert len(projector.losses.losses_dict) == 4 if bool_weak_bc else 2


@pytest.mark.parametrize("bool_weak_bc", bool_weak_bc_s)
def test_TimeDiscreteCollocationProjector_sample_all_vars(bool_weak_bc):
    pde = create_pde_test()

    projector = TimeDiscreteCollocationProjector(pde)

    data = projector.sample_all_vars(n_collocation=N_COLOC)
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert all(isinstance(v, LabelTensor) for v in data)
    assert all((v.x.shape[0] == N_COLOC) for v in data)

    projector = TimeDiscreteCollocationProjector(pde, bool_weak_bc=bool_weak_bc)

    data = projector.sample_all_vars(n_collocation=N_COLOC, n_bc_collocation=N_BC_COLOC)
    assert isinstance(data, tuple)
    assert all(isinstance(v, LabelTensor) for v in data)
    data, data_bc = data[:2], data[2:]
    assert (len(data) == 2) and (len(data_bc) == (3 if bool_weak_bc else 0))
    assert all((v.x.shape[0] == N_COLOC) for v in data)
    assert all((v.x.shape[0] == N_BC_COLOC) for v in data_bc)

    pde = create_pde_xvmu_test()

    projector = TimeDiscreteCollocationProjector(pde, bool_weak_bc=bool_weak_bc)

    data = projector.sample_all_vars(n_collocation=N_COLOC, n_bc_collocation=N_BC_COLOC)
    assert isinstance(data, tuple)
    assert all(isinstance(v, LabelTensor) for v in data)
    data, data_bc = data[:3], data[3:]
    assert (len(data) == 3) and (len(data_bc) == (4 if bool_weak_bc else 0))
    assert all((v.x.shape[0] == N_COLOC) for v in data)
    assert all((v.x.shape[0] == N_BC_COLOC) for v in data_bc)

    if bool_weak_bc:
        projector.space.type_space = "dummy"
        with pytest.raises(ValueError):
            projector.sample_all_vars(
                n_collocation=N_COLOC, n_bc_collocation=N_BC_COLOC
            )


@pytest.mark.parametrize("bool_weak_bc", bool_weak_bc_s)
def test_TimeDiscreteCollocationProjector_assembly_post_sampling(bool_weak_bc):
    layer_sizes = [8, 16, 8]
    pde = create_pde_test(layer_sizes=layer_sizes)

    def bc_rhs(t, xy, n, mu):
        return torch.zeros_like(xy.x[:, 0:1])

    # projector = TimeDiscreteCollocationProjector(pde, rhs=initial_condition,
    # bool_weak_bc=bool_weak_bc)
    projector = TimeDiscreteCollocationProjector(
        pde, rhs=initial_condition, bool_weak_bc=bool_weak_bc
    )
    projector.bc_rhs = pde.bc_rhs_without_t

    data = projector.sample_all_vars(n_collocation=N_COLOC, n_bc_collocation=N_BC_COLOC)
    res = projector.assembly_post_sampling(data)
    assert isinstance(res, tuple)
    assert len(res) == 2
    assert all(isinstance(re, tuple) for re in res)
    assert all(len(re) == 2 if bool_weak_bc else 1 for re in res)
    assert all(all(isinstance(r, torch.Tensor) for r in re) for re in res)
    assert all(re[0].shape == (N_COLOC, 1) for re in res)
    if bool_weak_bc:
        assert all(re[1].shape == (N_BC_COLOC, 1) for re in res)

    data = projector.sample_all_vars(n_collocation=N_COLOC, n_bc_collocation=N_BC_COLOC)
    res = projector.assembly_post_sampling(data, flag_scope="expect_last_layer")
    assert isinstance(res, tuple)
    assert len(res) == 2
    assert all(isinstance(re, tuple) for re in res)
    assert all(len(re) == 2 if bool_weak_bc else 1 for re in res)
    assert all(all(isinstance(r, torch.Tensor) for r in re) for re in res)
    left, right = res
    assert left[0].shape == (N_COLOC, layer_sizes[-1])
    assert right[0].shape == (N_COLOC, 1)
    if bool_weak_bc:
        assert left[1].shape == (N_BC_COLOC, layer_sizes[-1])
        assert right[1].shape == (N_BC_COLOC, 1)

    pde = create_pde_xvmu_test()

    projector = TimeDiscreteCollocationProjector(
        pde, rhs=f_ini, bool_weak_bc=bool_weak_bc
    )

    def bc_rhs_without_t(x, v, n, mu):
        x, _ = x.get_components()
        return 0 * x

    projector.bc_rhs = bc_rhs_without_t

    data = projector.sample_all_vars(n_collocation=N_COLOC, n_bc_collocation=N_BC_COLOC)
    res = projector.assembly_post_sampling(data)
    assert isinstance(res, tuple)
    assert len(res) == 2
    assert all(isinstance(re, tuple) for re in res)
    assert all(len(re) == 2 if bool_weak_bc else 1 for re in res)
    assert all(all(isinstance(r, torch.Tensor) for r in re) for re in res)
    assert all(re[0].shape == (N_COLOC, 1) for re in res)
    if bool_weak_bc:
        assert all(re[1].shape == (N_BC_COLOC, 1) for re in res)

    if bool_weak_bc:
        projector.space.type_space = "dummy"
        with pytest.raises(ValueError):
            projector.assembly_post_sampling(data)


@pytest.mark.parametrize("bool_weak_bc", bool_weak_bc_s)
def test_TimeDiscreteCollocationProjector_other(bool_weak_bc):
    layer_sizes = [8, 16, 8]
    pde = create_pde_test(layer_sizes=layer_sizes)

    def bc_rhs(t, xy, n, mu):
        return torch.zeros_like(xy.x[:, 0:1])

    projector = TimeDiscreteCollocationProjector(
        pde, rhs=initial_condition, bool_weak_bc=bool_weak_bc
    )
    projector.bc_rhs = pde.bc_rhs_without_t

    left, right = projector.assembly(
        flag_scope="all", n_collocation=N_COLOC, n_bc_collocation=N_COLOC
    )
    assert isinstance(left, tuple) and len(left) == 2 if bool_weak_bc else 1
    assert isinstance(right, tuple) and len(right) == 2 if bool_weak_bc else 1
    assert all(
        isinstance(le, torch.Tensor) and isinstance(ri, torch.Tensor)
        for le, ri in zip(left, right)
    )
    assert all(r.shape == (N_COLOC, 1) for r in left)
    assert all(r.shape == (N_COLOC, 1) for r in right)

    nb_epochs = NB_EPOCHS
    projector.solve(
        epochs=nb_epochs, n_collocation=N_COLOC, n_bc_collocation=N_COLOC, verbose=False
    )
    assert len(projector.losses.loss_history) == nb_epochs

    left, right = projector.assembly(
        flag_scope="expect_last_layer", n_collocation=N_COLOC, n_bc_collocation=N_COLOC
    )
    assert isinstance(left, tuple) and len(left) == 2 if bool_weak_bc else 1
    assert isinstance(right, tuple) and len(right) == 2 if bool_weak_bc else 1
    assert all(
        isinstance(le, torch.Tensor) and isinstance(ri, torch.Tensor)
        for le, ri in zip(left, right)
    )
    assert all(r.shape == (N_COLOC, layer_sizes[-1]) for r in left)
    assert all(r.shape == (N_COLOC, 1) for r in right)

    nb_epochs = NB_EPOCHS
    projector.solve(
        epochs=nb_epochs, n_collocation=N_COLOC, n_bc_collocation=N_COLOC, verbose=False
    )
    assert len(projector.losses.loss_history) == 2 * nb_epochs


@pytest.mark.parametrize("bool_weak_bc", bool_weak_bc_s)
def test_TimeDiscreteNaturalGradientProjector(bool_weak_bc):
    layer_sizes = [8, 16, 8]
    pde = create_pde_test(layer_sizes=layer_sizes)

    def bc_rhs(t, xy, n, mu):
        return torch.zeros_like(xy.x[:, 0:1])

    projector = TimeDiscreteNaturalGradientProjector(
        pde, rhs=initial_condition, bool_weak_bc=bool_weak_bc
    )
    projector.bc_rhs = pde.bc_rhs_without_t

    left, right = projector.assembly(
        flag_scope="all", n_collocation=N_COLOC, n_bc_collocation=N_COLOC
    )
    assert isinstance(left, tuple) and len(left) == 2 if bool_weak_bc else 1
    assert isinstance(right, tuple) and len(right) == 2 if bool_weak_bc else 1
    assert all(
        isinstance(le, torch.Tensor) and isinstance(ri, torch.Tensor)
        for le, ri in zip(left, right)
    )
    assert all(r.shape == (N_COLOC, 1) for r in left)
    assert all(r.shape == (N_COLOC, 1) for r in right)

    nb_epochs = NB_EPOCHS
    projector.solve(
        epochs=nb_epochs, n_collocation=N_COLOC, n_bc_collocation=N_COLOC, verbose=False
    )
    assert len(projector.losses.loss_history) == nb_epochs

    left, right = projector.assembly(
        flag_scope="expect_last_layer", n_collocation=N_COLOC, n_bc_collocation=N_COLOC
    )
    assert isinstance(left, tuple) and len(left) == 2 if bool_weak_bc else 1
    assert isinstance(right, tuple) and len(right) == 2 if bool_weak_bc else 1
    assert all(
        isinstance(le, torch.Tensor) and isinstance(ri, torch.Tensor)
        for le, ri in zip(left, right)
    )
    assert all(r.shape == (N_COLOC, layer_sizes[-1]) for r in left)
    assert all(r.shape == (N_COLOC, 1) for r in right)

    nb_epochs = NB_EPOCHS
    projector.solve(
        epochs=nb_epochs, n_collocation=N_COLOC, n_bc_collocation=N_COLOC, verbose=False
    )
    assert len(projector.losses.loss_history) == 2 * nb_epochs


@pytest.mark.parametrize("bool_weak_bc", bool_weak_bc_s)
def test_TimeDiscreteAnagramProjector(bool_weak_bc):
    layer_sizes = [8, 16, 8]
    pde = create_pde_test(layer_sizes=layer_sizes)

    def bc_rhs(t, xy, n, mu):
        return torch.zeros_like(xy.x[:, 0:1])

    projector = TimeDiscreteAnagramProjector(
        pde, rhs=initial_condition, bool_weak_bc=bool_weak_bc
    )
    projector.bc_rhs = pde.bc_rhs_without_t

    left, right = projector.assembly(
        flag_scope="all", n_collocation=N_COLOC, n_bc_collocation=N_COLOC
    )
    assert isinstance(left, tuple) and len(left) == 2 if bool_weak_bc else 1
    assert isinstance(right, tuple) and len(right) == 2 if bool_weak_bc else 1
    assert all(
        isinstance(le, torch.Tensor) and isinstance(ri, torch.Tensor)
        for le, ri in zip(left, right)
    )
    assert all(r.shape == (N_COLOC, 1) for r in left)
    assert all(r.shape == (N_COLOC, 1) for r in right)

    nb_epochs = NB_EPOCHS
    projector.solve(
        epochs=nb_epochs, n_collocation=N_COLOC, n_bc_collocation=N_COLOC, verbose=False
    )
    assert len(projector.losses.loss_history) == nb_epochs

    left, right = projector.assembly(
        flag_scope="expect_last_layer", n_collocation=N_COLOC, n_bc_collocation=N_COLOC
    )
    assert isinstance(left, tuple) and len(left) == 2 if bool_weak_bc else 1
    assert isinstance(right, tuple) and len(right) == 2 if bool_weak_bc else 1
    assert all(
        isinstance(le, torch.Tensor) and isinstance(ri, torch.Tensor)
        for le, ri in zip(left, right)
    )
    assert all(r.shape == (N_COLOC, layer_sizes[-1]) for r in left)
    assert all(r.shape == (N_COLOC, 1) for r in right)

    nb_epochs = NB_EPOCHS
    projector.solve(
        epochs=nb_epochs, n_collocation=N_COLOC, n_bc_collocation=N_COLOC, verbose=False
    )
    assert len(projector.losses.loss_history) == 2 * nb_epochs


class Dummy(ExplicitTimeDiscreteScheme):
    def __init__(
        self,
        pde,
        projector: AbstractNonlinearProjector,
        **kwargs,
    ):
        super().__init__(pde, projector, **kwargs)

    def update(self, t: float, dt: float, **kwargs):
        self.projector.solve(
            epochs=1, n_collocation=1, n_bc_collocation=1, verbose=False
        )


projector_types = [
    TimeDiscreteCollocationProjector,
    TimeDiscreteNaturalGradientProjector,
    TimeDiscreteAnagramProjector,
]


@pytest.mark.parametrize("bool_weak_bc", [True, False])
@pytest.mark.parametrize("proj", projector_types)
def test_init(proj, bool_weak_bc):
    pde = create_pde_test()

    projector = proj(pde, bool_weak_bc=bool_weak_bc)

    scheme = Dummy(pde, projector, bool_weak_bc=bool_weak_bc)
    assert scheme.pde is pde
    assert scheme.projector is projector
    assert scheme.projector_init is projector

    projector_init = proj(pde)
    scheme = Dummy(pde, projector, projector_init=projector_init)
    assert scheme.projector_init is projector_init

    scheme = Dummy(pde, projector, bool_weak_bc=bool_weak_bc, initial_time=1.0, T=2.0)
    assert (scheme.initial_time == 1.0) and (len(scheme.saved_times) == 0)

    assert (scheme.saved_spaces == []) and (scheme.saved_times == [])
    assert isinstance(scheme.initial_space, AbstractApproxSpace) and (
        scheme.initial_space is not scheme.pde.space
    )

    assert scheme.exact_solution is None
    pde.exact_solution = exact_solution
    scheme = Dummy(pde, projector, bool_weak_bc=bool_weak_bc)
    assert scheme.exact_solution is exact_solution


@pytest.mark.parametrize("bool_weak_bc", [True, False])
@pytest.mark.parametrize("proj", projector_types)
def test_initialization(proj, bool_weak_bc):
    pde = create_pde_test()

    def bc_rhs(t, xy, n, mu):
        return torch.zeros_like(xy.x[:, 0:1])

    projector = proj(pde, bool_weak_bc=bool_weak_bc)
    projector.bc_rhs = pde.bc_rhs_without_t
    projector_init = proj(pde)

    scheme = Dummy(
        pde, projector, projector_init=projector_init, bool_weak_bc=bool_weak_bc
    )

    init_time = scheme.initial_time
    scheme.initialization(epochs=1, verbose=False, n_collocation=2, n_bc_collocation=2)

    xy = LabelTensor(torch.rand(N_COLOC, 2))
    mu = LabelTensor(torch.rand(N_COLOC, 2))
    assert torch.equal(scheme.rhs(xy, mu), initial_condition(xy, mu))
    assert torch.equal(scheme.rhs(xy, mu), pde.initial_condition(xy, mu))

    assert scheme.initial_time == init_time
    assert isinstance(scheme.initial_space, AbstractApproxSpace) and (
        scheme.initial_space is not scheme.pde.space
    )

    scheme.initialization(
        epochs=1, verbose=False, n_collocation=2, n_bc_collocation=2, initial_time=0.1
    )
    assert scheme.initial_time == 0.1

    pde = create_pde_test()
    projector = proj(pde, bool_weak_bc=bool_weak_bc)
    projector.bc_rhs = pde.bc_rhs_without_t
    projector_init = proj(pde)
    scheme = Dummy(
        pde, projector, projector_init=projector_init, bool_weak_bc=bool_weak_bc
    )
    scheme.initialization(epochs=1, verbose=False, n_collocation=2, n_bc_collocation=2)

    pde = create_pde_test()
    projector = proj(pde, bool_weak_bc=bool_weak_bc)
    projector.bc_rhs = pde.bc_rhs_without_t
    projector_init = proj(pde)
    scheme = Dummy(
        pde, projector, projector_init=projector_init, bool_weak_bc=bool_weak_bc
    )
    scheme.initialization(epochs=1, verbose=False, n_collocation=2, n_bc_collocation=2)


def test_compute_relative_error_in_time():
    pde = create_pde_test()
    pde.exact_solution = exact_solution

    projector = TimeDiscreteCollocationProjector(pde)
    scheme = Dummy(pde, projector)

    res = scheme.compute_relative_error_in_time(t=0.0, n_error=10)
    assert isinstance(res, list)
    assert all(
        isinstance(re, float) or (isinstance(re, torch.Tensor) and (re.ndim == 0))
        for re in res
    )


@pytest.mark.parametrize("bool_weak_bc", [True, False])
@pytest.mark.parametrize("proj", projector_types)
def test_solve(tmp_path, proj, bool_weak_bc):
    pde = create_pde_test()
    pde.exact_solution = exact_solution

    def rhs(xy, mu):
        return torch.zeros_like(xy.x[:, 0:1])

    def bc_rhs(t, xy, n, mu):
        return torch.zeros_like(xy.x[:, 0:1])

    projector = proj(pde, bool_weak_bc=bool_weak_bc)
    projector.bc_rhs = pde.bc_rhs_without_t
    projector.rhs = rhs
    projector_init = proj(pde)
    scheme = Dummy(
        pde, projector, projector_init=projector_init, bool_weak_bc=bool_weak_bc
    )
    scheme.initialization(epochs=1, verbose=False, n_collocation=2, n_bc_collocation=2)

    # required to avoid race conditions when running tests in parallel:
    unique_name = uuid.uuid4().hex

    dt = 0.1
    T = 1.0
    scheme.solve(
        dt,
        T,
        epochs=1,
        verbose=False,
        n_collocation=2,
        n_bc_collocation=2,
        plot=plot_results,
        save=unique_name,
    )
    nb_it = int(numpy.floor(T / dt))
    assert all(
        get_filepath_for_save(f"{i}_{unique_name}").is_file()
        for i in range(1, nb_it + 1)
    )
    for i in range(1, nb_it + 1):
        (get_filepath_for_save(f"{i}_{unique_name}")).unlink()

    assert len(scheme.saved_spaces) == 2
    assert isinstance(scheme.saved_spaces[0], AbstractApproxSpace) and (
        scheme.saved_spaces[0] is not scheme.pde.space
    )
    assert len(scheme.saved_times) == 2
    assert scheme.saved_times[0] == 0.5

    nb_keep = 3
    scheme.solve(
        dt,
        T,
        epochs=1,
        verbose=False,
        n_collocation=2,
        n_bc_collocation=2,
        nb_keep=nb_keep,
    )

    assert len(scheme.saved_spaces) == nb_keep + 1
    assert len(scheme.saved_times) == nb_keep + 1

    dt = 0.1
    T = 0.1
    scheme.solve(dt, T, epochs=1, verbose=False, n_collocation=2, n_bc_collocation=2)

    assert len(scheme.saved_spaces) == 1
    assert len(scheme.saved_times) == 1

    dt = 0.15
    T = 0.2
    scheme.solve(dt, T, epochs=1, verbose=False, n_collocation=2, n_bc_collocation=2)

    assert len(scheme.saved_spaces) == 2
    assert len(scheme.saved_times) == 2
    assert scheme.saved_times[0] == 0.15
