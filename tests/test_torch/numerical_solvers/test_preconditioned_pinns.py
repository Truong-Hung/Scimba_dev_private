import pytest
import torch

from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    ANA_VALUES,
    ENG_VALUES,
    NNG_VALUES,
    SNG_VALUES,
    AnagramPinnsElliptic,
    NaturalGradientPinnsElliptic,
    NystromNaturalGradientPinnsElliptic,
    SketchyNaturalGradientPinnsElliptic,
)
from scimba_torch.numerical_solvers.pinn_preconditioners import (
    AnagramPreconditioner,
    EnergyNaturalGradientPreconditioner,
    NystromNaturalGradientPreconditioner,
    SketchyNaturalGradientPreconditioner,
)
from scimba_torch.numerical_solvers.temporal_pde.pinns import (
    AnagramTemporalPinns,
    NaturalGradientTemporalPinns,
    NystromNaturalGradientTemporalPinns,
    SketchyNaturalGradientTemporalPinns,
)
from scimba_torch.optimizers.losses import DataLoss
from scimba_torch.utils.scimba_tensors import LabelTensor

from .test_preconditioner_solvers import pde_t_x_mu, pde_x_mu


def test_NaturalGradientPinnsElliptic_init_errors():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    with pytest.raises(ValueError):
        NaturalGradientPinnsElliptic(
            pde, bc_type="weak", bc_weight=40.0, ng_algo="test"
        )


def test_NaturalGradientTemporalPinns_init_errors():
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)
    with pytest.raises(ValueError):
        NaturalGradientTemporalPinns(
            pde,
            bc_type="weak",
            ic_type="weak",
            bc_weight=40.0,
            ng_algo="test",
        )


def _check_preconditioner_type(precond, ng_algo):
    if ng_algo in ENG_VALUES:
        assert isinstance(precond, EnergyNaturalGradientPreconditioner)
    if ng_algo in ANA_VALUES:
        assert isinstance(precond, AnagramPreconditioner)
    if ng_algo in SNG_VALUES:
        assert isinstance(precond, SketchyNaturalGradientPreconditioner)
    if ng_algo in NNG_VALUES:
        assert isinstance(precond, NystromNaturalGradientPreconditioner)


def test_NaturalGradientPinnsElliptic_init():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    pinn = NaturalGradientPinnsElliptic(pde, bc_type="weak", bc_weight=40.0)

    assert isinstance(pinn.preconditioner, EnergyNaturalGradientPreconditioner)

    allvals = ENG_VALUES + ANA_VALUES + SNG_VALUES + NNG_VALUES

    for val in allvals:
        pinn = NaturalGradientPinnsElliptic(
            pde,
            bc_type="weak",
            bc_weight=40.0,
            ng_algo=val,
        )
        _check_preconditioner_type(pinn.preconditioner, val)


def test_NaturalGradientTemporalPinns_init():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    pinn = NaturalGradientTemporalPinns(pde, bc_type="weak", bc_weight=40.0)

    assert isinstance(pinn.preconditioner, EnergyNaturalGradientPreconditioner)

    allvals = ENG_VALUES + ANA_VALUES + SNG_VALUES + NNG_VALUES

    for val in allvals:
        pinn = NaturalGradientTemporalPinns(
            pde,
            bc_type="weak",
            bc_weight=40.0,
            ng_algo=val,
        )
        _check_preconditioner_type(pinn.preconditioner, val)


NG_ALGOS = ["ENG", "ANaGRAM", "SNG", "NNG"]


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
def test_NaturalGradientPinnsElliptic(ng_algo):
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    pinn = NaturalGradientPinnsElliptic(
        pde,
        bc_type="weak",
        bc_weight=40.0,
        ng_algo=ng_algo,
    )

    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.has_bc

    _check_preconditioner_type(pinn.preconditioner, ng_algo)

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    pinn = NaturalGradientPinnsElliptic(
        pde,
        bc_type="weak",
        bc_weight=40.0,
        ng_algo=ng_algo,
        data_losses=[dloss0, dloss1],
        dl_weights=dl_weights,
    )

    _check_preconditioner_type(pinn.preconditioner, ng_algo)

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
def test_NaturalGradientTemporalPinns(ng_algo):
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)
    pinn = NaturalGradientTemporalPinns(
        pde,
        bc_type="weak",
        ic_type="weak",
        bc_weight=40.0,
        ng_algo=ng_algo,
    )

    # assert pinn.bc_weight == 40.
    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.ic_weight == 10.0
    assert pinn.preconditioner.has_bc
    assert pinn.preconditioner.has_ic

    _check_preconditioner_type(pinn.preconditioner, ng_algo)

    pinn.solve(
        epochs=2,
        n_collocation=30,
        n_bc_collocation=60,
        n_ic_collocation=60,
        verbose=False,
    )

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[t, xy, mu], [2 * t, 2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    pinn = NaturalGradientTemporalPinns(
        pde,
        bc_type="weak",
        bc_weight=40.0,
        ng_algo=ng_algo,
        data_losses=[dloss0, dloss1],
        dl_weights=dl_weights,
    )

    _check_preconditioner_type(pinn.preconditioner, ng_algo)

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
def test_NaturalGradientPinnsElliptic_Strong(ng_algo):
    def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        return inputs * x1 * (1.0 - x1) * x2 * (1.0 - x2)

    def functional_post_processing(func, x, mu, theta) -> torch.Tensor:
        return func(x, mu, theta) * x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1])

    space, pde = pde_x_mu(1.0, 1 + 1e-5, post_processing)

    pinn = NaturalGradientPinnsElliptic(
        pde,
        bc_type="strong",
        ng_algo=ng_algo,
        functional_post_processing=functional_post_processing,
    )

    assert not pinn.preconditioner.has_bc

    _check_preconditioner_type(pinn.preconditioner, ng_algo)

    pinn.solve(epochs=2, n_collocation=30, verbose=False)


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
def test_NaturalGradientTemporalPinns_Strong(ng_algo):
    def post_processing(
        inputs: torch.Tensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ):
        x1 = x.get_components()
        return inputs * x1 * (1.0 - x1)

    def functional_post_processing(func, t, x, mu, theta) -> torch.Tensor:
        return func(t, x, mu, theta) * x[0] * (1.0 - x[0])

    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0, post_processing)

    pinn = NaturalGradientTemporalPinns(
        pde,
        bc_type="strong",
        ic_type="weak",
        ng_algo=ng_algo,
        functional_post_processing=functional_post_processing,
    )
    assert not pinn.preconditioner.has_bc
    assert pinn.preconditioner.ic_weight == 10.0
    assert pinn.preconditioner.has_ic

    _check_preconditioner_type(pinn.preconditioner, ng_algo)

    pinn.solve(epochs=2, n_collocation=30, n_ic_collocation=60, verbose=False)


def test_AnagramPinnsElliptic():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    with pytest.warns(FutureWarning):
        pinn = AnagramPinnsElliptic(pde, bc_type="weak", bc_weight=40.0)

    # assert pinn.bc_weight == 40.
    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.has_bc

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())

    with pytest.warns(FutureWarning):
        pinn = AnagramPinnsElliptic(
            pde,
            bc_type="weak",
            bc_weight=40.0,
            data_losses=[dloss0, dloss1],
            dl_weights=dl_weights,
        )

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)


def test_AnagramTemporalPinns():
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)

    with pytest.warns(FutureWarning):
        pinn = AnagramTemporalPinns(pde, "weak", "weak", bc_weight=40.0)

    # assert pinn.bc_weight == 40.
    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.ic_weight == 10.0
    assert pinn.preconditioner.has_bc
    assert pinn.preconditioner.has_ic

    pinn.solve(
        epochs=2,
        n_collocation=30,
        n_bc_collocation=60,
        n_ic_collocation=60,
        verbose=False,
    )

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[t, xy, mu], [2 * t, 2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    with pytest.warns(FutureWarning):
        pinn = AnagramTemporalPinns(
            pde,
            "weak",
            bc_weight=40.0,
            data_losses=[dloss0, dloss1],
            dl_weights=dl_weights,
        )

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)


def test_SketchyNaturalGradientPinnsElliptic():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    with pytest.warns(FutureWarning):
        pinn = SketchyNaturalGradientPinnsElliptic(pde, bc_type="weak", bc_weight=40.0)

    # assert pinn.bc_weight == 40.
    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.has_bc

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())

    with pytest.warns(FutureWarning):
        pinn = SketchyNaturalGradientPinnsElliptic(
            pde,
            bc_type="weak",
            bc_weight=40.0,
            data_losses=[dloss0, dloss1],
            dl_weights=dl_weights,
        )

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)


def test_SketchyNaturalGradientTemporalPinns():
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)

    with pytest.warns(FutureWarning):
        pinn = SketchyNaturalGradientTemporalPinns(pde, "weak", "weak", bc_weight=40.0)

    # assert pinn.bc_weight == 40.
    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.ic_weight == 10.0
    assert pinn.preconditioner.has_bc
    assert pinn.preconditioner.has_ic

    pinn.solve(
        epochs=2,
        n_collocation=30,
        n_bc_collocation=60,
        n_ic_collocation=60,
        verbose=False,
    )

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[t, xy, mu], [2 * t, 2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    with pytest.warns(FutureWarning):
        pinn = SketchyNaturalGradientTemporalPinns(
            pde,
            "weak",
            bc_weight=40.0,
            data_losses=[dloss0, dloss1],
            dl_weights=dl_weights,
        )

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)


def test_NystromNaturalGradientPinnsElliptic():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    with pytest.warns(FutureWarning):
        pinn = NystromNaturalGradientPinnsElliptic(pde, bc_type="weak", bc_weight=40.0)

    # assert pinn.bc_weight == 40.
    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.has_bc

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())

    with pytest.warns(FutureWarning):
        pinn = NystromNaturalGradientPinnsElliptic(
            pde,
            bc_type="weak",
            bc_weight=40.0,
            data_losses=[dloss0, dloss1],
            dl_weights=dl_weights,
        )

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)


def test_NystromNaturalGradientTemporalPinns():
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)

    with pytest.warns(FutureWarning):
        pinn = NystromNaturalGradientTemporalPinns(pde, "weak", "weak", bc_weight=40.0)

    # assert pinn.bc_weight == 40.
    assert pinn.preconditioner.bc_weight == 40.0
    assert pinn.preconditioner.ic_weight == 10.0
    assert pinn.preconditioner.has_bc
    assert pinn.preconditioner.has_ic

    pinn.solve(
        epochs=2,
        n_collocation=30,
        n_bc_collocation=60,
        n_ic_collocation=60,
        verbose=False,
    )

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[t, xy, mu], [2 * t, 2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    with pytest.warns(FutureWarning):
        pinn = NystromNaturalGradientTemporalPinns(
            pde,
            "weak",
            bc_weight=40.0,
            data_losses=[dloss0, dloss1],
            dl_weights=dl_weights,
        )

    pinn.solve(epochs=2, n_collocation=30, n_bc_collocation=60, verbose=False)
