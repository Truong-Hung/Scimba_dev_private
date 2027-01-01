from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch

from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.domain.meshless_domain.base import VolumetricDomain
from scimba_torch.geometry.monte_carlo_hypersurface import HyperSurfaceSampler
from scimba_torch.geometry.parametric_hypersurface import ParametricHyperSurface
from scimba_torch.geometry.regularized_eikonal_pde import RegEikonalPDE
from scimba_torch.geometry.regularized_sdf_projectors import (
    RegularizedSdfAnagram,
    RegularizedSdfEnergyNaturalGradient,
    RegularizedSdfPinnsElliptic,
    RegularizedSdfProjector,
    learn_regularized_sdf,
)
from scimba_torch.geometry.utils import write_points_normals_to_file
from scimba_torch.numerical_solvers.elliptic_pde.pinns import PinnsElliptic
from scimba_torch.numerical_solvers.pinn_preconditioners import (
    AnagramPreconditioner,
    EnergyNaturalGradientPreconditioner,
)
from scimba_torch.optimizers.losses import GenericLosses
from scimba_torch.plots.plot_regularized_sdf_projector import (
    plot_regularized_sdf_projector,
)
from scimba_torch.utils import Mapping
from scimba_torch.utils.paths import get_filepath_for_save
from scimba_torch.utils.scimba_tensors import LabelTensor


class RegularizedSdfProjectorDummy(RegularizedSdfProjector):
    pass


def test_regularized_sdf_projector_init():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfProjectorDummy(
        parametric_hyper_surface=bean_2d,
        bounding_domain=bean_2d_bb,
    )

    assert isinstance(ginn.domain_sampler, HyperSurfaceSampler)
    assert not ginn.domain_sampler.from_sample
    assert isinstance(ginn.geometric_domain, VolumetricDomain)
    assert isinstance(ginn.space, AbstractApproxSpace)
    assert isinstance(ginn.pde, RegEikonalPDE)
    assert isinstance(ginn.losses, GenericLosses)

    # from parametric curve without domain

    with pytest.warns(UserWarning):
        ginn = RegularizedSdfProjectorDummy(
            parametric_hyper_surface=bean_2d,
        )

        assert isinstance(ginn.domain_sampler, HyperSurfaceSampler)
        assert not ginn.domain_sampler.from_sample
        assert isinstance(ginn.geometric_domain, VolumetricDomain)
        assert isinstance(ginn.space, AbstractApproxSpace)
        assert isinstance(ginn.pde, RegEikonalPDE)
        assert isinstance(ginn.losses, GenericLosses)

    # from file
    filename = "test_regularized_sdf_projector_init.xy"
    filepath = Path(filename)
    # if it exists, remove the file
    if filepath.is_file():
        filepath.unlink()

    try:
        nbpoints = 10
        points_, normals_ = bean_2d.sample(nbpoints)
        write_points_normals_to_file(points_, normals_, filename)
        ginn = RegularizedSdfProjectorDummy(
            points_file=filename,
        )

        assert isinstance(ginn.domain_sampler, HyperSurfaceSampler)
        assert ginn.domain_sampler.from_sample
        assert isinstance(ginn.geometric_domain, VolumetricDomain)
        assert isinstance(ginn.space, AbstractApproxSpace)
        assert isinstance(ginn.pde, RegEikonalPDE)
        assert isinstance(ginn.losses, GenericLosses)

    finally:
        if filepath.is_file():
            filepath.unlink()


# define the torus function
def torus_3d_function(t: torch.Tensor) -> torch.Tensor:
    r"""Mapping from :math:`(0, 2\pi) \times (0, 2\pi)` to the surface of the torus.

    Maps :math:`(0, 2\pi) \times (0, 2\pi)` to the surface of a
        torus of major radius :math:`R` and minor radius :math:`r`.

    Args:
        radius: The major radius of the torus.
        tube_radius: The minor radius of the torus.
        center: The center of the torus.

    Returns:
        The mapping to the surface of the torus (non-invertible).
    """
    center = torch.tensor([0.0, 0.0, 0.0])
    radius = 1.0
    tube_radius = 0.5
    theta, phi = t[..., 0], t[..., 1]
    return center + torch.stack(
        [
            (radius + tube_radius * torch.sin(theta)) * torch.cos(phi),
            (radius + tube_radius * torch.sin(theta)) * torch.sin(phi),
            tube_radius * torch.cos(theta),
        ],
        dim=-1,
    )


def get_torus_3d():
    torus_3d_mapping = Mapping(2, 3, torus_3d_function)
    # create a parametric hypersurface
    torus_3d = ParametricHyperSurface(
        [(0.0, 2 * torch.pi), (0.0, 2 * torch.pi)], torus_3d_mapping
    )
    # a bounding box for the hypersurface
    torus_3d_bb = [(-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)]

    return torus_3d, torus_3d_bb


def test_regularized_sdf_PE_init():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfPinnsElliptic(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb, layer_sizes=[8]
    )

    assert not ginn.bool_preconditioner

    torus_3d, torus_3d_bb = get_torus_3d()
    RegularizedSdfPinnsElliptic(
        parametric_hyper_surface=torus_3d, bounding_domain=torus_3d_bb, layer_sizes=[8]
    )


def test_regularized_sdf_PE_solve():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfPinnsElliptic(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb, layer_sizes=[8]
    )

    ginn.solve(epochs=2, n_collocation=10, n_bc_collocation=10, verbose=False)

    torus_3d, torus_3d_bb = get_torus_3d()
    ginn = RegularizedSdfPinnsElliptic(
        parametric_hyper_surface=torus_3d, bounding_domain=torus_3d_bb, layer_sizes=[8]
    )

    ginn.solve(epochs=2, n_collocation=10, n_bc_collocation=10, verbose=False)


def test_regularized_sdf_ENG_init():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfEnergyNaturalGradient(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb, layer_sizes=[8]
    )

    assert isinstance(ginn.preconditioner, EnergyNaturalGradientPreconditioner)

    torus_3d, torus_3d_bb = get_torus_3d()
    RegularizedSdfEnergyNaturalGradient(
        parametric_hyper_surface=torus_3d, bounding_domain=torus_3d_bb, layer_sizes=[8]
    )


def test_regularized_sdf_ENG_solve():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfEnergyNaturalGradient(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb, layer_sizes=[8]
    )

    ginn.solve(epochs=2, n_collocation=10, n_bc_collocation=10, verbose=False)

    torus_3d, torus_3d_bb = get_torus_3d()
    ginn = RegularizedSdfEnergyNaturalGradient(
        parametric_hyper_surface=torus_3d, bounding_domain=torus_3d_bb, layer_sizes=[8]
    )

    ginn.solve(epochs=2, n_collocation=10, n_bc_collocation=10, verbose=False)


def test_regularized_sdf_Anagram_init():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfAnagram(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb, layer_sizes=[8]
    )

    assert isinstance(ginn.preconditioner, AnagramPreconditioner)

    torus_3d, torus_3d_bb = get_torus_3d()
    RegularizedSdfAnagram(
        parametric_hyper_surface=torus_3d, bounding_domain=torus_3d_bb, layer_sizes=[8]
    )


def test_regularized_sdf_Anagram_solve():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfAnagram(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb, layer_sizes=[8]
    )

    ginn.solve(epochs=2, n_collocation=10, n_bc_collocation=10, verbose=False)

    torus_3d, torus_3d_bb = get_torus_3d()
    ginn = RegularizedSdfAnagram(
        parametric_hyper_surface=torus_3d, bounding_domain=torus_3d_bb, layer_sizes=[8]
    )

    ginn.solve(epochs=2, n_collocation=10, n_bc_collocation=10, verbose=False)


def test_regularized_sdf_projectors_plot():
    # from parametric curve with domain
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    ginn = RegularizedSdfEnergyNaturalGradient(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb, layer_sizes=[8]
    )

    plot_regularized_sdf_projector(
        ginn,
        n_visu=10,
    )

    plt.close()

    torus_3d, torus_3d_bb = get_torus_3d()
    ginn = RegularizedSdfEnergyNaturalGradient(
        parametric_hyper_surface=torus_3d, bounding_domain=torus_3d_bb, layer_sizes=[8]
    )

    plot_regularized_sdf_projector(
        ginn,
        n_visu=10,
    )

    plt.close()


def test_learn_regularized_sdf_errors():
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    with pytest.raises(ValueError):
        learn_regularized_sdf(
            parametric_hyper_surface=bean_2d,
            bounding_domain=bean_2d_bb,
            mode="load",
            layer_sizes=[8],
            epochs=2,
            n_collocation=100,
            n_bc_collocation=100,
        )

    with pytest.raises(NotImplementedError):
        learn_regularized_sdf(
            parametric_hyper_surface=bean_2d,
            bounding_domain=bean_2d_bb,
            mode="new",
            preconditioner="test",
            layer_sizes=[8],
            epochs=2,
            n_collocation=100,
            n_bc_collocation=100,
        )


preconditioners = ["ENG", "Anagram", "None"]


@pytest.mark.parametrize("preconditioner", preconditioners)
def test_learn_regularized_sdf(preconditioner):
    filename = "test_learn_regularized_sdf" + "_" + preconditioner
    filepath = get_filepath_for_save(filename)
    if filepath.is_file():
        filepath.unlink()

    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    try:
        ginn = learn_regularized_sdf(
            parametric_hyper_surface=bean_2d,
            bounding_domain=bean_2d_bb,
            mode="new",
            save_to=filename,
            preconditioner=preconditioner,
            layer_sizes=[8],
            epochs=2,
            n_collocation=100,
            n_bc_collocation=100,
        )

        assert isinstance(ginn, PinnsElliptic)
        assert isinstance(ginn, RegularizedSdfProjector)
        assert ginn.best_loss < torch.inf
        assert len(ginn.losses.loss_history) == 2

        x = LabelTensor(torch.rand((10, 2), requires_grad=True))
        mu = LabelTensor(torch.zeros((10, 0), requires_grad=True))
        y = ginn.evaluate(x, mu)
        assert y.shape == (10, 1)
        dydx = tuple(ginn.space.grad(y, x))[0]
        assert dydx.shape == (10, 1)

        assert filepath.is_file()

        ginn = learn_regularized_sdf(
            parametric_hyper_surface=bean_2d,
            bounding_domain=bean_2d_bb,
            mode="load",
            load_from=filename,
            preconditioner=preconditioner,
            layer_sizes=[8],
            epochs=2,
            n_collocation=100,
            n_bc_collocation=100,
        )

        assert isinstance(ginn, PinnsElliptic)
        assert isinstance(ginn, RegularizedSdfProjector)
        assert ginn.best_loss < torch.inf
        assert len(ginn.losses.loss_history) == 2

        y = ginn.evaluate(x, mu)
        assert y.shape == (10, 1)
        dydx = tuple(ginn.space.grad(y, x))[0]
        assert dydx.shape == (10, 1)

        assert filepath.is_file()

        ginn = learn_regularized_sdf(
            parametric_hyper_surface=bean_2d,
            bounding_domain=bean_2d_bb,
            mode="resume",
            load_from=filename,
            save_to=filename,
            preconditioner=preconditioner,
            layer_sizes=[8],
            epochs=2,
            n_collocation=100,
            n_bc_collocation=100,
        )

        assert isinstance(ginn, PinnsElliptic)
        assert isinstance(ginn, RegularizedSdfProjector)
        assert ginn.best_loss < torch.inf
        assert len(ginn.losses.loss_history) == 4

        y = ginn.evaluate(x, mu)
        assert y.shape == (10, 1)
        dydx = tuple(ginn.space.grad(y, x))[0]
        assert dydx.shape == (10, 1)

        assert filepath.is_file()

    finally:
        if filepath.is_file():
            filepath.unlink()
