from pathlib import Path

import pytest
import torch

from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.domain.meshless_domain.domain_nd import HypercubeND
from scimba_torch.geometry.monte_carlo_hypersurface import HyperSurfaceSampler
from scimba_torch.geometry.parametric_hypersurface import ParametricHyperSurface
from scimba_torch.geometry.utils import write_points_normals_to_file
from scimba_torch.utils.scimba_tensors import LabelTensor


def test_hypersurface_sampler_errors():
    filename = "test_hypersurface_sampler_errors.xy"
    filepath = Path(filename)
    # if it exists, remove the file
    if filepath.is_file():
        filepath.unlink()

    try:
        bean_2d = ParametricHyperSurface.bean_2d()
        nbpoints = 10
        points, normals = bean_2d.sample(nbpoints)
        write_points_normals_to_file(points, normals, filename)

        with pytest.raises(ValueError):
            HyperSurfaceSampler(points_file=filename, parametric_hyper_surface=bean_2d)

        bean_2d_bb = [(3.0, 3.1), (4.0, 4.1)]
        bean_2d_bb_box = Square2D(bean_2d_bb, is_main_domain=False)

        with pytest.raises(ValueError):
            HyperSurfaceSampler(points_file=filename, bounding_domain=bean_2d_bb_box)

        with pytest.raises(ValueError):
            HyperSurfaceSampler(
                parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb_box
            )

    finally:
        if filepath.is_file():
            filepath.unlink()


def test_hypersurface_sampler_warnings():
    bean_2d = ParametricHyperSurface.bean_2d()

    with pytest.warns(UserWarning):
        HyperSurfaceSampler(parametric_hyper_surface=bean_2d)


def test_hypersurface_sampler_init_from_file():
    filename = "test_hypersurface_sampler_init.xy"
    filepath = Path(filename)
    # if it exists, remove the file
    if filepath.is_file():
        filepath.unlink()

    try:
        nbpoints = 10
        bean_2d = ParametricHyperSurface.bean_2d()
        points, normals = bean_2d.sample(nbpoints)
        write_points_normals_to_file(points, normals, filename)

        # no bounding domain
        sampler = HyperSurfaceSampler(points_file=filename)

        assert sampler.from_sample
        assert isinstance(sampler.points, torch.Tensor)
        assert isinstance(sampler.normals, torch.Tensor)
        assert sampler.points.shape == (nbpoints, 2)
        assert sampler.normals.shape == (nbpoints, 2)
        assert isinstance(sampler.bounding_domain, HypercubeND)
        assert isinstance(sampler.bounding_domain.bounds, torch.Tensor)
        assert sampler.bounding_domain.bounds.shape == (2, 2)

        # with bounding domain list of floats
        # fake bounding domain to check that it is used
        bean_2d_bb = [(3.0, 3.1), (4.0, 4.1)]
        bean_2d_bb_tensor = torch.tensor(bean_2d_bb)
        sampler = HyperSurfaceSampler(points_file=filename, bounding_domain=bean_2d_bb)
        assert isinstance(sampler.bounding_domain.bounds, torch.Tensor)
        assert sampler.bounding_domain.bounds.shape == (2, 2)
        assert torch.all(sampler.bounding_domain.bounds == bean_2d_bb_tensor)

        # with bounding domain tensor
        sampler = HyperSurfaceSampler(
            points_file=filename, bounding_domain=bean_2d_bb_tensor
        )
        assert isinstance(sampler.bounding_domain.bounds, torch.Tensor)
        assert sampler.bounding_domain.bounds.shape == (2, 2)
        assert torch.all(sampler.bounding_domain.bounds == bean_2d_bb_tensor)

        # with bounding domain Square2D
        bean_2d_bb_box = Square2D(bean_2d_bb, is_main_domain=True)
        sampler = HyperSurfaceSampler(
            points_file=filename, bounding_domain=bean_2d_bb_box
        )
        assert isinstance(sampler.bounding_domain.bounds, torch.Tensor)
        assert sampler.bounding_domain.bounds.shape == (2, 2)
        assert torch.all(sampler.bounding_domain.bounds == bean_2d_bb_tensor)

        # with bounding domain HyperCubeND
        bean_2d_bb_box = HypercubeND(bean_2d_bb, is_main_domain=True)
        sampler = HyperSurfaceSampler(
            points_file=filename, bounding_domain=bean_2d_bb_box
        )
        assert isinstance(sampler.bounding_domain.bounds, torch.Tensor)
        assert sampler.bounding_domain.bounds.shape == (2, 2)
        assert torch.all(sampler.bounding_domain.bounds == bean_2d_bb_tensor)

    finally:
        if filepath.is_file():
            filepath.unlink()


def test_hypersurface_sampler_init_from_parametric_curve():
    # no bounding domain
    bean_2d = ParametricHyperSurface.bean_2d()

    with pytest.warns(UserWarning):
        sampler = HyperSurfaceSampler(parametric_hyper_surface=bean_2d)

        assert not sampler.from_sample
        assert isinstance(sampler.points, torch.Tensor)
        assert isinstance(sampler.normals, torch.Tensor)
        assert sampler.points.shape == (0, 0)
        assert sampler.normals.shape == (0, 0)
        assert isinstance(sampler.bounding_domain, HypercubeND)
        assert isinstance(sampler.bounding_domain.bounds, torch.Tensor)
        assert sampler.bounding_domain.bounds.shape == (2, 2)

    # with bounding domain list of floats
    # fake bounding domain to check that it is used
    bean_2d_bb = [(3.0, 3.1), (4.0, 4.1)]
    bean_2d_bb_tensor = torch.tensor(bean_2d_bb)
    sampler = HyperSurfaceSampler(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb
    )
    assert isinstance(sampler.bounding_domain.bounds, torch.Tensor)
    assert sampler.bounding_domain.bounds.shape == (2, 2)
    assert torch.all(sampler.bounding_domain.bounds == bean_2d_bb_tensor)


def test_hypersurface_sampler_sample():
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(3.0, 3.1), (4.0, 4.1)]

    sampler = HyperSurfaceSampler(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb
    )

    N = 11
    d = 2
    points = sampler.sample(N)
    assert isinstance(points, LabelTensor)
    assert points.shape == (N, d)

    assert all(
        torch.all(points.x[:, i] >= bean_2d_bb[i][0])
        and torch.all(points.x[:, i] <= bean_2d_bb[i][1])
        for i in range(d)
    )


def test_hypersurface_sampler_bc_sample_error():
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(3.0, 3.1), (4.0, 4.1)]
    sampler = HyperSurfaceSampler(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb
    )

    with pytest.raises(NotImplementedError):
        sampler.bc_sample([10])


def test_hypersurface_sampler_bc_sample_from_file():
    filename = "test_hypersurface_sampler_bc_sample_from_file.xy"
    filepath = Path(filename)
    # if it exists, remove the file
    if filepath.is_file():
        filepath.unlink()

    try:
        nbpoints = 10
        bean_2d = ParametricHyperSurface.bean_2d()
        points_, normals_ = bean_2d.sample(nbpoints)
        write_points_normals_to_file(points_, normals_, filename)

        # no bounding domain
        sampler = HyperSurfaceSampler(points_file=filename)

        N = 11
        pointsnormals = sampler.bc_sample(N)
        assert isinstance(pointsnormals, tuple) and len(pointsnormals) == 2
        assert all(isinstance(pn, LabelTensor) for pn in pointsnormals)

        points, normals = pointsnormals[0], pointsnormals[1]
        assert points.shape == (N, 2)
        assert normals.shape == (N, 2)

        # each point in points appears at least in one line of points_
        assert all(
            (points.x[i : i + 1, :] == points_).all(dim=1).any() for i in range(N)
        )
        # check that normals match
        assert all(
            (
                normals.x[i : i + 1, :]
                == normals_[(points.x[i : i + 1, :] == points_).all(dim=1)]
            ).all(dim=1)
            for i in range(N)
        )

        d = 2
        bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]
        # each point is in bean_2d_bb
        assert all(
            torch.all(points.x[:, i] >= bean_2d_bb[i][0])
            and torch.all(points.x[:, i] <= bean_2d_bb[i][1])
            for i in range(d)
        )
        # normals are normalized
        assert torch.allclose(torch.linalg.norm(normals.x, dim=-1), torch.ones(N))

    finally:
        if filepath.is_file():
            filepath.unlink()


def test_hypersurface_sampler_bc_sample_from_parametric_curve():
    bean_2d = ParametricHyperSurface.bean_2d()
    bean_2d_bb = [(-0.4, 1.2), (-1.2, 0.4)]

    sampler = HyperSurfaceSampler(
        parametric_hyper_surface=bean_2d, bounding_domain=bean_2d_bb
    )

    N = 11
    pointsnormals = sampler.bc_sample(N)
    assert isinstance(pointsnormals, tuple) and len(pointsnormals) == 2
    assert all(isinstance(pn, LabelTensor) for pn in pointsnormals)

    points, normals = pointsnormals[0], pointsnormals[1]
    assert points.shape == (N, 2)
    assert normals.shape == (N, 2)

    d = 2
    # each point is in bean_2d_bb
    assert all(
        torch.all(points.x[:, i] >= bean_2d_bb[i][0])
        and torch.all(points.x[:, i] <= bean_2d_bb[i][1])
        for i in range(d)
    )
    # normals are normalized
    assert torch.allclose(torch.linalg.norm(normals.x, dim=-1), torch.ones(N))
