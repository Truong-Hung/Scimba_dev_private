from pathlib import Path

import pytest
import torch

from scimba_torch.geometry.utils import (
    compute_bounding_box,
    read_points_normals_from_file,
    write_points_normals_to_file,
)


def test_compute_bounding_box():
    # ValueError
    points = torch.zeros((10, 1, 1))
    with pytest.raises(ValueError):
        compute_bounding_box(points)

    points = torch.zeros((10))
    with pytest.raises(ValueError):
        compute_bounding_box(points)

    # 0d
    points = torch.zeros((10, 0))
    bb = compute_bounding_box(points)
    expected = torch.tensor([])
    assert torch.all(bb == expected)

    # nd
    for d in [1, 2, 3, 4]:
        inflation = 0.05
        points = torch.tensor([[0.0] * d, [0.5] * d, [1.0] * d])
        bb = compute_bounding_box(points)
        expected = torch.tensor([[0.0 - inflation / 2, 1.0 + inflation / 2]] * d)
        assert torch.all(bb == expected)

        inflation = 0.1
        bb = compute_bounding_box(points, inflation=inflation)
        expected = torch.tensor([[0.0 - inflation / 2, 1.0 + inflation / 2]] * d)
        assert torch.all(bb == expected)


def test_write_points_normals_to_file():
    filename = "test_write_points_normals_to_file.xy"
    filepath = Path(filename)
    # if it exists, remove the file
    if filepath.is_file():
        filepath.unlink()

    try:
        # ValueError
        points = torch.zeros((10, 1, 1))
        normals = torch.zeros((10, 1, 1))
        with pytest.raises(ValueError):
            write_points_normals_to_file(points, normals, filename)
            assert not filepath.is_file()

        points = torch.zeros((10, 1))
        normals = torch.zeros((10, 1, 1))
        with pytest.raises(ValueError):
            write_points_normals_to_file(points, normals, filename)
            assert not filepath.is_file()

        points = torch.zeros((10, 2))
        normals = torch.zeros((10, 3))
        with pytest.raises(ValueError):
            write_points_normals_to_file(points, normals, filename)
            assert not filepath.is_file()

        nbpoints = 10
        points = 0.1 * torch.ones((nbpoints, 1))
        normals = 0.1 * torch.ones((nbpoints, 1))
        write_points_normals_to_file(points, normals, filename)
        assert filepath.is_file()

    finally:
        if filepath.is_file():
            filepath.unlink()


def test_read_points_normals_from_file():
    filename = "test_read_points_normals_to_file.xy"
    filepath = Path(filename)
    # if it exists, remove the file
    if filepath.is_file():
        filepath.unlink()

    try:
        # ValueError
        with open(filename, "w") as f:
            f.write("1.e-1 1.e-1 1.e-1\n")

        with pytest.raises(ValueError):
            read_points_normals_from_file(filename)

        filepath.unlink()
        with open(filename, "w") as f:
            f.write("2. 1. 4. 1.\n8. 1. 16. 1.\n")
        pointsnormals = read_points_normals_from_file(filename)

        assert isinstance(pointsnormals, tuple) and (len(pointsnormals) == 2)
        assert all(isinstance(pn, torch.Tensor) for pn in pointsnormals)

        points, normals = pointsnormals[0], pointsnormals[1]
        points_ex = torch.tensor(
            [[2.0, 1.0], [8.0, 1.0]],
            dtype=torch.get_default_dtype(),
            device=torch.get_default_device(),
        )
        normals_ex = torch.tensor(
            [[4.0, 1.0], [16.0, 1.0]],
            dtype=torch.get_default_dtype(),
            device=torch.get_default_device(),
        )
        assert points.shape == (2, 2)
        assert normals.shape == (2, 2)
        assert torch.all(points == points_ex)
        assert torch.all(normals == normals_ex)
        assert points.dtype is torch.get_default_dtype()
        assert normals.dtype is torch.get_default_dtype()
        assert points.device == torch.get_default_device()
        assert normals.device == torch.get_default_device()

    finally:
        if filepath.is_file():
            filepath.unlink()


dtypes = [torch.float, torch.double]


@pytest.mark.parametrize("dtype", dtypes)
def test_write_read_points_normals(dtype):
    filename = "test_write_read_points_normals.xy"
    filepath = Path(filename)
    # if it exists, remove the file
    if filepath.is_file():
        filepath.unlink()

    try:
        torch.set_default_dtype(dtype)
        eps = torch.torch.finfo(dtype).eps

        nbpoints = 10
        points = 0.1 * torch.ones((nbpoints, 1))
        normals = 0.1 * torch.ones((nbpoints, 1))
        write_points_normals_to_file(points, normals, filename)
        npoints, nnormals = read_points_normals_from_file(filename)

        assert torch.all(npoints == points)
        assert torch.all(nnormals == normals)

        nbpoints = 10
        points = torch.rand((nbpoints, 2), dtype=torch.get_default_dtype())
        normals = torch.ones((nbpoints, 2), dtype=torch.get_default_dtype())
        write_points_normals_to_file(points, normals, filename)
        npoints, nnormals = read_points_normals_from_file(filename)
        assert torch.allclose(npoints, points, rtol=eps)
        assert torch.allclose(nnormals, normals, rtol=eps)

    finally:
        if filepath.is_file():
            filepath.unlink()
        # The default dtype is process-wide: set back to double (scimba_torch's
        # default), or it leaks into every later test of the same xdist worker.
        torch.set_default_dtype(torch.double)
