import pytest
import torch

from scimba_torch.utils.mapping import Mapping


def map_func_1_1(x):
    return x + 1


def jac_func_1_1(x):
    return torch.ones_like(x)[..., None]


def inv_func_1_1(x):
    return x - 1


def jac_inv_func_1_1(x):
    return torch.ones_like(x)[..., None]


def map_func_2_2(x):
    res = torch.zeros_like(x)
    res[:, 0] = x[:, 0] + x[:, 1]
    res[:, 1] = x[:, 0] - x[:, 1]
    return res


def jac_func_2_2(x):
    jac = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    return jac.repeat(x.shape[0], 1, 1)


def inv_func_2_2(x):
    res = torch.zeros_like(x)
    res[:, 0] = (x[:, 0] + x[:, 1]) / 2.0
    res[:, 1] = (x[:, 0] - x[:, 1]) / 2.0
    return res


def jac_inv_func_2_2(x):
    jac = torch.tensor([[0.5, 0.5], [0.5, -0.5]])
    return jac.repeat(x.shape[0], 1, 1)


def map_func_2_1(x):
    return (x[:, 0] * x[:, 1])[..., None]


def jac_func_2_1(x):
    return torch.flip(x, (-1,))[:, None, :]


def map_func_1_2(x):
    return torch.cat((x**2, 1 / x), dim=-1)


def jac_func_1_2(x):
    return torch.cat((2 * x, -1 / x**2), dim=-1)[..., None]


test_invertible_mappings = [
    (1, 1, map_func_1_1, jac_func_1_1, inv_func_1_1, jac_inv_func_1_1),
    (2, 2, map_func_2_2, jac_func_2_2, inv_func_2_2, jac_inv_func_2_2),
]

test_non_invertible_mappings = [
    (1, 2, map_func_1_2, jac_func_1_2, None, None),
    (2, 1, map_func_2_1, jac_func_2_1, None, None),
]

test_all_mappings = test_invertible_mappings + test_non_invertible_mappings


@pytest.mark.parametrize("test_mapping", test_invertible_mappings)
def test_init(test_mapping):
    from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func = test_mapping

    mapping = Mapping(from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func)

    assert mapping.from_dim == from_dim
    assert mapping.to_dim == to_dim
    assert mapping.is_invertible
    assert mapping.map is map_func
    assert mapping.jac is jac_func
    assert mapping.inv is inv_func
    assert mapping.jac_inv is jac_inv_func

    mapping = Mapping(from_dim, to_dim, map_func)

    assert mapping.from_dim == from_dim
    assert mapping.to_dim == to_dim
    assert not mapping.is_invertible
    assert mapping.map is map_func
    assert mapping.jac is not None
    assert mapping.inv is Mapping._dummy_error
    assert mapping.jac_inv is Mapping._dummy_error

    mapping = Mapping(from_dim, to_dim, map_func, jac=jac_func)

    assert mapping.from_dim == from_dim
    assert mapping.to_dim == to_dim
    assert not mapping.is_invertible
    assert mapping.map is map_func
    assert mapping.jac is not None
    assert mapping.inv is Mapping._dummy_error
    assert mapping.jac_inv is Mapping._dummy_error

    mapping = Mapping(from_dim, to_dim, map_func, inv=inv_func)

    assert mapping.from_dim == from_dim
    assert mapping.to_dim == to_dim
    assert mapping.is_invertible
    assert mapping.map is map_func
    assert mapping.jac is not None
    assert mapping.inv is inv_func
    assert (mapping.jac_inv is not Mapping._dummy_error) and (
        mapping.jac_inv is not None
    )

    mapping = Mapping(from_dim, to_dim, map_func, jac_inv=jac_inv_func)

    assert mapping.from_dim == from_dim
    assert mapping.to_dim == to_dim
    assert not mapping.is_invertible
    assert mapping.map is map_func
    assert mapping.jac is not None
    assert mapping.inv is Mapping._dummy_error
    assert mapping.jac_inv is Mapping._dummy_error


#     nbpoints = 11
#     x = torch.rand( (11, from_dim) )
#
#     assert torch.allclose( mapping(x), )


@pytest.mark.parametrize("test_mapping", test_all_mappings)
def test_call(test_mapping):
    from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func = test_mapping

    mapping = Mapping(from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func)

    nbpoints = [0, 11]
    xs = [torch.rand((n, from_dim)) for n in nbpoints]
    ys = [mapping(x) for x in xs]
    yys = [map_func(x) for x in xs]
    assert all(torch.allclose(y, yy) for y, yy in zip(ys, yys))
    assert all(y.shape == (n, to_dim) for y, n in zip(ys, nbpoints))


@pytest.mark.parametrize("test_mapping", test_all_mappings)
def test_jac(test_mapping):
    from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func = test_mapping

    mapping = Mapping(from_dim, to_dim, map_func, jac_func)

    nbpoints = [0, 11]
    xs = [torch.rand((n, from_dim)) for n in nbpoints]
    ys = [mapping.jac(x) for x in xs]
    yys = [jac_func(x) for x in xs]
    assert all(torch.allclose(y, yy) for y, yy in zip(ys, yys))
    # print(ys[-1].shape)
    assert all(y.shape == (n, to_dim, from_dim) for y, n in zip(ys, nbpoints))

    mapping = Mapping(from_dim, to_dim, map_func)
    ys = [mapping.jac(x) for x in xs]
    yys = [jac_func(x) for x in xs]
    # print( ys[-1])
    # print( yys[-1])
    assert all(torch.allclose(y, yy) for y, yy in zip(ys, yys))
    assert all(y.shape == (n, to_dim, from_dim) for y, n in zip(ys, nbpoints))


@pytest.mark.parametrize("test_mapping", test_invertible_mappings)
def test_jac_inv(test_mapping):
    from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func = test_mapping

    mapping = Mapping(from_dim, to_dim, map_func, inv=inv_func, jac_inv=jac_inv_func)

    nbpoints = [0, 11]
    xs = [torch.rand((n, to_dim)) for n in nbpoints]
    ys = [mapping.jac_inv(x) for x in xs]
    yys = [jac_inv_func(x) for x in xs]
    assert all(torch.allclose(y, yy) for y, yy in zip(ys, yys))
    # print(ys[-1].shape)
    assert all(y.shape == (n, from_dim, to_dim) for y, n in zip(ys, nbpoints))

    mapping = Mapping(from_dim, to_dim, map_func, inv=inv_func)
    ys = [mapping.jac_inv(x) for x in xs]
    yys = [jac_inv_func(x) for x in xs]
    # print( ys[-1])
    # print( yys[-1])
    assert all(torch.allclose(y, yy) for y, yy in zip(ys, yys))
    assert all(y.shape == (n, from_dim, to_dim) for y, n in zip(ys, nbpoints))


@pytest.mark.parametrize("test_mapping", test_all_mappings)
def test_inv_jac_inv_invert_error(test_mapping):
    from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func = test_mapping
    mapping = Mapping(from_dim, to_dim, map_func)

    assert not mapping.is_invertible
    assert mapping.inv is Mapping._dummy_error
    assert mapping.jac_inv is Mapping._dummy_error

    nbpoints = 11
    x = torch.rand((nbpoints, to_dim))
    with pytest.raises(ValueError):
        mapping.inv(x)

    with pytest.raises(ValueError):
        mapping.jac_inv(x)

    with pytest.raises(ValueError):
        Mapping.invert(mapping)


def test_compose():
    mapping_1_2 = Mapping(1, 2, map_func_1_2, jac_func_1_2)
    mapping_2_1 = Mapping(2, 1, map_func_2_1, jac_func_2_1)

    with pytest.raises(ValueError):
        Mapping.compose(mapping_1_2, mapping_1_2)

    mapping_2_2 = Mapping.compose(mapping_2_1, mapping_1_2)

    assert mapping_2_2.from_dim == 2
    assert mapping_2_2.to_dim == 2
    assert not mapping_2_2.is_invertible
    assert mapping_2_2.inv is Mapping._dummy_error
    assert mapping_2_2.jac_inv is Mapping._dummy_error

    mapping_1_1 = Mapping.compose(mapping_1_2, mapping_2_1)

    assert mapping_1_1.from_dim == 1
    assert mapping_1_1.to_dim == 1
    assert not mapping_1_1.is_invertible
    assert mapping_1_1.inv is Mapping._dummy_error
    assert mapping_1_1.jac_inv is Mapping._dummy_error
    ### mapping_1_1 is identity
    nbpoints = 11
    x = torch.rand((nbpoints, 1))
    y = mapping_1_1(x)
    yp = mapping_1_1.jac(x)
    assert torch.allclose(y, x)
    assert torch.allclose(yp, torch.ones((nbpoints, 1, 1)))

    mapping_2_2_nin = Mapping(
        2, 2, map_func_2_2, jac_func_2_2, inv_func_2_2, jac_inv_func_2_2
    )
    mapping_2_2_inv = Mapping(
        2, 2, inv_func_2_2, jac_inv_func_2_2, map_func_2_2, jac_func_2_2
    )

    mapping_2_2 = Mapping.compose(mapping_2_2_nin, mapping_2_2_inv)

    assert mapping_2_2.from_dim == 2
    assert mapping_2_2.to_dim == 2
    assert mapping_2_2.is_invertible
    ### mapping_2_2 is identity
    nbpoints = 11
    x = torch.rand((nbpoints, 2))
    y = mapping_2_2(x)
    yp = mapping_2_2.jac(x)
    yy = mapping_2_2.inv(x)
    yyp = mapping_2_2.jac_inv(x)
    assert torch.allclose(y, x)
    assert torch.allclose(yp, torch.eye(2, 2).repeat([nbpoints, 1, 1]))
    assert torch.allclose(yy, x)
    assert torch.allclose(yyp, torch.eye(2, 2).repeat([nbpoints, 1, 1]))


def test_compose_dispatch_kwargs():
    def map_func_1_1(x, **kwargs):
        for key in kwargs:
            assert key in ["map_func_1_1"]
        return x + 1

    def jac_func_1_1(x, **kwargs):
        for key in kwargs:
            assert key in ["jac_func_1_1"]
        return torch.ones_like(x)[..., None]

    def inv_func_1_1(x, **kwargs):
        for key in kwargs:
            assert key in ["inv_func_1_1"]
        return x - 1

    def jac_inv_func_1_1(x, **kwargs):
        for key in kwargs:
            assert key in ["jac_inv_func_1_1"]
        return torch.ones_like(x)[..., None]

    mapping_1_1_nin = Mapping(
        1, 1, map_func_1_1, jac_func_1_1, inv_func_1_1, jac_inv_func_1_1
    )
    mapping_1_1_inv = Mapping(
        1, 1, inv_func_1_1, jac_inv_func_1_1, map_func_1_1, jac_func_1_1
    )

    mapping_1_1 = Mapping.compose(mapping_1_1_nin, mapping_1_1_inv)

    nbpoints = 1
    x = torch.rand((nbpoints, 1))

    mapping_1_1(x, map_func_1_1=True, inv_func_1_1=True)
    mapping_1_1.jac(x, jac_func_1_1=True, jac_inv_func_1_1=True)

    mapping_1_1.inv(x, map_func_1_1=True, inv_func_1_1=True)
    mapping_1_1.jac_inv(x, jac_func_1_1=True, jac_inv_func_1_1=True)


@pytest.mark.parametrize("test_mapping", test_invertible_mappings)
def test_invert(test_mapping):
    from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func = test_mapping

    mapping = Mapping(from_dim, to_dim, map_func, jac_func, inv_func, jac_inv_func)

    inv_mapping = Mapping.invert(mapping)

    assert inv_mapping.from_dim == to_dim
    assert inv_mapping.to_dim == from_dim
    assert inv_mapping.is_invertible
    assert inv_mapping.map is inv_func
    assert inv_mapping.jac is jac_inv_func
    assert inv_mapping.inv is map_func
    assert inv_mapping.jac_inv is jac_func


def test_identity():
    ds = [1, 2, 3]
    id_maps = [Mapping.identity(d) for d in ds]
    n = 11
    xs = [torch.rand((n, d)) for d in ds]
    ys = [m(x) for m, x in zip(id_maps, xs)]
    yps = [m.jac(x) for m, x in zip(id_maps, xs)]
    yys = [m.inv(x) for m, x in zip(id_maps, xs)]
    yyps = [m.jac_inv(x) for m, x in zip(id_maps, xs)]
    assert all(torch.all(x == y) for x, y in zip(xs, ys))
    assert all(torch.all(x == y) for x, y in zip(xs, yys))
    assert all(
        torch.all(yp == torch.eye(d).repeat([n, 1, 1])) for yp, d in zip(yps, ds)
    )
    assert all(
        torch.all(yp == torch.eye(d).repeat([n, 1, 1])) for yp, d in zip(yyps, ds)
    )


def test_inv_identity():
    ds = [1, 2, 3]
    id_maps = [Mapping.inv_identity(d) for d in ds]
    n = 11
    xs = [torch.rand((n, d)) for d in ds]
    ys = [m(x) for m, x in zip(id_maps, xs)]
    yps = [m.jac(x) for m, x in zip(id_maps, xs)]
    yys = [m.inv(x) for m, x in zip(id_maps, xs)]
    yyps = [m.jac_inv(x) for m, x in zip(id_maps, xs)]
    assert all(torch.all(-x == y) for x, y in zip(xs, ys))
    assert all(torch.all(-x == y) for x, y in zip(xs, yys))
    assert all(
        torch.all(yp == (-torch.eye(d)).repeat([n, 1, 1])) for yp, d in zip(yps, ds)
    )
    assert all(
        torch.all(yp == (-torch.eye(d)).repeat([n, 1, 1])) for yp, d in zip(yyps, ds)
    )


def test_Circle():
    circle = Mapping.circle(torch.tensor([1.0, 1.0]), 2.0)
    assert circle.from_dim == 1
    assert circle.to_dim == 2

    x = torch.tensor([[0.0]])
    y = circle(x)
    assert torch.allclose(y, torch.tensor([[3.0, 1.0]]))
    yp = circle.jac(x)
    assert torch.allclose(yp, torch.tensor([[0.0], [1.0]]) * 2.0)


def test_Sphere():
    sphere = Mapping.sphere(torch.tensor([1.0, 1.0, 1.0]), 2.0)
    assert sphere.from_dim == 2
    assert sphere.to_dim == 3

    x = torch.tensor([[0.0, 0.0]])
    y = sphere(x)
    assert torch.allclose(y, torch.tensor([[3.0, 1.0, 1.0]]))
    # with pytest.warns(UserWarning):
    yp = sphere.jac(x)
    # NOTE(Virgile): this is not the actual jacobian of the mapping,
    # however the true jacobian is not ivertible at poles...
    assert torch.allclose(yp, torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]) * 2.0)


def test_Segment():
    # 1D segment
    segment = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    assert segment.from_dim == 1
    assert segment.to_dim == 1

    x = torch.tensor([[0.0], [0.5]])
    y = segment(x)
    yy = torch.tensor([[1.0], [1.5]])
    assert torch.allclose(y, yy)
    yp = segment.jac(x)
    yyp = torch.tensor([[1.0], [1.0]])
    # print(yp)
    assert torch.allclose(yp, yyp)

    # 2D segment
    segment = Mapping.segment(torch.tensor([1.0, 1.0]), torch.tensor([2.0, 2.0]))
    assert segment.from_dim == 1
    assert segment.to_dim == 2

    x = torch.tensor([[0.0], [0.5]])
    y = segment(x)
    yy = torch.tensor([[1.0, 1.0], [1.5, 1.5]])
    assert torch.allclose(y, yy)
    yp = segment.jac(x)
    yyp = torch.tensor([[[1.0], [1.0]], [[1.0], [1.0]]])
    # print(yp)
    assert torch.allclose(yp, yyp)

    # 3D segment
    segment = Mapping.segment(
        torch.tensor([1.0, 1.0, 0.0]), torch.tensor([2.0, 2.0, 0.0])
    )
    assert segment.from_dim == 1
    assert segment.to_dim == 3

    x = torch.tensor([[0.0], [0.5]])
    y = segment(x)
    yy = torch.tensor([[1.0, 1.0, 0.0], [1.5, 1.5, 0.0]])
    assert torch.allclose(y, yy)
    yp = segment.jac(x)
    yyp = torch.tensor([[[1.0], [1.0], [0.0]], [[1.0], [1.0], [0.0]]])
    # print(yp)
    assert torch.allclose(yp, yyp)


def test_Square():
    # 2D square
    square = Mapping.square(
        torch.tensor([1.0, 1.0]), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    )
    assert square.from_dim == 2
    assert square.to_dim == 2

    x = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
    y = square(x)
    yy = torch.tensor([[1.0, 1.0], [1.5, 1.5]])
    assert torch.allclose(y, yy)
    yp = square.jac(x)
    yyp = torch.tensor([[[1.0, 0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]])
    # print(yp)
    assert torch.allclose(yp, yyp)

    # # 3D square
    square = Mapping.square(
        torch.tensor([1.0, 1.0, 0]),
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0]),
    )
    assert square.from_dim == 2
    assert square.to_dim == 3

    x = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
    y = square(x)
    yy = torch.tensor([[1.0, 1.0, 0.0], [1.5, 1.5, 0.0]])
    assert torch.allclose(y, yy)
    yp = square.jac(x)
    yyp = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]]
    )
    # print(yp)Ò
    assert torch.allclose(yp, yyp)


def test_Hypersquare():
    # k=2 in 2D must agree with Mapping.square
    origin = torch.tensor([1.0, 1.0])
    basis = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    hypersquare = Mapping.hypersquare(origin, basis)
    square = Mapping.square(origin, basis[0], basis[1])
    assert hypersquare.from_dim == 2
    assert hypersquare.to_dim == 2

    x = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
    assert torch.allclose(hypersquare(x), square(x))
    assert torch.allclose(hypersquare.jac(x), square.jac(x))

    # k=3 in 4D: a facet of a hypercube, not expressible with Mapping.square
    origin = torch.tensor([1.0, 0.0, 0.0, 0.0])
    basis = torch.tensor(
        [
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    hypersquare = Mapping.hypersquare(origin, basis)
    assert hypersquare.from_dim == 3
    assert hypersquare.to_dim == 4

    x = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])
    y = hypersquare(x)
    yy = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.5, 0.5], [1.0, 2.0, 3.0, 1.0]]
    )
    assert torch.allclose(y, yy)

    yp = hypersquare.jac(x)
    yyp = torch.stack((basis.transpose(0, 1),) * 3, dim=0)
    assert torch.allclose(yp, yyp)


def test_Rot2D():
    centers = [torch.tensor([0.0, 0.0]), torch.tensor([1.0, 0.0])]
    angles = [torch.tensor(0.0), torch.tensor(torch.pi / 3)]
    matrices = [
        torch.tensor(
            [
                [torch.cos(angleT), -torch.sin(angleT)],
                [torch.sin(angleT), torch.cos(angleT)],
            ],
            dtype=torch.get_default_dtype(),
        )
        for angleT in angles
    ]

    rot2Ds = [Mapping.rot_2d(angle, center) for angle, center in zip(angles, centers)]
    assert all(rot2D.from_dim == 2 for rot2D in rot2Ds)
    assert all(rot2D.to_dim == 2 for rot2D in rot2Ds)

    def rot(x: torch.Tensor, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = x - c
        return (r @ x.T).T + c

    nbpoints = 11
    x = torch.rand((nbpoints, 2))
    ys = [rot2D(x) for rot2D in rot2Ds]
    yys = [rot(x, mat, cen) for mat, cen in zip(matrices, centers)]
    assert all(torch.allclose(y, yy) for y, yy in zip(ys, yys))
    inv_ys = [rot2D.inv(x) for rot2D in rot2Ds]
    inv_yys = [rot(x, mat.T, cen) for mat, cen in zip(matrices, centers)]
    assert all(torch.allclose(y, yy) for y, yy in zip(inv_ys, inv_yys))
    yps = [rot2D.jac(x) for rot2D in rot2Ds]
    yyps = [torch.stack((mat,) * nbpoints, dim=0) for mat in matrices]
    assert all(torch.allclose(y, yy) for y, yy in zip(yps, yyps))
    inv_yps = [rot2D.jac_inv(x) for rot2D in rot2Ds]
    inv_yyps = [torch.stack((mat.T,) * nbpoints, dim=0) for mat in matrices]
    assert all(torch.allclose(y, yy) for y, yy in zip(inv_yps, inv_yyps))


def test_Rot3D():
    axes = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])]
    centers = [torch.tensor([0.0, 0.0, 0.0]), torch.tensor([1.0, 0.0, 0.0])]
    angles = [torch.tensor(0.0), torch.tensor(torch.pi / 3)]

    rot3Ds = [
        Mapping.rot_3d(axis, angle, center)
        for axis, angle, center in zip(axes, angles, centers)
    ]
    assert all(rot3D.from_dim == 3 for rot3D in rot3Ds)
    assert all(rot3D.to_dim == 3 for rot3D in rot3Ds)

    coss = [torch.cos(angle) for angle in angles]
    sins = [torch.sin(angle) for angle in angles]

    axes = [axis / torch.linalg.norm(axis) for axis in axes]
    Id = torch.eye(3, dtype=torch.get_default_dtype())
    Qs = [
        torch.tensor(
            [
                [0.0, -axis[..., 2], axis[..., 1]],
                [axis[..., 2], 0.0, -axis[..., 0]],
                [-axis[..., 1], axis[..., 0], 0.0],
            ]
        )
        for axis in axes
    ]

    matrices = [(Id + s * Q + (1 - c) * Q @ Q) for c, s, Q in zip(coss, sins, Qs)]

    def rot(x: torch.Tensor, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = x - c
        return (r @ x.T).T + c

    # test invarience of axis
    xs = [(center + 0.5 * axis)[None, ...] for center, axis in zip(centers, axes)]
    assert all(torch.allclose(rot3D(x), x) for rot3D, x in zip(rot3Ds, xs))

    nbpoints = 11
    x = torch.rand((nbpoints, 3))
    ys = [rot3D(x) for rot3D in rot3Ds]
    yys = [rot(x, mat, cen) for mat, cen in zip(matrices, centers)]
    assert all(torch.allclose(y, yy) for y, yy in zip(ys, yys))
    inv_ys = [rot3D.inv(x) for rot3D in rot3Ds]
    inv_yys = [rot(x, mat.T, cen) for mat, cen in zip(matrices, centers)]
    assert all(torch.allclose(y, yy) for y, yy in zip(inv_ys, inv_yys))
    yps = [rot3D.jac(x) for rot3D in rot3Ds]
    yyps = [torch.stack((mat,) * nbpoints, dim=0) for mat in matrices]
    assert all(torch.allclose(y, yy) for y, yy in zip(yps, yyps))
    inv_yps = [rot3D.jac_inv(x) for rot3D in rot3Ds]
    inv_yyps = [torch.stack((mat.T,) * nbpoints, dim=0) for mat in matrices]
    assert all(torch.allclose(y, yy) for y, yy in zip(inv_yps, inv_yyps))
