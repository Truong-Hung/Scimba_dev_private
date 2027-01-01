import pytest
import torch

from scimba_torch.domain.sdf import PolygonalApproxSignedDistance

dtypes = [torch.float, torch.double]


@pytest.mark.parametrize("dtype", dtypes)
def test_initialization(dtype):
    # The default dtype is process-wide: set back to double (scimba_torch's
    # default), or it leaks into every later test of the same xdist worker.
    try:
        torch.set_default_dtype(dtype)

        points = [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ]  # A square centred at the origin
        sdf = PolygonalApproxSignedDistance(dim=2, points=points, threshold=0.01)

        assert sdf.dim == 2
        assert sdf.threshold == 0.01
        assert sdf.points.shape == (4, 2)
        assert torch.allclose(sdf.points, torch.tensor(points))
    finally:
        torch.set_default_dtype(torch.double)


def test_vectorial_product():
    sdf = PolygonalApproxSignedDistance(dim=2, points=[[0, 0], [1, 1]])
    x = torch.tensor([[1, 0], [0, 1]])
    y = torch.tensor([[0, 1], [1, 0]])

    result = sdf.vectorial_product(x, y)
    expected = torch.tensor([1, -1])  # Résultats attendus
    assert torch.allclose(result, expected)


def test_dot_product():
    sdf = PolygonalApproxSignedDistance(dim=2, points=[[0, 0], [1, 1]])
    x = torch.tensor([[1, 0], [0, 1]])
    y = torch.tensor([[0, 1], [1, 0]])

    result = sdf.dot_product(x, y)
    expected = torch.tensor([0, 0])  # Les produits scalaires attendus
    assert torch.allclose(result, expected)


def test_vect_x_to_xi():
    points = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    sdf = PolygonalApproxSignedDistance(dim=2, points=points)
    x = torch.tensor([[0.0, 0.0], [1.0, 1.0]])

    result = sdf.vect_x_to_xi(x, 0)  # Le premier point est (1, 0)
    expected = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
    assert torch.allclose(result, expected)


def test_dist():
    sdf = PolygonalApproxSignedDistance(dim=2, points=[[0, 0]])
    vectors = torch.tensor([[3.0, 4.0], [1.0, 1.0]])

    result = sdf.dist(vectors)
    expected = torch.tensor([5.0, 2**0.5])  # Normes des vecteurs
    assert torch.allclose(result, expected)


def test_phi():
    points = [[1, 0], [0, 1], [-1, 0], [0, -1]]  # Un carré centré à l'origine
    sdf = PolygonalApproxSignedDistance(dim=2, points=points)
    x = torch.tensor([[0.5, 0.5], [-0.5, -0.5]])

    result = sdf.phi(x)
    assert result.shape == (2, 1)  # Vérification des dimensions
    assert result[0].item() > 0  # Phi doit être positif


def test_sdf():
    points = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
    ]  # Un carré centré à l'origine
    sdf = PolygonalApproxSignedDistance(dim=2, points=points)
    x_inside = torch.tensor(
        [[0.1, 0.1], [-0.1, -0.1]]
    )  # Points proches de l'origine (intérieur)
    x_outside = torch.tensor([[1.5, 0], [0, -1.5]])  # Points à l'extérieur

    sdf_inside = sdf.sdf(x_inside)
    sdf_outside = sdf.sdf(x_outside)

    assert (sdf_inside < 0).all()  # Distances négatives à l'intérieur
    assert (sdf_outside > 0).all()  # Distances positives à l'extérieur


def test_sdf_segment():
    from scimba_torch.domain.meshless_domain.domain_2d import Segment2D

    pt1 = torch.tensor([0.2, 0.6])
    pt2 = torch.tensor([1.0, 0.0])
    segment = Segment2D(pt1, pt2)
    sdf = segment.get_sdf()

    def sdf_(x):
        return sdf(x.unsqueeze(0)).squeeze(0)

    jac_sdf = torch.func.vmap(torch.func.jacrev(sdf_))

    pts = pt1 + torch.linspace(0.1, 0.9, 10).unsqueeze(1) * (pt2 - pt1)

    assert sdf(pts).shape == (10, 1)  # Vérification des dimensions
    assert torch.allclose(sdf(pts), torch.zeros(10, 1), atol=1e-6)  # 0 sur le segment

    # on verifie que la sdf est bien normalizée i.e. derivee % normale exterieure = 1
    outward_normal = torch.tensor([-(pt2 - pt1)[1], (pt2 - pt1)[0]])
    outward_normal = outward_normal / torch.norm(outward_normal)
    outward_normal = outward_normal.repeat(10, 1).unsqueeze(2)

    # On décale un peu pour éviter les nan dans le calcul du jacobien...
    jac_sdf_pts = jac_sdf(pts + torch.tensor([1e-6, 1e-6]))
    res = torch.bmm(jac_sdf_pts, outward_normal).ravel()
    assert torch.allclose(res, torch.ones(10), atol=1e-6)

    pts = pt1 + torch.linspace(-1, -0.1, 10).unsqueeze(1) * (pt2 - pt1)
    assert torch.all(sdf(pts) > 0)  # >0 en dehors du segment


def test_sdf_circle():
    from scimba_torch.domain.meshless_domain.domain_2d import Circle2D

    center = torch.tensor([0.2, 2.1])
    radius = 0.5
    circle = Circle2D(center, radius)
    sdf = circle.get_sdf()

    def sdf_(x):
        return sdf(x.unsqueeze(0)).squeeze(0)

    jac_sdf = torch.func.vmap(torch.func.jacrev(sdf_))

    temp = torch.linspace(0, 2 * torch.pi, 10)
    pts = center + torch.stack([torch.cos(temp), torch.sin(temp)], axis=1) * radius

    assert sdf(pts).shape == (10, 1)  # Vérification des dimensions
    assert torch.allclose(sdf(pts), torch.zeros(10, 1), atol=1e-6)  # 0 sur le cercle

    # on verifie que la sdf est bien normalizée
    outward_normal = pts - center
    outward_normal = outward_normal / torch.norm(outward_normal, dim=1, keepdim=True)
    outward_normal = outward_normal.unsqueeze(2)
    jac_sdf_pts = jac_sdf(pts)
    res = torch.bmm(jac_sdf_pts, outward_normal).ravel()
    assert torch.allclose(res, torch.ones(10), atol=1e-6)

    pts = center + torch.stack([torch.cos(temp), torch.sin(temp)], axis=1) * (
        radius + 0.1
    )
    assert torch.all(sdf(pts) > 0)  # >0 en dehors du cercle


def test_sdf_arc_circle():
    from scimba_torch.domain.meshless_domain.domain_2d import ArcCircle2D

    center = torch.tensor([0.2, 2.1])
    radius = 0.5
    theta1 = torch.pi / 4
    theta2 = 3 * torch.pi / 4
    arc_circle = ArcCircle2D(center, radius, torch.tensor(theta1), torch.tensor(theta2))

    sdf = arc_circle.get_sdf()

    def sdf_(x):
        return sdf(x.unsqueeze(0)).squeeze(0)

    jac_sdf = torch.func.vmap(torch.func.jacrev(sdf_))

    temp = torch.linspace(theta1 + 0.1, theta2 - 0.1, 10)
    pts = center + torch.stack([torch.cos(temp), torch.sin(temp)], axis=1) * radius
    assert torch.allclose(sdf(pts), torch.zeros(10, 1), atol=1e-6)  # 0 sur le cercle

    # on verifie que la sdf est bien normalizée
    # on decale un peu les pts pour eviter les nan dans le calcul du jacobien
    pts = center + torch.stack([torch.cos(temp), torch.sin(temp)], axis=1) * (
        radius + 1e-6
    )

    outward_normal = pts - center
    outward_normal = outward_normal / torch.norm(outward_normal, dim=1, keepdim=True)
    outward_normal = outward_normal.unsqueeze(2)
    jac_sdf_pts = jac_sdf(pts)
    res = torch.bmm(jac_sdf_pts, outward_normal).ravel()
    assert torch.allclose(res, torch.ones(10), atol=1e-6)

    temp = torch.linspace(theta2 + 0.1, theta1 - 0.1 + 2 * torch.pi, 10)
    pts = center + torch.stack([torch.cos(temp), torch.sin(temp)], axis=1) * radius
    assert torch.all(sdf(pts) > 0)  # >0 en dehors de l'arc de cercle


def test_sdf_sphere():
    from scimba_torch.domain.meshless_domain.domain_3d import Sphere3D

    center = torch.tensor([0.2, 2.1, -1.2])
    radius = 0.5
    sphere = Sphere3D(center, radius)
    sdf = sphere.get_sdf()

    def sdf_(x):
        return sdf(x.unsqueeze(0)).squeeze(0)

    jac_sdf = torch.func.vmap(torch.func.jacrev(sdf_))

    temp0 = torch.linspace(0, torch.pi, 10)
    temp1 = torch.linspace(0, 2 * torch.pi, 10)
    pts = (
        torch.stack(
            [
                torch.cos(temp0),
                torch.sin(temp0) * torch.cos(temp1),
                torch.sin(temp0) * torch.sin(temp1),
            ],
            axis=1,
        )
        * radius
        + center
    )

    assert sdf(pts).shape == (10, 1)  # Vérification des dimensions
    assert torch.allclose(sdf(pts), torch.zeros(10, 1), atol=1e-6)  # 0 sur la sphere

    # on verifie que la sdf est bien normalizée
    outward_normal = pts - center
    outward_normal = outward_normal / torch.norm(outward_normal, dim=1, keepdim=True)
    outward_normal = outward_normal.unsqueeze(2)
    jac_sdf_pts = jac_sdf(pts)
    res = torch.bmm(jac_sdf_pts, outward_normal).ravel()
    assert torch.allclose(res, torch.ones(10), atol=1e-6)

    pts = (pts - center) * 1.1 + center
    assert torch.all(sdf(pts) > 0)  # >0 en dehors de la sphere


if __name__ == "__main__":
    test_initialization()
    test_vectorial_product()
    test_dot_product()
    test_vect_x_to_xi()
    test_dist()
    test_phi()
    test_sdf()
    test_sdf_segment()
    test_sdf_circle()
    test_sdf_arc_circle()
    test_sdf_sphere()
    print("all the tests are ok !!")
