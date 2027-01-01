import pytest
import torch

from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor

###test LabelTensors


def test_LabelTensor_error():
    with pytest.raises(ValueError):
        LabelTensor(torch.tensor([]))

    with pytest.raises(ValueError):
        LabelTensor(torch.tensor([1.0]))

    with pytest.raises(ValueError):
        LabelTensor(torch.tensor(1.0))

    with pytest.raises(ValueError):
        LabelTensor(
            torch.tensor([[1.0, 1.0]]),
            torch.tensor([[1.0, 1.0], [2.0, 2.0]], dtype=torch.int32),
        )


def getTestTensors_Labels():
    tensors = [
        torch.tensor([[]]),
        torch.tensor([[1.0]]),
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    ]

    labels = [
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([0, 1]),
    ]

    return tensors, labels


def test_LabelTensor_init():
    ts, ls = getTestTensors_Labels()

    lts = [LabelTensor(t) for t in ts]
    assert all(lt.dim == t.shape[1] for lt, t in zip(lts, ts))
    assert all(torch.all(lt.labels == 0) for lt in lts)
    assert all(lt.shape == t.shape for lt, t in zip(lts, ts))

    lts = [LabelTensor(t, ll) for t, ll in zip(ts, ls)]
    assert all(lt.dim == t.shape[1] for lt, t in zip(lts, ts))
    assert all(torch.equal(lt.labels, ll) for lt, ll in zip(lts, ls))
    assert all(lt.shape == t.shape for lt, t in zip(lts, ts))


def test_LabelTensor_getitem():
    t = torch.tensor([[1.0]])
    lt = LabelTensor(t)

    with pytest.raises(IndexError):
        lt[1]

    with pytest.raises(IndexError):
        lt[0, 1]

    with pytest.raises(IndexError):
        lt[0, 0]

    with pytest.raises(IndexError):
        lt[0, 0, 1]

    assert lt[0].shape == (1, 1)
    assert torch.equal(lt[0].x, t)
    assert torch.all(lt[0].labels == 0)

    t = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    la = torch.tensor([0, 0, 2], dtype=torch.int32)
    lt = LabelTensor(t, la)

    assert lt[0].shape == (1, 2)
    assert torch.equal(lt[0].x, t[0:1])
    assert torch.all(lt[0].labels == 0)

    assert lt[0:2].shape == (2, 2)
    assert torch.equal(lt[0:2].x, t[0:2])
    assert torch.all(lt[0:2].labels == 0)


def test_LabelTensor_setitem():
    t = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    la = torch.tensor([0, 0, 2], dtype=torch.int32)
    lt = LabelTensor(t, la)

    t2 = torch.tensor([[0.0, 2.0], [0.0, 4.0]])
    la2 = torch.tensor([1, 1], dtype=torch.int32)
    lt2 = LabelTensor(t2, la2)

    lt[0:2] = lt2
    assert torch.equal(lt[0:2].x, t2)
    assert torch.all(lt[0:2].labels == 1)


def test_LabelTensor_repeat():
    x = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    labels = torch.tensor([0, 1])
    tensor = LabelTensor(x, labels)

    nb_repeat = 3
    n_shape_0 = nb_repeat * tensor.shape[0]
    repeated = tensor.repeat(nb_repeat)
    assert repeated.x.shape[0] == n_shape_0
    assert repeated.labels.shape[0] == n_shape_0

    x_repeated = x.repeat_interleave(nb_repeat, dim=0)
    labels_repeated = labels.repeat_interleave(nb_repeat, dim=0)
    assert torch.equal(repeated.x, x_repeated)
    assert torch.equal(repeated.labels, labels_repeated)


def test_LabelTensor_cat():
    x1 = torch.tensor([[1.0, 2.0]])
    labels1 = torch.tensor([0])
    tensor1 = LabelTensor(x1, labels1)

    x2 = torch.tensor([[3.0, 4.0]])
    labels2 = torch.tensor([1])
    tensor2 = LabelTensor(x2, labels2)

    concatenated = LabelTensor.cat([tensor1, tensor2])
    assert concatenated.x.shape[0] == 2
    assert concatenated.labels.shape[0] == 2


def test_LabelTensor_str():
    x = LabelTensor(torch.tensor([[1.0, 2.0]]))
    x.__str__()


def test_LabelTensor_detach():
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0])
    tensor = LabelTensor(x, labels)

    detached = tensor.detach()
    x_device = x.device.type
    assert detached.x.device.type == x_device


def test_LabelTensor_add():
    x = torch.tensor([[1.0, 2.0]])
    labels = torch.tensor([0])
    tensor = LabelTensor(x, labels)

    result = tensor + 1.0
    assert result.x.equal(torch.tensor([[2.0, 3.0]]))

    x2 = torch.tensor([[1.0, 2.0]])
    labels2 = torch.tensor([0])
    tensor2 = LabelTensor(x2, labels2)

    res = tensor + tensor2
    assert torch.equal(res.x, x + x2)
    assert torch.equal(res.labels, labels)

    x3 = torch.tensor([[1.0, 2.0]])
    labels3 = torch.tensor([1])
    tensor3 = LabelTensor(x3, labels3)
    with pytest.raises(ValueError):
        _ = tensor + tensor3


def test_LabelTensor_sub():
    x = torch.tensor([[1.0, 2.0]])
    labels = torch.tensor([0])
    tensor = LabelTensor(x, labels)

    result = tensor - 1.0
    assert result.x.equal(torch.tensor([[0.0, 1.0]]))

    x2 = torch.tensor([[1.0, 2.0]])
    labels2 = torch.tensor([0])
    tensor2 = LabelTensor(x2, labels2)

    res = tensor - tensor2
    assert torch.equal(res.x, x - x2)
    assert torch.equal(res.labels, labels)

    x3 = torch.tensor([[1.0, 2.0]])
    labels3 = torch.tensor([1])
    tensor3 = LabelTensor(x3, labels3)
    with pytest.raises(ValueError):
        _ = tensor - tensor3


def test_LabelTensor_mul():
    x = torch.tensor([[1.0, 2.0]])
    labels = torch.tensor([0])
    tensor = LabelTensor(x, labels)

    result = tensor * 2.0
    assert result.x.equal(torch.tensor([[2.0, 4.0]]))

    x2 = torch.tensor([[1.0, 2.0]])
    labels2 = torch.tensor([0])
    tensor2 = LabelTensor(x2, labels2)

    res = tensor * tensor2
    assert torch.equal(res.x, x * x2)
    assert torch.equal(res.labels, labels)

    x3 = torch.tensor([[1.0, 2.0]])
    labels3 = torch.tensor([1])
    tensor3 = LabelTensor(x3, labels3)
    with pytest.raises(ValueError):
        _ = tensor * tensor3


def test_LabelTensor_rmul():
    x = torch.tensor([[1.0, 2.0]])
    labels = torch.tensor([0])
    tensor = LabelTensor(x, labels)

    result = 2.0 * tensor
    assert result.x.equal(torch.tensor([[2.0, 4.0]]))


def test_LabelTensor_nograd():
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0])
    tensor = LabelTensor(x, labels)

    assert tensor.x.requires_grad

    nograd = tensor.no_grad()

    assert torch.equal(nograd.x, x)
    assert not nograd.x.requires_grad


def test_LabelTensor_unsqueeze():
    x = torch.tensor([[[1.0, 2.0]]])
    labels = torch.tensor([0])
    tensor = LabelTensor(x, labels)

    result = tensor.unsqueeze(-1)
    assert result.shape == x.unsqueeze(-1).shape


def test_LabelTensor_concatenate():
    t1 = LabelTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[1]]))
    t2 = LabelTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[1]]))

    t3 = t1.concatenate(t2, 0)
    assert t3.shape == (2, 2)
    assert t3.labels.shape == (2, 1)

    t3 = t1.concatenate(t2, 1)
    assert t3.shape == (1, 4)
    assert t3.labels.shape == (1, 2)

    with pytest.raises(IndexError):
        t1.concatenate(t2, 2)

    t1 = LabelTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([1]))
    t2 = LabelTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([1]))

    t3 = t1.concatenate(t2, 0)
    assert t3.shape == (2, 2)
    assert t3.labels.shape == (2,)

    t3 = t1.concatenate(t2, 1)
    assert t3.shape == (1, 4)
    assert t3.labels.shape == (1, 2)

    with pytest.raises(IndexError):
        t1.concatenate(t2, 2)


def test_LabelTensor_get_components():
    x = torch.tensor([[1.0], [3.0]])
    labels = torch.tensor([0, 1])
    tensor = LabelTensor(x, labels)

    coords = tensor.get_components()
    assert isinstance(coords, torch.Tensor)
    assert coords.equal(torch.tensor([[1.0], [3.0]]))

    coords_label = tensor.get_components(label=0)
    assert isinstance(coords, torch.Tensor)
    assert coords_label.equal(torch.tensor([[1.0]]))

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    labels = torch.tensor([0, 1])
    tensor = LabelTensor(x, labels)

    coords = tensor.get_components()
    assert isinstance(coords, tuple)
    assert len(coords) == 2
    assert coords[0].equal(torch.tensor([[1.0], [3.0]]))
    assert coords[1].equal(torch.tensor([[2.0], [4.0]]))

    coords_label = tensor.get_components(label=0)
    assert isinstance(coords, tuple)
    assert coords_label[0].equal(torch.tensor([[1.0]]))
    assert coords_label[1].equal(torch.tensor([[2.0]]))

    with pytest.raises(ValueError):
        coords_label = tensor.get_components(label=2)


def test_MultiLabelTensor_init_errors():
    with pytest.raises(ValueError):
        MultiLabelTensor(torch.tensor([]))

    with pytest.raises(ValueError):
        MultiLabelTensor(
            torch.rand((1, 2)), [torch.randint(0, 2, (2,)), torch.randint(0, 2, (1,))]
        )


def test_MultiLabelTensor_init():
    shapes = [(1, 0), (2, 2), (2, 3)]
    xs = [torch.rand(shape, dtype=torch.get_default_dtype()) for shape in shapes]
    labelss = [
        [
            torch.randint(0, 2, (shape[0],), dtype=torch.int32),
            torch.randint(0, 2, (shape[0],), dtype=torch.int32),
        ]
        for shape in shapes
    ]
    ts = [MultiLabelTensor(x, labels) for x, labels in zip(xs, labelss)]
    assert all(t.w is x for t, x in zip(ts, xs))
    assert all(t.size == x.shape[1] for t, x in zip(ts, xs))
    assert all(t.labels is labels for t, labels in zip(ts, labelss))
    assert all(t.shape == x.shape for t, x in zip(ts, xs))


def test_MultiLabelTensor_get_components():
    shapes = [(1, 0), (2, 1), (2, 2), (2, 3)]
    xs = [torch.rand(shape, dtype=torch.get_default_dtype()) for shape in shapes]
    labelss = [
        [
            torch.randint(0, 2, (shape[0],), dtype=torch.int32),
            torch.randint(0, 2, (shape[0],), dtype=torch.int32),
        ]
        for shape in shapes
    ]
    ts = [MultiLabelTensor(x, labels) for x, labels in zip(xs, labelss)]

    for i, shape in enumerate(shapes):
        comps = ts[i].get_components()
        if ts[i].size == 1:
            assert isinstance(comps, torch.Tensor)
            assert comps.shape == ts[i].shape
            assert torch.equal(comps, xs[i])
        else:
            assert isinstance(comps, tuple)
            assert len(comps) == ts[i].shape[1]
            assert all(
                torch.equal(comp, xs[i][:, j : j + 1]) for j, comp in enumerate(comps)
            )

            if ts[i].size > 1:
                index = torch.randint(0, shape[1], (1,), dtype=torch.int32).item()
                comp = ts[i].get_components(index)
                assert isinstance(comp, torch.Tensor)
                assert comp.shape == (ts[i].shape[0], 1)
                assert torch.equal(comp, xs[i][:, index : index + 1])

            else:
                index = 0
                with pytest.raises(IndexError):
                    comp = ts[i].get_components(index)


def test_MultiLabelTensor_restrict_to_labels():
    x = torch.tensor([1.0, 2.0, 1.0, 2.4, 3.4], requires_grad=True)[:, None]
    labels = [torch.tensor([0, 0, 0, 1, 1]), torch.tensor([1, 1, 0, 1, 0])]
    t = MultiLabelTensor(x, labels)

    with pytest.raises(ValueError):
        t.restrict_to_labels(labels=[1, 1, 0])

    res = t.restrict_to_labels(labels=[1, 1])
    assert res.shape == (1, 1)
    assert res[0] == 2.4

    x = torch.tensor([1.1, 2.0, 1.4], requires_grad=True)[:, None]
    labels = [torch.tensor([1, 0, 1]), torch.tensor([0, 1, 2])]
    t = MultiLabelTensor(x, labels)
    res = t.restrict_to_labels(labels=[1])
    assert res.shape == (2, 1)
    assert torch.allclose(res, torch.tensor([1.1, 1.4])[:, None])

    x = torch.tensor([1.1, 2.0, 1.4], requires_grad=True)[:, None]
    labels = [torch.tensor([1, 0, 1]), torch.tensor([0, 1, 2])]
    t = MultiLabelTensor(x, labels)
    res = t.restrict_to_labels(labels=None)
    assert res.shape == (3, 1)
    assert torch.allclose(res, torch.tensor([1.1, 2.0, 1.4])[:, None])

    x = torch.tensor([[1.1, 1.4], [2.0, 2.3], [0.8, 1.5]], requires_grad=True)
    labels = [torch.tensor([1, 0, 1]), torch.tensor([0, 1, 1])]
    t = MultiLabelTensor(x, labels)
    t1, _ = t.get_components()
    res = t.restrict_to_labels(t1, labels=[1, 1])
    assert res.shape == (1, 1)
    assert torch.allclose(res, torch.tensor([0.8])[:, None])


#
#
# if __name__ == "__main__":
#     test_initialization()
#     test_getitem()
#     test_get_componants()
#     test_setitem()
#     test_add()
#     test_detach()
#     test_sub()
#     test_repeat()
#     test_cat()
#     test_multilabel_and()
#     test_multilabel_or()
#     test_multilabel_nolabel()
#     test_multicomponents()
#     print("all test are ok !!")
