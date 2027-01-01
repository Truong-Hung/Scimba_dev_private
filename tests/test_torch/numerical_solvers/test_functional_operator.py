from collections import OrderedDict

import pytest
import torch

from scimba_torch.numerical_solvers.functional_operator import (
    FunctionalOperator,
    _is_type_keys,
    apply_dict_of_func_to_func,
    apply_dict_of_vmap_to_label_tensors,
    apply_func_to_dict_of_func,
    cat_dict_of_tensors_with_indexes,
    check_functional_operator_against_keys,
    compose_funcs,
    split_label_tensors_to_dict_of_tensors_with_indexes,
    vectorize_dict_of_func,
)


def test__is_type_keys():
    assert _is_type_keys(1)
    assert not _is_type_keys(1.0)
    assert not _is_type_keys([1])

    assert _is_type_keys((1,))
    assert _is_type_keys(
        (
            1,
            2,
        )
    )
    assert not _is_type_keys((1, 1.0))


def test_split_LabelTensors_to_dict_of_tensors_with_indexes():
    nlabels = 3
    llabels = [i for i in range(nlabels)]
    mulc = 10
    batchsize = nlabels * mulc

    labels = torch.tensor((llabels * mulc), dtype=torch.long)
    args = [
        torch.ones((batchsize, 2)) * labels[:, None],
        torch.ones((batchsize, 3)) * labels[:, None],
        torch.ones((batchsize, 1)) * labels[:, None],
    ]
    splitting_scheme = [(0, 1), 2, 3]

    odict = split_label_tensors_to_dict_of_tensors_with_indexes(
        splitting_scheme, labels, *args
    )

    assert isinstance(odict, OrderedDict)
    assert len(odict) == 3
    assert (key == splitting_scheme[i] for i, key in enumerate(odict))

    temp = torch.tensor(([0, 1] * mulc), dtype=torch.long)
    expected_0_0 = [
        torch.ones((2 * mulc, 2)) * temp[:, None],
        torch.ones((2 * mulc, 3)) * temp[:, None],
        torch.ones((2 * mulc, 1)) * temp[:, None],
    ]
    expected_0_1 = torch.arange(0, len(labels), dtype=torch.long)[
        torch.isin(labels, torch.tensor([0, 1], dtype=torch.long))
    ]

    assert all(
        torch.equal(el1, el2) for el1, el2 in zip(expected_0_0, odict[(0, 1)][0])
    )
    assert torch.equal(expected_0_1, odict[(0, 1)][1])

    expected_1_0 = [
        torch.ones((mulc, 2)) * 2,
        torch.ones((mulc, 3)) * 2,
        torch.ones((mulc, 1)) * 2,
    ]
    expected_1_1 = torch.arange(0, len(labels), dtype=torch.long)[labels == 2]
    assert all(torch.equal(el1, el2) for el1, el2 in zip(expected_1_0, odict[2][0]))
    assert torch.equal(expected_1_1, odict[2][1])

    expected_2_0 = [torch.ones((0, 2)), torch.ones((0, 3)), torch.ones((0, 1))]
    assert all(torch.equal(el1, el2) for el1, el2 in zip(expected_2_0, odict[3][0]))
    assert torch.equal(torch.tensor([]), odict[3][1])
    assert odict[3][1].shape[0] == 0


def test_cat_dict_of_tensors_with_indexes():
    nlabels = 3
    llabels = [i for i in range(nlabels)]
    mulc = 10
    batchsize = nlabels * mulc

    labels = torch.tensor((llabels * mulc), dtype=torch.long)
    args = [
        torch.ones((batchsize, 2)) * labels[:, None],
        torch.ones((batchsize, 3)) * labels[:, None],
        torch.ones((batchsize, 1)) * labels[:, None],
    ]
    splitting_scheme = [(0, 1), 2, 3]

    odict = split_label_tensors_to_dict_of_tensors_with_indexes(
        splitting_scheme, labels, *args
    )

    args2 = cat_dict_of_tensors_with_indexes(odict)

    assert all(torch.equal(el1, el2) for el1, el2 in zip(args, args2))


def func_one(x):
    return torch.ones_like(x[:, 0])


def op0(func, *args):
    return 0.0 * func(*args)


def op1(func, *args):
    return 1.0 * func(*args)


def op2(func, *args):
    return 2.0 * func(*args)


def op3(func, *args):
    return 3.0 * func(*args)


def test_compose_funcs():
    func = compose_funcs(op2, func_one)

    batchsize = 30
    x = torch.rand((batchsize, 2))
    assert torch.equal(func(x), func_one(x) * 2.0)


def test_apply_dict_of_func_to_func():
    dict_of_func1 = OrderedDict([(0, op0), (1, op1), (2, op2)])
    dict_of_func2 = apply_dict_of_func_to_func(dict_of_func1, func_one)
    assert isinstance(dict_of_func2, OrderedDict)
    assert len(dict_of_func2) == len(dict_of_func1)
    assert all(key1 == key2 for key1, key2 in zip(dict_of_func1, dict_of_func2))

    batchsize = 30

    x = torch.rand((batchsize, 2))
    assert torch.equal(dict_of_func2[0](x), func_one(x) * 0.0)
    assert torch.equal(dict_of_func2[1](x), func_one(x) * 1.0)
    assert torch.equal(dict_of_func2[2](x), func_one(x) * 2.0)

    dict_of_func1 = OrderedDict([((0, 1), op0), (2, op1)])
    dict_of_func2 = apply_dict_of_func_to_func(dict_of_func1, func_one)
    assert isinstance(dict_of_func2, OrderedDict)
    assert len(dict_of_func2) == len(dict_of_func1)
    assert all(key1 == key2 for key1, key2 in zip(dict_of_func1, dict_of_func2))

    batchsize = 30

    x = torch.rand((batchsize, 2))
    assert torch.equal(dict_of_func2[(0, 1)](x), func_one(x) * 0.0)
    assert torch.equal(dict_of_func2[2](x), func_one(x) * 1.0)


def test_apply_func_to_dict_of_func():
    dict_of_func1 = OrderedDict([(0, op0), (1, op1), (2, op2)])
    dict_of_func2 = apply_dict_of_func_to_func(dict_of_func1, func_one)

    dict_of_func3 = apply_func_to_dict_of_func(op3, dict_of_func2)

    assert isinstance(dict_of_func3, OrderedDict)
    assert len(dict_of_func3) == len(dict_of_func2)
    assert all(key2 == key3 for key2, key3 in zip(dict_of_func3, dict_of_func3))

    batchsize = 30

    x = torch.rand((batchsize, 2))
    assert torch.equal(dict_of_func3[0](x), func_one(x) * 0.0 * 3.0)
    assert torch.equal(dict_of_func3[1](x), func_one(x) * 1.0 * 3)
    assert torch.equal(dict_of_func3[2](x), func_one(x) * 2.0 * 3)


def func_id(x):
    return x[:, 0]


def func_id_non_batched(x):
    return x[0]


def func_id_2(x, y):
    return x[:, 0] * y[:, 0]


def func_id_2_non_batched(x, y):
    return x[0] * y[0]


def func_id_3(x, y, theta):
    return x[:, 0] * y[:, 0] * torch.sum(theta)


def func_id_3_non_batched(x, y, theta):
    return x[0] * y[0] * torch.sum(theta)


def test_vectorize_dict_of_func():
    dict_of_func1 = OrderedDict([(0, op0), (1, op1), (2, op2)])
    dict_of_func2 = apply_dict_of_func_to_func(dict_of_func1, func_id)

    dict_of_func2_non_batched = apply_dict_of_func_to_func(
        dict_of_func1, func_id_non_batched
    )

    batchsize = 30
    x = torch.rand((batchsize, 2))

    assert all(
        torch.equal(dict_of_func2[key1](x)[0], dict_of_func2_non_batched[key2](x[0, :]))
        for key1, key2 in zip(dict_of_func2, dict_of_func2_non_batched)
    )

    dict_of_func2_vectorized = vectorize_dict_of_func((0), dict_of_func2_non_batched)

    # print("dict_of_func2[1](x)[0]: ", dict_of_func2[1](x)[0])
    # print("dict_of_func2_vectorized[1](x)[0]: ", dict_of_func2_vectorized[1](x)[0])

    assert all(
        torch.equal(dict_of_func2[key1](x), dict_of_func2_vectorized[key2](x))
        for key1, key2 in zip(dict_of_func2, dict_of_func2_vectorized)
    )

    dict_of_func2 = apply_dict_of_func_to_func(dict_of_func1, func_id_2)
    dict_of_func2_non_batched = apply_dict_of_func_to_func(
        dict_of_func1, func_id_2_non_batched
    )
    dict_of_func2_vectorized = vectorize_dict_of_func((0, 0), dict_of_func2_non_batched)

    x, y = torch.rand((batchsize, 2)), torch.rand((batchsize, 2))

    assert all(
        torch.equal(dict_of_func2[key1](x, y), dict_of_func2_vectorized[key2](x, y))
        for key1, key2 in zip(dict_of_func2, dict_of_func2_vectorized)
    )

    dict_of_func2 = apply_dict_of_func_to_func(dict_of_func1, func_id_3)
    dict_of_func2_non_batched = apply_dict_of_func_to_func(
        dict_of_func1, func_id_3_non_batched
    )
    dict_of_func2_vectorized = vectorize_dict_of_func(
        (0, 0, None), dict_of_func2_non_batched
    )

    x, y, theta = (
        torch.rand((batchsize, 2)),
        torch.rand((batchsize, 2)),
        torch.rand((batchsize, 1)),
    )

    assert all(
        torch.equal(
            dict_of_func2[key1](x, y, theta),
            dict_of_func2_vectorized[key2](x, y, theta),
        )
        for key1, key2 in zip(dict_of_func2, dict_of_func2_vectorized)
    )


def func_id_3_labels(labels, x, y, theta):
    return labels * x[:, 0] * y[:, 0] * torch.sum(theta)


def func_id_3_labels_2(labels, x, y, theta):
    temp = x[:, 0] * y[:, 0] * torch.sum(theta)
    return torch.where(labels < 2, 0.0, 2.0 * temp)


def test_apply_dict_of_vmap_to_LabelTensors():
    dict_of_func1 = OrderedDict([(0, op0), (1, op1), (2, op2)])
    dict_of_func2_non_batched = apply_dict_of_func_to_func(
        dict_of_func1, func_id_3_non_batched
    )
    dict_of_func2_vectorized = vectorize_dict_of_func(
        (0, 0, None), dict_of_func2_non_batched
    )

    nlabels = 3
    llabels = [i for i in range(nlabels)]
    mulc = 10
    batchsize = nlabels * mulc

    labels = torch.tensor((llabels * mulc), dtype=torch.long)
    args = [
        torch.rand((batchsize, 2)),
        torch.rand((batchsize, 3)),
        torch.rand((batchsize, 1)),
    ]

    vals = func_id_3_labels(labels, *args)
    # print("vals.shape: ", vals.shape)
    # print("vals: ", vals)

    vals2 = apply_dict_of_vmap_to_label_tensors(
        [0, 1, 2], dict_of_func2_vectorized, args[-1], labels, *args[:-1]
    )
    # print("vals2.shape: ", vals2.shape)
    # print("vals2: ", vals2)

    assert torch.allclose(vals, vals2)

    dict_of_func1 = OrderedDict([((0, 1), op0), (2, op2)])
    dict_of_func2_non_batched = apply_dict_of_func_to_func(
        dict_of_func1, func_id_3_non_batched
    )
    dict_of_func2_vectorized = vectorize_dict_of_func(
        (0, 0, None), dict_of_func2_non_batched
    )

    vals = func_id_3_labels_2(labels, *args)
    # print("vals.shape: ", vals.shape)
    # print("vals: ", vals)

    vals2 = apply_dict_of_vmap_to_label_tensors(
        [(0, 1), 2], dict_of_func2_vectorized, args[-1], labels, *args[:-1]
    )
    # print("vals2.shape: ", vals2.shape)
    # print("vals2: ", vals2)

    assert torch.allclose(vals, vals2)


class MPDE:
    def __init__(self):
        self.dummy = 0.0
        pass

    def operator1(self, x, y, theta):
        return func_id_3(x, y, theta)

    def functional_operator1(self, func, x, y, theta):
        return op1(func, x, y, theta)

    def operator2_split(self, labels, x, y, theta):
        temp = func_id_3(x, y, theta)
        mask1 = torch.isin(labels, torch.tensor((0, 1), dtype=torch.long))
        mask2 = labels == 2
        tensor_of_indexes = torch.arange(0, len(labels), dtype=torch.long)
        return (
            0 * temp[tensor_of_indexes[mask1]],
            2 * temp[tensor_of_indexes[mask2]],
        )

    def operator2_not_split(self, labels, x, y, theta):
        return func_id_3_labels_2(labels, x, y, theta)

    def functional_operator2(self):
        return OrderedDict([((0, 1), op0), (2, op2)])

    def operator3_split(self, labels, x, y, theta):
        temp = func_id_3(x, y, theta)
        tensor_of_indexes = torch.arange(0, len(labels), dtype=torch.long)
        return (
            0 * temp[tensor_of_indexes[labels == 0]],
            0 * temp[tensor_of_indexes[labels == 1]],
            2 * temp[tensor_of_indexes[labels == 2]],
        )

    def functional_operator3(self):
        return OrderedDict([((0, 1, 2), op0)])


def test_FunctionalOperator():
    with pytest.raises(AttributeError, match="input PDE must have an attribute test"):
        FunctionalOperator(MPDE(), "test")

    with pytest.raises(
        AttributeError, match="attribute dummy of input pde must be a method"
    ):
        FunctionalOperator(MPDE(), "dummy")

    pde = MPDE()
    FOP = FunctionalOperator(pde, "functional_operator1")
    assert isinstance(FOP.dict_of_operators, OrderedDict)
    assert len(FOP.dict_of_operators) == 1
    assert all(key == 0 for key in FOP.dict_of_operators)
    assert all(key1 == key2 for key1, key2 in zip(FOP.keys, FOP.dict_of_operators))

    batchsize = 30
    labels = torch.zeros((batchsize,), dtype=torch.long)
    args = [
        torch.rand((batchsize, 2)),
        torch.rand((batchsize, 3)),
        torch.rand((batchsize, 1)),
    ]

    mdict = FOP.split_label_tensors(labels, *args[:-1])
    assert len(mdict) == 1
    assert all(key == 0 for key in mdict)
    assert all(torch.all(mdict[0][0][i] == args[i]) for i in range(len(mdict[0][0])))

    args2 = FOP.cat_dict_of_tensors(mdict)
    assert all(torch.all(t1 == t2) for t1, t2 in zip(args[:-1], args2))

    dict_of_func = FOP.apply_to_func(func_id_3_non_batched)
    dict_of_vmap = vectorize_dict_of_func((0, 0, None), dict_of_func)

    vals = pde.operator1(*args)
    vals2 = FOP.apply_dict_of_vmap_to_label_tensors(
        dict_of_vmap, args[-1], labels, *args[:-1]
    )

    assert torch.allclose(vals, vals2)

    dict_of_func = FOP.apply_func_to_dict_of_func(op3, dict_of_func)
    dict_of_vmap = vectorize_dict_of_func((0, 0, None), dict_of_func)
    vals2 = FOP.apply_dict_of_vmap_to_label_tensors(
        dict_of_vmap, args[-1], labels, *args[:-1]
    )

    assert torch.allclose(3 * vals, vals2)

    vals3 = FOP.cat_tuple_of_tensors((vals,), labels, *args[:-1])
    assert torch.allclose(vals, vals3)

    ##########################################################
    FOP = FunctionalOperator(pde, "functional_operator2")
    assert isinstance(FOP.dict_of_operators, OrderedDict)
    assert len(FOP.dict_of_operators) == 2
    assert ((0, 1) in FOP.dict_of_operators) and (2 in FOP.dict_of_operators)
    assert all(key1 == key2 for key1, key2 in zip(FOP.keys, FOP.dict_of_operators))

    assert FOP.flatten_keys == [0, 1, 2]

    nlabels = 3
    llabels = [i for i in range(nlabels)]
    mulc = 10
    batchsize = nlabels * mulc

    labels = torch.tensor((llabels * mulc), dtype=torch.long)
    args = [
        torch.rand((batchsize, 2)),
        torch.rand((batchsize, 3)),
        torch.rand((batchsize, 1)),
    ]

    mdict = FOP.split_label_tensors(labels, *args[:-1])
    assert len(mdict) == 2
    assert ((0, 1) in mdict) and (2 in mdict)

    args2 = FOP.cat_dict_of_tensors(mdict)
    assert all(torch.all(t1 == t2) for t1, t2 in zip(args[:-1], args2))

    dict_of_func = FOP.apply_to_func(func_id_3_non_batched)
    dict_of_vmap = vectorize_dict_of_func((0, 0, None), dict_of_func)

    vals_0, vals_1 = pde.operator2_split(labels, *args)
    vals = pde.operator2_not_split(labels, *args)
    vals2 = FOP.apply_dict_of_vmap_to_label_tensors(
        dict_of_vmap, args[-1], labels, *args[:-1]
    )

    assert torch.allclose(vals, vals2)

    vals3 = FOP.cat_tuple_of_tensors((vals_0, vals_1), labels, *args[:-1])
    assert torch.allclose(vals, vals3)

    vals_0, vals_1, vals2 = pde.operator3_split(labels, *args)

    vals3 = FOP.cat_tuple_of_tensors_along_flatten_keys(
        (vals_0, vals_1, vals2), labels, *args[:-1]
    )
    assert torch.allclose(vals, vals3)

    dict_of_func = FOP.apply_func_to_dict_of_func(op3, dict_of_func)
    dict_of_vmap = vectorize_dict_of_func((0, 0, None), dict_of_func)
    vals2 = FOP.apply_dict_of_vmap_to_label_tensors(
        dict_of_vmap, args[-1], labels, *args[:-1]
    )

    assert torch.allclose(3 * vals, vals2)


def test_check_functional_operator_against_keys():
    pde = MPDE()
    FOP = FunctionalOperator(pde, "functional_operator1")

    assert FOP.flatten_keys == [0]
    assert FOP.flatten_keys == [0]
    check_functional_operator_against_keys(
        FOP, "functional_operator1", FOP.flatten_keys
    )

    check_functional_operator_against_keys(FOP, "functional_operator1", [0, 1])

    FOP = FunctionalOperator(pde, "functional_operator2")
    assert FOP.flatten_keys == [0, 1, 2]

    check_functional_operator_against_keys(
        FOP, "functional_operator2", FOP.flatten_keys
    )

    with pytest.raises(ValueError):
        check_functional_operator_against_keys(FOP, "functional_operator2", [0, 1])

    FOP = FunctionalOperator(pde, "functional_operator3")
    print(FOP.keys)
    assert FOP.flatten_keys == [0, 1, 2]

    check_functional_operator_against_keys(
        FOP, "functional_operator3", FOP.flatten_keys
    )
