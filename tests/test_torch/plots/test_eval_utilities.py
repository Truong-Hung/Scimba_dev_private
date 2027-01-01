import numpy as np
import pytest
import torch

from scimba_torch.plots._utils.eval_utilities import (
    _compute_derivative_from_str_dict,
    _compute_derivatives_from_list_of_str,
    eval_on_np_tensors,
)
from test_torch.plots.common import (
    domain_v_circle,
    domain_v_interval,
    domain_x_interval,
    domain_x_square,
    exact_rt_t0,
    get_domain_mu,
    get_domain_t,
    # sampler_interval,
    nnxspace,
    nnxtspace,
    nnxvspace,
    pde_BimaterialElectrostatic,
    pde_HeatEquation1D_StrongForm,
    pde_Laplacian2DDirichlet_StrongForm,
)


def test_compute_derivative_from_str_dict():
    nb_comp = 1
    nb_params = 1
    has_time = True
    domain_x = domain_x_square()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)
    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    t, x, mu = space.integrator.sample(10)
    t.x.requires_grad_()
    x.x.requires_grad_()
    w = space.evaluate(t, x, mu)

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
        "time_variable": ["t"],
    }

    derdict = {"u": w.w}
    _compute_derivative_from_str_dict(space, [t, x], "ut", derdict, symb_dict)
    assert "ut" in derdict
    assert isinstance(derdict["ut"], torch.Tensor)
    assert derdict["ut"].shape == w.w.shape

    _compute_derivative_from_str_dict(space, [t, x], "utx", derdict, symb_dict)
    assert "utx" in derdict
    assert isinstance(derdict["utx"], torch.Tensor)
    assert derdict["utx"].shape == w.w.shape

    derdict = {"u": w.w}
    with pytest.raises(ValueError, match="time-discrete scheme"):
        _compute_derivative_from_str_dict(
            space, [t, x], "ut", derdict, symb_dict, time_discrete=True
        )

    has_time = False
    domain_x = domain_x_interval()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)
    # sampler = sampler_interval(domain_t, domain_x, domain_mu)
    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    x, mu = space.integrator.sample(10)
    x.x.requires_grad_()
    w = space.evaluate(x, mu)

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x"],
    }

    derdict = {"u": w.w}
    _compute_derivative_from_str_dict(space, [x], "ux", derdict, symb_dict)
    assert "ux" in derdict
    assert isinstance(derdict["ux"], torch.Tensor)
    assert derdict["ux"].shape == w.w.shape

    _compute_derivative_from_str_dict(space, [x], "uxx", derdict, symb_dict)
    assert "uxx" in derdict
    assert isinstance(derdict["uxx"], torch.Tensor)
    assert derdict["uxx"].shape == w.w.shape

    domain_x = domain_x_square()
    domain_v = domain_v_circle()
    domain_mu = get_domain_mu(nb_params)
    space = nnxvspace(nb_comp, domain_x, domain_v, domain_mu)

    x, v, mu = space.integrator.sample(10)
    x.x.requires_grad_()
    v.x.requires_grad_()
    w = space.evaluate(x, v, mu)

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
        "phase_variables": ["v1", "v2"],
    }

    derdict = {"u": w.w}
    _compute_derivative_from_str_dict(space, [x, v], "ux", derdict, symb_dict)
    assert "ux" in derdict
    assert isinstance(derdict["ux"], torch.Tensor)
    assert derdict["ux"].shape == w.w.shape

    _compute_derivative_from_str_dict(space, [x, v], "uv1", derdict, symb_dict)
    assert "uv1" in derdict
    assert isinstance(derdict["uv1"], torch.Tensor)
    assert derdict["uv1"].shape == w.w.shape

    _compute_derivative_from_str_dict(space, [x, v], "uxv1", derdict, symb_dict)
    assert "uxv1" in derdict
    assert isinstance(derdict["uxv1"], torch.Tensor)
    assert derdict["uxv1"].shape == w.w.shape

    symb_dict = {
        "components": ["u"],
        "time_variable": ["t"],
        "space_variables": ["x", "y"],
        "phase_variables": ["v1", "v2"],
    }
    derdict = {"u": w.w}
    with pytest.raises(AssertionError):
        _compute_derivative_from_str_dict(space, [x, v], "uv1", derdict, symb_dict)

    domain_x = domain_x_square()
    domain_v = domain_v_interval()
    domain_mu = get_domain_mu(nb_params)
    space = nnxvspace(nb_comp, domain_x, domain_v, domain_mu)

    x, v, mu = space.integrator.sample(10)
    x.x.requires_grad_()
    v.x.requires_grad_()
    w = space.evaluate(x, v, mu)

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
        "phase_variables": ["v"],
    }
    derdict = {"u": w.w}
    _compute_derivative_from_str_dict(space, [x, v], "uv", derdict, symb_dict)
    assert "uv" in derdict
    assert isinstance(derdict["uv"], torch.Tensor)
    assert derdict["uv"].shape == w.w.shape


def test_compute_derivatives_from_list_of_str():
    nb_comp = 1
    nb_params = 1
    has_time = True
    domain_x = domain_x_square()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)
    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    t, x, mu = space.integrator.sample(10)
    t.x.requires_grad_()
    x.x.requires_grad_()
    w = space.evaluate(t, x, mu)

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
        "time_variable": ["t"],
    }

    derstrs = ["ut", "utx", "uxy"]
    derdict = _compute_derivatives_from_list_of_str(
        space,
        [w.w],
        [
            t,
            x,
        ],
        derstrs,
        symb_dict,
    )
    for key in derstrs:
        assert key in derdict
        assert isinstance(derdict[key], torch.Tensor)
        assert derdict[key].shape == w.w.shape

    for key in derdict:
        assert key in derstrs

    domain_x = domain_x_square()
    domain_v = domain_v_circle()
    domain_mu = get_domain_mu(nb_params)
    space = nnxvspace(nb_comp, domain_x, domain_v, domain_mu)

    x, v, mu = space.integrator.sample(10)
    x.x.requires_grad_()
    v.x.requires_grad_()
    w = space.evaluate(x, v, mu)

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
        "phase_variables": ["v1", "v2"],
    }

    derstrs = ["ux", "uxv1", "uv2y"]
    derdict = _compute_derivatives_from_list_of_str(
        space,
        [w.w],
        [x, v],
        derstrs,
        symb_dict,
    )
    for key in derstrs:
        assert key in derdict
        assert isinstance(derdict[key], torch.Tensor)
        assert derdict[key].shape == w.w.shape

    for key in derdict:
        assert key in derstrs


def test_eval_on_npTensors():
    # nb_comp = 1
    nb_params = 1

    domain_x, domain_mu, exact_sol, pde = pde_Laplacian2DDirichlet_StrongForm(nb_params)

    x, mu = pde.space.integrator.sample(10)
    x = x.x.detach().cpu().numpy()
    mu = mu.x.detach().cpu().numpy()
    t = np.zeros((10, 0))
    v = np.zeros((10, 0))

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
    }

    derstrs = ["ux", "uxy"]
    kwargs = {
        "residual": pde,
        "solution": exact_sol,
        "error": exact_sol,
        "derivatives": derstrs,
    }

    evals = eval_on_np_tensors(pde.space, t, x, v, mu, symb_dict, **kwargs)

    assert "approximation" in evals
    assert isinstance(evals["approximation"], np.ndarray)
    assert evals["approximation"].shape == (x.shape[0],)
    for key in kwargs:
        if key == "derivatives":
            for keyd in derstrs:
                assert keyd in evals
                assert isinstance(evals[keyd], np.ndarray)
                assert evals[keyd].squeeze().shape == (x.shape[0],)
        else:
            assert key in evals
            assert isinstance(evals[key], np.ndarray)
            assert evals[key].squeeze().shape == (x.shape[0],)

    nb_params = 0

    domain_t, domain_x, domain_mu, exact_sol, pde = pde_HeatEquation1D_StrongForm()

    t, x, mu = pde.space.integrator.sample(10)
    x = x.x.detach().cpu().numpy()
    t = t.x.detach().cpu().numpy()
    mu = mu.x.detach().cpu().numpy()
    v = np.zeros((10, 0))

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x"],
        "time_variable": ["t"],
    }

    derstrs = ["ut", "utx"]
    kwargs = {
        "residual": pde,
        "solution": exact_sol,
        "error": exact_sol,
        "derivatives": derstrs,
    }

    evals = eval_on_np_tensors(pde.space, t, x, v, mu, symb_dict, **kwargs)

    assert "approximation" in evals
    assert isinstance(evals["approximation"], np.ndarray)
    assert evals["approximation"].shape == (x.shape[0],)
    for key in kwargs:
        if key == "derivatives":
            for keyd in derstrs:
                assert keyd in evals
                assert isinstance(evals[keyd], np.ndarray)
                assert evals[keyd].squeeze().shape == (x.shape[0],)
        else:
            assert key in evals
            assert isinstance(evals[key], np.ndarray)
            assert evals[key].squeeze().shape == (x.shape[0],)

    domain_x = domain_x_square()
    domain_v = domain_v_circle()
    domain_mu = get_domain_mu(nb_params)
    space = nnxvspace(1, domain_x, domain_v, domain_mu)

    x, v, mu = space.integrator.sample(10)
    x = x.x.detach().cpu().numpy()
    v = v.x.detach().cpu().numpy()
    mu = mu.x.detach().cpu().numpy()
    t = np.zeros((10, 0))

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
        "phase_variables": ["v1", "v2"],
    }
    derstrs = ["ux", "uxv1", "uv2y"]

    kwargs = {
        "solution": exact_rt_t0,
        "error": exact_rt_t0,
        "derivatives": derstrs,
    }

    evals = eval_on_np_tensors(space, t, x, v, mu, symb_dict, **kwargs)

    kwargs = {
        "residual": pde,
        "time_discrete": True,
    }

    with pytest.raises(ValueError):
        evals = eval_on_np_tensors(space, t, x, v, mu, symb_dict, **kwargs)

    domain_x, domain_mu, pde = pde_BimaterialElectrostatic()

    N_COLLOC = 237
    x, mu = pde.space.integrator.sample(N_COLLOC)
    labels = x.labels.detach().cpu().numpy()
    # print("labels: ", labels)
    x = x.x.detach().cpu().numpy()
    mu = mu.x.detach().cpu().numpy()
    t = np.zeros((N_COLLOC, 0))
    v = np.zeros((N_COLLOC, 0))

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
    }

    derstrs = ["ux", "uyx"]
    kwargs = {
        "residual": pde,
        "derivatives": derstrs,
        "labelsx": labels,
    }

    evals = eval_on_np_tensors(
        pde.space, t, x, v, mu, symb_dict, component={0: 0, 1: 1}, **kwargs
    )

    assert "approximation" in evals
    assert isinstance(evals["approximation"], np.ndarray)
    assert evals["approximation"].shape == (x.shape[0],)
    for key in kwargs:
        if key == "derivatives":
            for keyd in derstrs:
                assert keyd in evals
                assert isinstance(evals[keyd], np.ndarray)
                assert evals[keyd].squeeze().shape == (x.shape[0],)
        elif not (key == "labelsx"):
            assert key in evals
            assert isinstance(evals[key], np.ndarray)
            assert evals[key].squeeze().shape == (x.shape[0],)

    # has_time = True
    # domain_x = domain_x_square()
    # domain_mu = get_domain_mu(nb_params)
    # domain_t = get_domain_t(has_time)
    # if not has_time:
    #     space = nnxspace(nb_comp, domain_x, domain_mu)
    # else:
    #     space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)
    #
    # t, x, mu = space.integrator.sample(10)
    # t = t.x.detach().cpu().numpy()
    # x = x.x.detach().cpu().numpy()
    # mu = mu.x.detach().cpu().numpy()
    #
    # symb_dict = {
    #     "components": ["u"],
    #     "space_variables": ["x", "y"],
    #     "time_variable": ["t"],
    # }
    #
    # derstrs = ["ut", "utx", "uxy"]
    # kwargs = {"derivatives":derstrs}
    #
    # evals = eval_on_npTensors( space, t, x, mu, symb_dict, **kwargs )
