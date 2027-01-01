import pytest

from scimba_jax.utils.model_type import (
    check_model_type,
    get_var_dict,
    get_vmap_axes,
    get_vmap_axes_rhs,
    model_type_with_local_size,
    model_type_with_normals,
    model_type_without_time,
    state_vars,
)


def test_check_model_type():
    # Reserved symbols (t, n, h, mu, dofsl...) keep their special semantics, but
    # any other snake_case component is now a free-form plain variable name
    # (e.g. for an ODE's own state-space convention: "u", "p", "q", ...) --
    # not restricted to the historical x/v vocabulary.
    with pytest.raises(ValueError):
        check_model_type("x-mu")  # invalid character

    with pytest.raises(ValueError):
        check_model_type("x__mu")  # empty component

    with pytest.raises(ValueError):
        check_model_type("x_x")  # duplicate variable name

    with pytest.raises(ValueError):
        check_model_type("2x_mu")  # must start with a letter

    with pytest.raises(ValueError):
        check_model_type("x\n_mu")  # a trailing newline is a character too

    check_model_type("")
    check_model_type("x")
    check_model_type("t")
    check_model_type("y")
    check_model_type("y_t_x")
    check_model_type("x_mu")
    check_model_type("t_mu")
    check_model_type("t_x")
    check_model_type("t_x_mu")
    check_model_type("x_v")
    check_model_type("x_v_mu")
    check_model_type("t_x_v")
    check_model_type("t_x_v_mu")
    check_model_type("u_mu")
    check_model_type("p_q_mu")
    check_model_type("t_p_q_mu")


def test_get_var_dict():
    res = get_var_dict("t_x_mu", shift=1)

    assert res == {"t": 1, "x": 2, "mu": 3}

    res = get_var_dict("t_x_mu")

    assert res == {"t": 0, "x": 1, "mu": 2}

    res = get_var_dict("t")
    assert res == {"t": 0}

    res = get_var_dict("")
    assert res == {}


@pytest.mark.parametrize(
    "func, cases",
    [
        (
            model_type_with_normals,
            # symbols, not substrings
            {
                "t": "t",
                "x": "x_n",
                "t_x_n_mu": "t_x_n_mu",
                "t_x_mu": "t_x_n_mu",
                "x_n": "x_n",
                "xi_mu": "xi_mu",
            },
        ),
        (
            model_type_without_time,
            {
                "t": "",
                "x_mu": "x_mu",
                "t_x_mu": "x_mu",
                "x_mu_t": "x_mu",
                "theta_mu": "theta_mu",
                "beta_mu": "beta_mu",
            },
        ),
        (
            model_type_with_local_size,
            {
                "x_h_mu": "x_h_mu",
                "x_n_h_mu": "x_n_h_mu",
                "x_mu": "x_h_mu",
                "x_n_mu": "x_n_h_mu",
                "x_n_h": "x_n_h",
                "xi_mu": "xi_mu",
            },
        ),
        (
            get_vmap_axes,
            {
                "": (None,),
                "x": (None, 0),
                "x_mu": (None, 0, 0),
                "x_mu_dofsl": (None, 0, 0, None),
            },
        ),
        (get_vmap_axes_rhs, {"": (), "x": (0,), "x_mu": (0, 0), "x_mu_dofsl": (0, 0)}),
    ],
    ids=lambda v: getattr(v, "__name__", ""),
)
def test_model_type_transforms(func, cases):
    for model_type, expected in cases.items():
        assert func(model_type) == expected, model_type
    if func is model_type_with_normals:
        assert func("q_p_mu", domain_var="q") == "q_n_p_mu"
    if func is model_type_with_local_size:
        assert state_vars("x_n_h_mu") == ["x"]  # the local size is no state variable
