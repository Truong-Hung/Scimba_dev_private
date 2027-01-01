import matplotlib.pyplot as plt
import numpy as np
import pytest

from scimba_torch.plots.plots_nd import (
    _is_sequence_abstract_approx_space,
    # _is_sequence_of_one_or_n_derivatives,
    # _is_sequence_of_one_or_n_none_or_surfacic_or_volumetric_domain,
    # _is_sequence_of_one_or_n_volumetric_domain_or_cuboid,
    # _process_velocity_domain_s,
    # _process_velocity_values_s,
    plot_abstract_approx_space,
    plot_abstract_approx_spaces,
)
from test_torch.plots.common import (
    domain_x_cube,
    domain_x_cuboid1D,
    domain_x_cuboid2D,
    domain_x_interval,
    domain_x_square,
    get_domain_mu,
    get_domain_t,
    get_domain_v,
    nnxspace,
    nnxtspace,
    nnxvspace,
)


def test_plot_AbstractApproxSpace_errors():
    nb_comp = 1
    nb_params = 1
    n_visu = 64
    has_time = True

    domain_x = domain_x_interval()
    domain_x_c = domain_x_cuboid1D()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)

    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    # sol_func = get_func_t_x_mu_1d_test(has_time, nb_params)
    # proj = NaturalGradientProjector(space, sol_func)

    with pytest.raises(ValueError, match="first argument"):
        plot_abstract_approx_space(1.0, domain_x, domain_mu, n_visu=n_visu)

    with pytest.raises(ValueError, match="second argument"):
        plot_abstract_approx_space(space, 1.0, domain_mu, n_visu=n_visu)

    with pytest.raises(
        ValueError,
        match="third argument",
    ):
        plot_abstract_approx_space(space, domain_x, 1.0, n_visu=n_visu)

    with pytest.raises(ValueError, match="fourth argument"):
        plot_abstract_approx_space(space, domain_x, domain_mu, 1.0, n_visu=n_visu)

    plot_abstract_approx_space(space, domain_x, domain_mu, domain_t, n_visu=n_visu)
    plt.close()
    plot_abstract_approx_space(space, domain_x_c, domain_mu, domain_t, n_visu=n_visu)
    plt.close()

    with pytest.raises(ValueError, match="argument parameters_values must be"):
        plot_abstract_approx_space(
            space,
            domain_x,
            domain_mu,
            domain_t,
            parameters_values="test",
            n_visu=n_visu,
        )

    with pytest.raises(KeyError, match="parameters_value is deprecated;"):
        plot_abstract_approx_space(
            space,
            domain_x,
            domain_mu,
            domain_t,
            parameters_value="random",
            n_visu=n_visu,
        )

    plot_abstract_approx_space(
        space, domain_x, domain_mu, domain_t, parameters_values="random", n_visu=n_visu
    )
    plt.close()

    with pytest.raises(ValueError, match="argument time_values must be"):
        plot_abstract_approx_space(
            space, domain_x, domain_mu, domain_t, time_values="test", n_visu=n_visu
        )

    plot_abstract_approx_space(
        space,
        domain_x,
        domain_mu,
        domain_t,
        time_values=["initial", "final"],
        n_visu=n_visu,
    )
    plt.close()

    plot_abstract_approx_space(
        space,
        domain_x,
        domain_mu,
        domain_t,
        parameters_values=[[1.0], [1.5]],
        n_visu=n_visu,
    )
    plt.close()
    plot_abstract_approx_space(
        space, domain_x, domain_mu, domain_t, time_values=[0.0, 1.0], n_visu=n_visu
    )
    plt.close()

    with pytest.raises(
        ValueError,
        match="plotting one space with several",
    ):
        plot_abstract_approx_space(
            space,
            domain_x,
            domain_mu,
            domain_t,
            parameters_values=[[1.0], [1.5]],
            time_values=[0.0, 1.0],
            n_visu=n_visu,
        )

    domain_x = domain_x_square()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)

    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    plot_abstract_approx_space(
        space, domain_x, domain_mu, domain_t, title="test", n_visu=n_visu
    )
    plt.close()

    plot_abstract_approx_space(
        space,
        domain_x,
        domain_mu,
        domain_t,
        cuts=([0.0, 0.2], [0.0, 1.0]),
        n_visu=n_visu,
    )
    plt.close()

    domain_v = get_domain_v(2)
    space = nnxvspace(nb_comp, domain_x, domain_v, domain_mu)

    with pytest.raises(ValueError, match="fifth argument"):
        plot_abstract_approx_space(
            space, domain_x, domain_mu, velocity_domain=1.0, n_visu=n_visu
        )

    plot_abstract_approx_space(
        space, domain_x, domain_mu, velocity_domain=domain_v, n_visu=n_visu
    )
    plt.close()

    with pytest.raises(ValueError, match="velocity value"):
        plot_abstract_approx_space(
            space,
            domain_x,
            domain_mu,
            velocity_domain=domain_v,
            velocity_values="a",
            n_visu=n_visu,
        )

    plot_abstract_approx_space(
        space,
        domain_x,
        domain_mu,
        velocity_domain=domain_v,
        velocity_values=[0.0, np.pi],
        n_visu=n_visu,
    )
    plt.close()

    domain_x = domain_x_cube()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)

    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    with pytest.raises(NotImplementedError, match="Only 1d and 2d are supported"):
        plot_abstract_approx_space(space, domain_x, domain_mu, domain_t, n_visu=n_visu)


def test__is_Sequence_AbstractApproxSpace():
    nb_comp = 1
    nb_params = 1

    domain_x = domain_x_interval()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(True)

    space1 = nnxspace(nb_comp, domain_x, domain_mu)
    space2 = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    assert not _is_sequence_abstract_approx_space(1.0)
    assert not _is_sequence_abstract_approx_space(space1)
    assert not _is_sequence_abstract_approx_space((1.0,))
    assert _is_sequence_abstract_approx_space((space1,))
    assert _is_sequence_abstract_approx_space((space1, space2))


def test_plot_AbstractApproxSpaces_errors():
    nb_comp = 1
    nb_params = 1
    has_time = True

    domain_x_1 = domain_x_interval()
    domain_x_2 = domain_x_square()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)

    if not has_time:
        space_1 = nnxspace(nb_comp, domain_x_1, domain_mu)
        space_2 = nnxspace(nb_comp, domain_x_2, domain_mu)
    else:
        space_1 = nnxtspace(nb_comp, domain_t, domain_x_1, domain_mu)
        space_2 = nnxtspace(nb_comp, domain_t, domain_x_2, domain_mu)

    # sol_func = get_func_t_x_mu_1d_test(has_time, nb_params)
    # proj = NaturalGradientProjector(space, sol_func)

    kwargs = {"n_visu": 32}

    with pytest.raises(
        ValueError,
        match="first argument must be a AbstractApproxSpace or a "
        "Sequence of AbstractApproxSpaces",
    ):
        plot_abstract_approx_spaces(1.0, domain_x_1, domain_mu, domain_t, **kwargs)

    with pytest.raises(
        ValueError,
        match="second argument must be a VolumetricDomain, a Cuboid or a Sequence of",
    ):
        plot_abstract_approx_spaces(
            space_1,
            (
                domain_x_1,
                domain_x_2,
            ),
            domain_mu,
            domain_t,
            **kwargs,
        )

    with pytest.raises(
        ValueError, match="third argument must be a parameters domain or"
    ):
        plot_abstract_approx_spaces(space_1, domain_x_1, 1.0, domain_t, **kwargs)

    with pytest.raises(ValueError, match="fourth argument must be a time domain or"):
        plot_abstract_approx_spaces(space_1, domain_x_1, domain_mu, 1.0, **kwargs)

    plot_abstract_approx_spaces(space_1, domain_x_1, domain_mu, domain_t, **kwargs)
    plt.close()

    plot_abstract_approx_spaces(
        space_1, domain_x_1, domain_mu, domain_t, parameters_values=("mean",), **kwargs
    )
    plt.close()

    plot_abstract_approx_spaces(
        space_1, domain_x_1, domain_mu, domain_t, time_values=("final",), **kwargs
    )
    plt.close()

    with pytest.raises(KeyError, match="parameters_value is deprecated;"):
        plot_abstract_approx_spaces(
            space_1, domain_x_1, domain_mu, domain_t, parameters_value="mean", **kwargs
        )

    plot_abstract_approx_spaces(
        space_1, domain_x_1, domain_mu, domain_t, derivatives=None, **kwargs
    )
    plt.close()

    with pytest.raises(ValueError, match="derivatives"):
        plot_abstract_approx_spaces(
            space_1, domain_x_1, domain_mu, domain_t, derivatives=1.0, **kwargs
        )

    cuts = [
        ([0.0, 0.0], [-0.5, 0.5]),
        ([0.0, 0.2], [0.0, 1.0]),
    ]

    plot_abstract_approx_spaces(
        space_2, domain_x_2, domain_mu, domain_t, cuts=cuts, **kwargs
    )
    plt.close()

    plot_abstract_approx_spaces(
        space_2, domain_x_2, domain_mu, domain_t, cuts=cuts[0], **kwargs
    )
    plt.close()

    plot_abstract_approx_spaces(
        (
            space_1,
            space_2,
        ),
        (
            domain_x_1,
            domain_x_2,
        ),
        domain_mu,
        domain_t,
        **kwargs,
    )
    plt.close()

    domain_x_3 = domain_x_cuboid2D()

    plot_abstract_approx_spaces(
        (
            space_1,
            space_2,
        ),
        (
            domain_x_1,
            domain_x_3,
        ),
        domain_mu,
        domain_t,
        **kwargs,
    )
    plt.close()

    with pytest.raises(ValueError, match="parameters_values"):
        plot_abstract_approx_spaces(
            (space_1, space_2),
            (domain_x_1, domain_x_2),
            domain_mu,
            domain_t,
            parameters_values="test",
            **kwargs,
        )

    with pytest.raises(ValueError, match="time_values"):
        plot_abstract_approx_spaces(
            (space_1, space_2),
            (domain_x_1, domain_x_2),
            domain_mu,
            domain_t,
            time_values="test",
            **kwargs,
        )

    with pytest.raises(ValueError, match="must be a sequence of"):
        plot_abstract_approx_spaces(
            (space_1, space_2),
            (domain_x_1, domain_x_2),
            domain_mu,
            domain_t,
            loss="test",
            **kwargs,
        )

    with pytest.raises(ValueError, match="must be a sequence of"):
        plot_abstract_approx_spaces(
            (space_1, space_2),
            (domain_x_1, domain_x_2),
            domain_mu,
            domain_t,
            exact=("final", "final", "final"),
            **kwargs,
        )

    with pytest.raises(ValueError, match="argument title must be a str"):
        plot_abstract_approx_spaces(
            (space_1, space_2),
            (domain_x_1, domain_x_2),
            domain_mu,
            domain_t,
            title=1,
            **kwargs,
        )

    with pytest.raises(
        ValueError, match="argument titles must be a Sequence of str or None"
    ):
        plot_abstract_approx_spaces(
            (space_1, space_2),
            (domain_x_1, domain_x_2),
            domain_mu,
            domain_t,
            titles=1,
            **kwargs,
        )

    plot_abstract_approx_spaces(
        (space_1, space_2, space_2),
        (domain_x_1, domain_x_2, domain_x_2),
        domain_mu,
        domain_t,
        title="test",
        titles=(
            None,
            "test1",
        ),
        **kwargs,
    )
    plt.close()

    domain_x = domain_x_cube()
    domain_mu = get_domain_mu(nb_params)
    domain_t = get_domain_t(has_time)

    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    with pytest.raises(NotImplementedError, match="Only 1d and 2d are supported"):
        plot_abstract_approx_spaces(
            (
                space,
                space,
            ),
            domain_x,
            domain_mu,
            domain_t,
        )
