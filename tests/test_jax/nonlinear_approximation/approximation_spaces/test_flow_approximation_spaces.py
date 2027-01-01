import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_approximation_spaces import (  # noqa: E501
    DensityFlowInvertibleApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    FlowsApproximationSpace,
    PhaseSpaceFlowApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.affine_ode_layers import (  # noqa: E501
    ConstantFlowLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.coupling_layers import (  # noqa: E501
    CouplingLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleNet,
)
from scimba_jax.ode_approx.symplec_discrete_ode_nets import (
    SymplecticEulerFlowSep,
)


def create_invertible_net(size, conditional_size, key, num_layers=2):
    """Crée un InvertibleNet avec des CouplingLayers."""
    keys = scimba.random.split(key, num_layers)
    layers_list = [
        CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=2,
            ode_layer_type=ConstantFlowLayer,
            hidden_sizes=[3],
            activation="relu",
            key=keys[i],
        )
        for i in range(num_layers)
    ]
    return InvertibleNet(
        size=size,
        conditional_size=conditional_size,
        layers_list=layers_list,
    )


class TestFlowsApproximationSpace:
    """Tests pour FlowsApproximationSpace."""

    @pytest.fixture
    def key(self):
        return scimba.random.key(0)

    def test_init_discrete(self, key):
        """Test initialisation mode discret (sans t)."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=3,
        )

        assert space.dims == {"x": 4, "mu": 2, "t": 0, "v": 0}
        # assert space.params_dim == params_dim
        assert space.rollout == 3
        # assert space.time_dependent is False

    def test_init_default_model_type_is_u_mu(self, key):
        """Test que le model_type par défaut est "u_mu" (état fusionné "u"),
        et non plus l'ancien "x_mu"."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            rollout=3,
        )

        assert space.model_type == "u_mu"
        assert space.state_var == "u"
        assert space.dims == {"u": 4, "mu": 2, "t": 0, "v": 0}

    def test_init_continuous(self, key):
        """Test initialisation mode continu (avec t)."""
        dim = 4
        params_dim = 2
        # En mode continu, t devient un paramètre conditionnel
        net = create_invertible_net(dim, 1 + params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="t_x_mu",
            rollout=5,
        )

        # assert space.time_dependent is True
        assert space.dims["t"] > 0

    def test_rolled_fn_discrete_rollout_1(self, key):
        """Test rollout=1 en mode discret."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=1,
        )

        args = scimba.xp.array(
            [1.0, 2.0, 3.0, 4.0, 0.5, 0.6]
        )  # x (dim=4) + mu (params_dim=2)
        result = space.rolled_fn(space, args)

        # rollout=1 -> juste model(args)
        expected = net(args)
        assert scimba.xp.allclose(result, expected)

    def test_rolled_fn_discrete_rollout_3(self, key):
        """Test rollout=3 en mode discret."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=3,
        )

        args = scimba.xp.array([1.0, 2.0, 3.0, 4.0, 0.5, 0.6])  # x + mu
        mu = args[dim : dim + params_dim]

        # calcul manuel
        result1 = net(args)
        result2 = net(scimba.xp.concatenate([result1, mu], axis=-1))
        result3 = net(scimba.xp.concatenate([result2, mu], axis=-1))

        # rolled_fn returns the full trajectory as a flat vector
        # (rollout * dim,), not just the final state, so a rollout loss can
        # supervise every intermediate step.
        result = space.rolled_fn(space, args)
        expected_traj = scimba.xp.concatenate([result1, result2, result3], axis=-1)
        assert result.shape == (3 * dim,)
        assert scimba.xp.allclose(result, expected_traj)

    def test_rolled_fn_continuous_rollout_2(self, key):
        """Test rollout=2 en mode continu."""
        dim = 4
        params_dim = 2
        # En mode continu, t devient un paramètre conditionnel
        net = create_invertible_net(dim, 1 + params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="t_x_mu",
            rollout=2,
        )

        args = scimba.xp.array([0.1, 1.0, 2.0, 3.0, 4.0, 0.5, 0.6])  # t + x + mu
        t = args[:1]
        mu = args[1 + dim : 1 + dim + params_dim]

        # calcul manuel: inputs pour InvertibleNet = [x, t, mu]
        x = args[1 : 1 + dim]
        inputs1 = scimba.xp.concatenate([x, t, mu], axis=-1)
        result1 = net(inputs1)
        inputs2 = scimba.xp.concatenate([result1, t, mu], axis=-1)
        result2 = net(inputs2)

        # rolled_fn returns the full trajectory as a flat vector
        # (rollout * dim,), not just the final state.
        result = space.rolled_fn(space, args)
        expected_traj = scimba.xp.concatenate([result1, result2], axis=-1)
        assert result.shape == (2 * dim,)
        assert scimba.xp.allclose(result, expected_traj)

    def test_create_variables(self, key):
        """Test create_variables retourne ParamVecFunction."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=2,
        )

        var = space.create_variables()
        assert var is not None
        assert var[0].dims == {"x": 4, "mu": 2, "t": 0, "v": 0}
        # create_variables returns the full trajectory: rollout stacked
        # states of size (dim + params_dim) each.
        assert var[0].size == space.rollout * (dim + params_dim)

    def test_pytree_flatten_unflatten(self, key):
        """Test flatten/unflatten pour JAX pytree."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=3,
        )

        children, aux_data = space.tree_flatten()
        restored = FlowsApproximationSpace.tree_unflatten(aux_data, children)

        assert restored.dims == space.dims
        assert restored.rollout == space.rollout

    def test_jax_tree_map(self, key):
        """Test compatibilité avec scimba.tree_util.tree_map."""
        dim = 4
        params_dim = 0
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=1,
        )

        scaled_space = scimba.tree_util.tree_map(
            lambda x: x * 0.9 if isinstance(x, scimba.xp.ndarray) else x, space
        )

        assert isinstance(scaled_space, FlowsApproximationSpace)

    def test_ravel_pytree(self, key):
        """Test compatibilité avec scimba.ravel."""
        dim = 4
        params_dim = 0
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=1,
        )

        params, unravel = scimba.ravel(space)
        params_scaled = params * 0.9
        new_space = unravel(params_scaled)

        assert isinstance(new_space, FlowsApproximationSpace)

    def test_gradient_rollout_1(self, key):
        """Test calcul du gradient avec rollout=1."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=1,
        )

        args = scimba.xp.array([1.0, 2.0, 3.0, 4.0, 0.5, 0.6])  # x + mu

        # Fonction loss simple
        def loss_fn(model):
            result = space.rolled_fn(model, args)
            return scimba.xp.sum(result**2)

        # Calcul du gradient
        grad_fn = scimba.grad(loss_fn)
        grads = grad_fn(space)

        # Vérifier que les gradients existent et ont la bonne forme
        assert grads is not None
        grad_leaves = scimba.tree_util.tree_leaves(grads)
        model_leaves = scimba.tree_util.tree_leaves(net)
        assert len(grad_leaves) == len(model_leaves)
        for g, m in zip(grad_leaves, model_leaves):
            if isinstance(m, scimba.xp.ndarray):
                assert g.shape == m.shape
                assert not scimba.xp.any(scimba.xp.isnan(g))

    def test_gradient_rollout_3(self, key):
        """Test calcul du gradient avec rollout=3."""
        dim = 4
        params_dim = 2
        net = create_invertible_net(dim, params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="x_mu",
            rollout=3,
        )

        args = scimba.xp.array([1.0, 2.0, 3.0, 4.0, 0.5, 0.6])  # x + mu

        # Fonction loss simple
        def loss_fn(model):
            result = space.rolled_fn(model, args)
            return scimba.xp.sum(result**2)

        # Calcul du gradient
        grad_fn = scimba.grad(loss_fn)
        grads = grad_fn(space)

        # Vérifier que les gradients existent et ont la bonne forme
        assert grads is not None
        grad_leaves = scimba.tree_util.tree_leaves(grads)
        model_leaves = scimba.tree_util.tree_leaves(net)
        assert len(grad_leaves) == len(model_leaves)
        for g, m in zip(grad_leaves, model_leaves):
            if isinstance(m, scimba.xp.ndarray):
                assert g.shape == m.shape
                assert not scimba.xp.any(scimba.xp.isnan(g))

    def test_gradient_continuous_rollout_2(self, key):
        """Test calcul du gradient en mode continu avec rollout=2."""
        dim = 4
        params_dim = 2
        # En mode continu, t devient un paramètre conditionnel
        net = create_invertible_net(dim, 1 + params_dim, key)

        space = FlowsApproximationSpace(
            state_dim=dim,
            params_dim=params_dim,
            model=net,
            model_type="t_x_mu",
            rollout=2,
        )

        args = scimba.xp.array([0.1, 1.0, 2.0, 3.0, 4.0, 0.5, 0.6])  # t + x + mu

        # Fonction loss simple
        def loss_fn(model):
            result = space.rolled_fn(model, args)
            return scimba.xp.sum(result**2)

        # Calcul du gradient
        grad_fn = scimba.grad(loss_fn)
        grads = grad_fn(space)

        # Vérifier que les gradients existent
        assert grads is not None
        grad_leaves = scimba.tree_util.tree_leaves(grads)
        for g in grad_leaves:
            if isinstance(g, scimba.xp.ndarray):
                assert not scimba.xp.any(scimba.xp.isnan(g))


def _make_symplectic_euler_model(dt=0.1, pos_var="q", vel_var="p"):
    def potentials(q, p, mu):
        return scimba.xp.array([0.5 * p[0] ** 2, 0.5 * q[0] ** 2])

    return SymplecticEulerFlowSep(
        dim=2,
        potentials_net=potentials,
        dt=dt,
        params_dim=1,
        pos_var=pos_var,
        vel_var=vel_var,
    )


class TestPhaseSpaceFlowApproximationSpace:
    """Tests pour PhaseSpaceFlowApproximationSpace."""

    def test_init_default_model_type_is_q_p_mu(self):
        """Test que le model_type par défaut est "q_p_mu" (position "q",
        moment "p"), et non plus l'ancien "x_v_mu"."""
        space = PhaseSpaceFlowApproximationSpace(
            state_dim=1,
            params_dim=1,
            model=_make_symplectic_euler_model(),
        )

        assert space.model_type == "q_p_mu"
        assert space.pos_var == "q"
        assert space.vel_var == "p"
        assert space.dims == {"q": 1, "p": 1, "mu": 1, "t": 0}

    def test_init_explicit_x_v_mu_backward_compatible(self):
        """Test que l'ancienne convention "x_v_mu" reste utilisable
        explicitement."""
        space = PhaseSpaceFlowApproximationSpace(
            state_dim=1,
            params_dim=1,
            model=_make_symplectic_euler_model(pos_var="x", vel_var="v"),
            model_type="x_v_mu",
        )

        assert space.pos_var == "x"
        assert space.vel_var == "v"
        assert space.dims == {"x": 1, "v": 1, "mu": 1, "t": 0}


class TestDensityFlowInvertibleApproximationSpace:
    """Tests pour DensityFlowInvertibleApproximationSpace."""

    @pytest.fixture
    def key(self):
        return scimba.random.key(0)

    def test_init_discrete(self, key):
        """Test initialisation mode discret."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 3)
        models = [create_invertible_net(dim, params_dim, keys[i]) for i in range(3)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_mu",
        )

        assert space.dims == {"x": dim, "mu": params_dim, "t": 0, "v": 0}
        assert len(space.models) == 3
        assert space.idx_current_flow == 0

    def test_init_continuous(self, key):
        """Test initialisation mode continu."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 2)
        models = [create_invertible_net(dim, 1 + params_dim, keys[i]) for i in range(2)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="t_x_mu",
        )

        assert space.dims["t"] > 0
        assert space.compute_flow_forward == space.compute_flow_continuous

    def test_compute_flow_discrete(self, key):
        """Test compute_flow en mode discret."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 2)
        models = [create_invertible_net(dim, params_dim, keys[i]) for i in range(2)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_mu",
        )
        space.idx_current_flow = 1  # Utiliser les 2 premiers flows

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        mu = scimba.xp.array([0.5, 0.6])
        args = scimba.xp.concatenate([x, mu], axis=-1)

        result = space.compute_flow_forward(space, args)

        assert result.shape == (dim,)
        assert not scimba.xp.any(scimba.xp.isnan(result))

    def test_compute_flow_backward_discrete(self, key):
        """Test compute_flow_backward en mode discret."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 2)
        models = [create_invertible_net(dim, params_dim, keys[i]) for i in range(2)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_mu",
        )
        space.idx_current_flow = 1

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        mu = scimba.xp.array([0.5, 0.6])
        args = scimba.xp.concatenate([x, mu], axis=-1)

        # Forward puis backward doit donner x
        y = space.compute_flow_forward(space, args)
        args_backward = scimba.xp.concatenate([y, mu], axis=-1)
        x_reconstructed = space.compute_flow_backward(space, args_backward)

        assert x_reconstructed.shape == (dim,)
        assert scimba.xp.allclose(x_reconstructed, x, atol=1e-5)

    def test_abs_det_jacobian_discrete(self, key):
        """Test abs_det_jacobian en mode discret."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 2)
        models = [create_invertible_net(dim, params_dim, keys[i]) for i in range(2)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_mu",
        )
        space.idx_current_flow = 1

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        mu = scimba.xp.array([0.5, 0.6])
        args = scimba.xp.concatenate([x, mu], axis=-1)

        det = space.abs_det_compose_jacobian(space, args)

        assert det.shape == ()
        assert det > 0
        assert not scimba.xp.isnan(det)

    def test_compute_density(self, key):
        """Test compute_density."""
        dim = 4
        params_dim = 2
        time_and_params_dim = params_dim + 1
        nb_models = 2

        keys = scimba.random.split(key, nb_models)
        models = [
            create_invertible_net(dim, time_and_params_dim, keys[i])
            for i in range(nb_models)
        ]

        # Densité initiale gaussienne
        def initial_density(x):
            return scimba.xp.exp(-0.5 * scimba.xp.sum(x**2))

        Tf = 1
        Deltat = Tf / nb_models
        time_intervals = [(Deltat * i, Deltat * (i + 1)) for i in range(nb_models)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_t_mu",
            initial_density=initial_density,
            time_intervals=time_intervals,
        )
        space.idx_current_flow = 1

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        t = scimba.xp.array([0.5])
        mu = scimba.xp.array([0.5, 0.6])
        args = scimba.xp.concatenate([x, t, mu], axis=-1)

        density = space.compute_density(space, args)

        assert density.shape == ()
        assert density > 0
        assert not scimba.xp.isnan(density)

    def test_create_variables_returns_tuple(self, key):
        """Test que create_variables retourne (forward, backward, density)."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 2)
        models = [create_invertible_net(dim, params_dim, keys[i]) for i in range(2)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_mu",
        )

        result = space.create_variables()

        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_pytree_flatten_unflatten(self, key):
        """Test flatten/unflatten pytree."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 2)
        models = [create_invertible_net(dim, params_dim, keys[i]) for i in range(2)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_mu",
        )
        space.idx_current_flow = 1

        # Flatten puis unflatten
        children, aux_data = space.tree_flatten()
        space_restored = DensityFlowInvertibleApproximationSpace.tree_unflatten(
            aux_data, children
        )

        assert space_restored.dims == space.dims
        assert space_restored.idx_current_flow == space.idx_current_flow

    def test_continuous_flow(self, key):
        """Test flow en mode continu."""
        dim = 4
        params_dim = 2
        keys = scimba.random.split(key, 2)
        models = [create_invertible_net(dim, 1 + params_dim, keys[i]) for i in range(2)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_t_mu",
        )
        space.idx_current_flow = 1

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        t = scimba.xp.array([0.5])
        mu = scimba.xp.array([0.5, 0.6])

        # Forward puis backward
        y = space.compute_flow_forward(space, x, t, mu)
        x_reconstructed = space.compute_flow_backward(space, y, t, mu)

        assert x_reconstructed.shape == (dim,)
        assert scimba.xp.allclose(x_reconstructed, x, atol=1e-5)

    def test_gradient_through_density(self, key):
        """Test que les gradients passent à travers compute_density."""
        dim = 4
        params_dim = 2
        time_and_params_dim = params_dim + 1
        nb_models = 2

        keys = scimba.random.split(key, nb_models)
        models = [
            create_invertible_net(dim, time_and_params_dim, keys[i])
            for i in range(nb_models)
        ]

        def initial_density(x):
            return scimba.xp.exp(-0.5 * scimba.xp.sum(x**2))

        Tf = 1
        Deltat = Tf / nb_models
        time_intervals = [(Deltat * i, Deltat * (i + 1)) for i in range(nb_models)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_t_mu",
            initial_density=initial_density,
            time_intervals=time_intervals,
        )
        space.idx_current_flow = 1

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        t = scimba.xp.array([0.5])
        mu = scimba.xp.array([0.5, 0.6])

        # Vérifier que le gradient par rapport aux models existe
        def loss_fn(space):
            return space.compute_density(space, x, t, mu)

        grads = scimba.grad(loss_fn)(space)

        assert grads is not None
        assert len(grads.models) == 2  # 2 modèles

    def test_var_density_gradient_wrt_x_and_params(self, key):
        """Test gradient de var_density par rapport à x et aux paramètres."""
        dim = 4
        params_dim = 2
        time_and_params_dim = params_dim + 1
        nb_models = 2

        keys = scimba.random.split(key, nb_models)
        models = [
            create_invertible_net(dim, time_and_params_dim, keys[i])
            for i in range(nb_models)
        ]

        def initial_density(x):
            return scimba.xp.exp(-0.5 * scimba.xp.sum(x**2))

        Tf = 1
        Deltat = Tf / nb_models
        time_intervals = [(Deltat * i, Deltat * (i + 1)) for i in range(nb_models)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_t_mu",
            initial_density=initial_density,
            time_intervals=time_intervals,
        )
        space.idx_current_flow = 1

        _, _, var_density = space.create_variables()

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        t = scimba.xp.array([0.5])
        mu = scimba.xp.array([0.5, 0.6])

        # 1. Gradient par rapport à x (args concaténés comme pour x_mu, x_v_mu, etc.)
        def density_wrt_x(x):
            return var_density(space, x, t, mu)

        grad_x = scimba.grad(density_wrt_x)(x)

        assert grad_x.shape == x.shape
        assert not scimba.xp.any(scimba.xp.isnan(grad_x))

        # 2. Gradient par rapport aux paramètres du modèle
        def density_wrt_params(space_):
            return var_density(space_, x, t, mu)

        grad_params = scimba.grad(density_wrt_params)(space)

        assert grad_params is not None
        assert len(grad_params.models) == 2  # 2 modèles
        # Vérifier que les gradients ne sont pas NaN
        for g in grad_params.models:
            leaves = scimba.tree_util.tree_leaves(g)
            for leaf in leaves:
                if isinstance(leaf, scimba.xp.ndarray):
                    assert not scimba.xp.any(scimba.xp.isnan(leaf))

    def test_var_density_second_derivative_dx_dtheta(self, key):
        dim = 4
        params_dim = 2
        time_and_params_dim = params_dim + 1
        nb_models = 2

        keys = scimba.random.split(key, nb_models)
        models = [
            create_invertible_net(dim, time_and_params_dim, keys[i])
            for i in range(nb_models)
        ]

        def initial_density(x):
            return scimba.xp.exp(-0.5 * scimba.xp.sum(x**2))

        Tf = 1
        Deltat = Tf / nb_models
        time_intervals = [(Deltat * i, Deltat * (i + 1)) for i in range(nb_models)]

        space = DensityFlowInvertibleApproximationSpace(
            dim=dim,
            params_dim=params_dim,
            models=models,
            model_type="x_t_mu",
            initial_density=initial_density,
            time_intervals=time_intervals,
        )
        space.idx_current_flow = 1

        _, _, var_density = space.create_variables()

        x = scimba.xp.array([1.0, 2.0, 3.0, 4.0])
        t = scimba.xp.array([0.5])
        mu = scimba.xp.array([0.5, 0.6])

        # Dérivée de (d density / d x) par rapport à theta
        # D'abord on définit la fonction qui donne le gradient par rapport à x
        # args concaténés comme pour x_mu, x_v_mu, etc.
        def grad_density_wrt_x(space, x_):
            def density_fn(x__):
                return var_density(space, x__, t, mu)

            return scimba.grad(density_fn)(x_)

        # Puis on dérive cette fonction par rapport aux paramètres theta
        def loss_fn(space):
            grad_x = grad_density_wrt_x(space, x)
            return scimba.xp.sum(grad_x)  # On somme pour avoir un scalaire

        grad_theta_of_grad_x = scimba.grad(loss_fn)(space)

        assert grad_theta_of_grad_x is not None
        assert len(grad_theta_of_grad_x.models) == 2  # 2 modèles
        # Vérifier que les gradients ne sont pas NaN
        for g in grad_theta_of_grad_x.models:
            leaves = scimba.tree_util.tree_leaves(g)
            for leaf in leaves:
                if isinstance(leaf, scimba.xp.ndarray):
                    assert not scimba.xp.any(scimba.xp.isnan(leaf))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
