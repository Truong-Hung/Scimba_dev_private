from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.neural_operator.physic_no.abstract_deeponet import AbstractDeepONet
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.physical_models.ode.anti_derivative import (
    AntiDerivative1D,
    make_grf_and_antiderivative,
)
from scimba_jax.utils.functional_fields import (
    make_functional_field_class,
)

N_COLLOC = 1000
N_BC_COLLOC = 1


class DeepONetAntiDerivative(AbstractDeepONet):
    def __init__(
        self,
        grid_size: int = 100,
        encoder_size: int = 5,
        encoder_hidden_sizes: list[int] = [40, 40, 40],
        decoder_hidden_sizes: list[int] = [40, 40],
        activation: str = "tanh",
    ):
        self.grid = scimba.xp.linspace(0, 1, grid_size)
        super().__init__(
            in_size=1,
            model_size=1,
            encoder_size=encoder_size,
            encoder_hidden_sizes=encoder_hidden_sizes,
            decoder_hidden_sizes=decoder_hidden_sizes,
            model_type="x",
            activation=activation,
            type_model="scalar",
        )

    def pre_encoder_size(self) -> int:
        return scimba.xp.size(self.grid, 0)

    def pre_encoder(self, physical_model):
        assert physical_model.main_domain is not None
        label = physical_model.main_domain.get_label()
        residual = physical_model.physical_residuals[label]
        jitted_evaluator = scimba.jit(scimba.vmap(lambda x: residual.f_rhs(x)))
        return scimba.lax.stop_gradient(jitted_evaluator(self.grid))


def generate_funcs_pde_batch(key, nb_pde):
    keys = scimba.random.split(key, nb_pde + 1)
    key, subkeys = keys[0], keys[1:]

    fs_Fs = [make_grf_and_antiderivative(subkey) for subkey in subkeys]

    fClass = make_functional_field_class("f")
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_x.set_boundaries_dict({"bc zero": ["bc left"]})
    pdes = [
        AntiDerivative1D(
            main_domain=domain_x,
            f_rhs=fClass(fs_Fs[i][0]),
        )
        for i in range(nb_pde)
    ]

    return key, pdes


class Dataset(BaseDataset):
    name = "anti_derivative"

    parameters = {"B_BS": [[100, 10], [100, 50]]}

    def get_data(self):
        self.B = self.B_BS[0]
        self.batch_size = self.B_BS[1]
        key = scimba.random.key(0)

        domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
        domain_x.set_boundaries_dict(
            {
                "bc zero": ["bc left"],
            }
        )

        x_sampler = TensorizedSampler(
            [DomainSampler(domain_x)], bc=True, model_type="x"
        )

        key, pdes = generate_funcs_pde_batch(key, self.B)

        no = DeepONetAntiDerivative()
        space = PhysicNOApproximationSpace(
            dims={"x": 1},
            list_models=[no],
            model_type="x",
        )

        custom_weights = {"interior": [1.0], "bc zero": [10.0]}

        args_for_init = {}
        args_for_run = {
            "n_colloc": N_COLLOC,
            "n_bc_colloc": N_BC_COLLOC,
            "n_models": self.batch_size,
        }

        return dict(
            model=pdes,
            space=space,
            sampler=x_sampler,
            custom_weights=custom_weights,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )
