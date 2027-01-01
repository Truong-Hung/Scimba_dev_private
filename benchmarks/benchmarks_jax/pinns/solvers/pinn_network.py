"""PINN solver parameterized by the network architecture as well as the optimizer.

Same training loop as the ``PINN`` solver, but the approximation space is
rebuilt around the chosen architecture instead of being taken as-is from the
dataset.

The objective's contract is unchanged on purpose -- adding an entry to it
would invalidate every benchopt run already recorded against ``PINN``. So the
dataset is not asked for anything: the space it provides is used as a
*template*, from which this solver reads the input/output sizes, the model
type and the pre/post-processings, and around which it swaps the network.
Consequently the architectures are defined here rather than per dataset.

The three are sized to hold close to the same number of parameters: a ResNet
block (an MLP of 2 layers) and a PirateNet block (3 dense layers + U/V gates)
pack more parameters per block than a plain MLP layer, so matching width and
depth alone does not match parameter counts. Measured: 961/955/959 on a
4-in/1-out problem, 942/947/960 on a 2-in/2-out one -- of which the PirateNet
only optimizes 32 fewer, its Fourier frequencies being frozen random features
(``FourierEmbedding`` declares no trainable field).
"""

import numpy as np
from benchopt import BaseSolver
from benchopt.stopping_criterion import NoCriterion

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.pirate_net import PirateNet
from scimba_jax.nonlinear_approximation.networks.resnet_mlp import ResNet
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector

# Dimension the PirateNet embedding lifts every input to (see make_network).
PIRATE_EMBEDDED_SIZE = 12


def make_network(network, in_size, out_size, key):
    """Build one of the compared architectures, at matched parameter count.

    Args:
        network: One of ``"MLP"``, ``"ResNet"``, ``"PirateNet"``.
        in_size: The input dimension.
        out_size: The output dimension.
        key: The random generator state.

    Returns:
        The network.

    Raises:
        ValueError: The network name is unknown.
    """
    if network == "MLP":
        return MLP(
            in_size=in_size,
            out_size=out_size,
            hidden_sizes=[20, 20, 20],
            activation="tanh",
            key=key,
        )
    if network == "ResNet":
        return ResNet(
            in_size=in_size,
            out_size=out_size,
            block_class=MLP,
            block_kwargs={
                "in_size": 9,
                "out_size": 9,
                "hidden_sizes": [9],
                "activation": "tanh",
            },
            n_blocks=5,
            activation="tanh",
            key=key,
        )
    if network == "PirateNet":
        # A small Fourier embedding lifts the input to a dimension comparable
        # to hidden_size, as is standard practice for PirateNet. That embedded
        # dimension is the state width of every block, so it -- not `in_size`
        # -- is what has to be held fixed across datasets: a constant number of
        # features would make the network shrink with the input dimension
        # (measured: 834 parameters on a 2-in problem against 959 on a 4-in
        # one, breaking the matching this whole function exists for).
        n_fourier_features = (PIRATE_EMBEDDED_SIZE - in_size) // 2
        return PirateNet(
            in_size=in_size,
            out_size=out_size,
            hidden_size=7,
            n_blocks=3,
            activation="tanh",
            embedding="fourier",
            n_fourier_features=n_fourier_features,
            key=key,
        )
    raise ValueError(f"unknown network {network!r}")


def make_space(network, template, key):
    """Rebuild an approximation space around another architecture.

    Args:
        network: One of ``"MLP"``, ``"ResNet"``, ``"PirateNet"``.
        template: The space the dataset provides, read for its sizes,
            model type and pre/post-processings.
        key: The random generator state.

    Returns:
        The approximation space.
    """
    # The default pre-processing concatenates every input, so the network
    # input size is the sum of the declared dimensions ("t" and "mu" are set
    # to 0 by the space constructor when the model type has none).
    in_size = sum(template.dims.values())
    out_size = template.size_models[0]
    nn = make_network(network, in_size, out_size, key)
    return ApproximationSpace(
        dict(template.dims),  # copied: the constructor completes it in place
        [(nn, template.types_models[0], out_size)],
        model_type=template.model_type,
        pre_processing=template.pre_processings[0],
        post_processing=template.post_processings[0],
    )


class Solver(BaseSolver):
    """Train a PINN with a configurable optimizer and network architecture."""

    name = "PINN-net"
    parameters = {
        "optimizer": ["ENG", "Adam"],
        "network": ["MLP", "ResNet", "PirateNet"],
    }
    stopping_criterion = NoCriterion()

    def skip(self, space=None, **objective_dict):
        """Skip datasets whose space is not a single network.

        Args:
            space: The space the dataset provides.
            **objective_dict: The other entries of the objective.

        Returns:
            Whether to skip, and the reason why.
        """
        if space is None or len(space.models) != 1:
            return True, "PINN-net needs a dataset with a single network"
        return False, None

    def set_objective(self, model, space, sampler, args_for_init={}, args_for_run={}):
        """Store the objective.

        Args:
            model: The physical model.
            space: The space used as a template for the chosen architecture.
            sampler: The collocation point sampler.
            args_for_init: Per-optimizer keyword arguments.
            args_for_run: Keyword arguments of ``project``.
        """
        self.model, self.template, self.sampler = model, space, sampler
        self.args_for_run = args_for_run
        self.args_for_init = (
            args_for_init[self.optimizer] if self.optimizer in args_for_init else {}
        )

    def get_next(self, stop_val):
        """Return the next number of epochs on the curve.

        Args:
            stop_val: The current number of epochs.

        Returns:
            The next number of epochs.
        """
        return stop_val * 2 if stop_val else stop_val + 1

    def run(self, stop_val, **kwargs):
        """Train the selected architecture for ``stop_val`` epochs.

        Args:
            stop_val: The number of epochs.
            **kwargs: Unused, for compatibility with benchopt.
        """
        seed = self.get_seed(
            use_objective=False,
            use_dataset=False,
            use_solver=False,
            use_repetition=True,
        )
        key = scimba.random.key(seed)

        # Unlike the PINN solver, the network is built here rather than taken
        # from the dataset: comparing architectures is only meaningful if each
        # repetition draws its own initialization (measured on the disk
        # dataset, the final loss spreads over more than an order of magnitude
        # from one init to the next). The split is deterministic in `seed`, so
        # every stop_val of a given repetition still retrains the very same
        # network from the very same weights.
        key, key_net = scimba.random.split(key)
        space = make_space(self.network, self.template, key_net)
        # Each stop_val retrains from scratch, so the optimizer must be
        # rebuilt too: reusing the previous call's Projector would carry its
        # optimizer state (Adam momentum, BFGS Hessian approx...) across
        # independent points of the curve.
        pinn = Projector(
            self.model,
            space,
            self.sampler,
            optimizer=self.optimizer,
            **self.args_for_init,
        )
        key, self.pinn = pinn.project(key, space, stop_val, **self.args_for_run)

    def get_result(self):
        """Evaluate the trained PINN on a fresh sample.

        Returns:
            The loss, in the dictionary the objective expects.
        """
        key = scimba.random.key(0)

        n = self.args_for_run.get("n_colloc", 1000)
        n_bc = self.args_for_run.get("n_bc_colloc", 1000)
        n_ic = self.args_for_run.get("n_ic_colloc", 1000)
        n_dl = self.args_for_run.get("n_dl_colloc", 1000)
        key, sample_dict = self.sampler.sample(key, n, n_bc, n_ic, n_dl)
        loss = self.pinn.evaluate_loss(self.pinn.space, sample_dict)
        return dict(loss=np.array(loss))
