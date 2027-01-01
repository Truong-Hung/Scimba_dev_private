"""Small cases of the continuous decoder ``D(z, x)`` on the three benchmarks.

- ``random_decoder``: an MLP ``[z; x] -> R`` with seeded random weights (the
  tests of structure do not need a trained decoder).
- ``ModesAtDofs``: a coordinate "network" linear in ``z``, ``[z; x_i] ->
  Phi[i] . z``, the POD modes read at the DOF whose position is ``x`` (an
  exact lookup): the linear ROM written as a continuous decoder.
"""

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.basis import POD
from scimba_jax.rom.manifold import continuous_problems as cp
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    dof_coordinates,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from tests.test_jax.helpers import rom_feature_cases as fc


class ModesAtDofs(ScimbaPytree):
    """``[z; x] -> (Phi[i(x)] . z,)``, ``i(x)`` the DOF at ``x`` (nearest)."""

    def __init__(self, modes, coordinates):
        self.modes = scimba.xp.asarray(modes)
        self.coordinates = np.asarray(coordinates)
        self.r = int(self.modes.shape[1])

    def __call__(self, v):
        z, x = v[: self.r], v[self.r :]
        gap = scimba.xp.asarray(self.coordinates) - x
        i = scimba.xp.argmin(scimba.xp.sum(gap * gap, axis=1))
        return (self.modes[i] @ z)[None]


def random_decoder(r, d=2, hidden=(16, 16), key=0, scale=1.0):
    """An MLP ``r + d -> 1`` with random weights, the last layer scaled."""
    net = MLP(r + d, 1, list(hidden), key=scimba.random.key(key))
    net.layers[-1].weight = scale * net.layers[-1].weight
    return net


def random_encoder(n, r, key=1):
    """An MLP ``N -> r`` with random weights."""
    return MLP(n, r, [8], key=scimba.random.key(key))


class ContinuousCase:
    """A problem, training snapshots, a POD and unseen parameters."""

    def __init__(self, name, r, n_train, n_test, seed=0):
        if name == "poisson":
            self.problem, box = cp.poisson_problem(9), cp.POISSON_BOX
        elif name == "anisotropic":
            self.problem, box = cp.anisotropic_problem(9), cp.ANISOTROPIC_BOX
        else:
            self.problem, box = cp.annulus_problem(4, 16), cp.ANNULUS_BOX
        self.name, self.r = name, r
        self.train = scimba.xp.asarray(cp.latin_hypercube(n_train, box, seed))
        self.test = scimba.xp.asarray(cp.latin_hypercube(n_test, box, seed + 1))
        self.snapshots = self.problem.snapshots(self.train)
        self.values = np.asarray(self.snapshots.values)  # (N, S) homogeneous
        self.n = int(self.values.shape[0])
        self.free = self.problem.free(self.train[0])
        self.space = self.problem.shared
        self.coordinates = dof_coordinates(self.space, self.n)
        self.basis = POD(r=r, space=self.space).build(self.snapshots)
        self.fom = np.asarray(self.problem.solve_batch(self.test)[0])
        self.l2 = self.basis.full_inner_product()

    def manifold(self, network=None, key=0, encoder=True, scale=1.0):
        """A continuous-decoder manifold (random weights if no network)."""
        if network is None:
            network = random_decoder(self.r, key=key, scale=scale)
        return ContinuousDecoderManifold(
            network,
            self.space,
            self.r,
            encoder=random_encoder(self.n, self.r) if encoder else None,
            free=self.free,
            coordinates=self.coordinates,
        )

    def linear_manifold(self):
        """The POD ROM written as a continuous decoder (linear in ``z``)."""
        net = ModesAtDofs(self.basis.modes, self.coordinates)
        return ContinuousDecoderManifold(
            net,
            self.space,
            self.r,
            encoder=fc.exact_encoder(self.basis),
            free=self.free,
            coordinates=self.coordinates,
        )

    def errors(self, rom, z):
        """Relative L2 errors of the reduced solutions against the FOM."""
        u = np.stack(
            [np.asarray(rom.field(zi, mu).dofs()) for zi, mu in zip(z, self.test)]
        )
        gap, ref = self.l2.norm((u - self.fom).T), self.l2.norm(self.fom.T)
        return np.asarray(gap / ref)
