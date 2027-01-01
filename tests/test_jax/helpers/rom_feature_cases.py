"""Feature manifolds of phase M2 on the moving pulse (``rom_manifold_cases``).

Networks whose weights are SET to a known map (the networks are untrained):

- ``near_identity_decoder``: ``z -> last @ (tanh(w z) / w)``, a smooth
  nonlinear map equal to ``last @ z`` up to ``O((w z)^2)``; with ``last`` the
  POD modes it is the POD manifold seen through a network.
- ``exact_encoder``: an identity-activation MLP computing ``Phi^T X u`` exactly.
"""

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.basis import POD
from tests.test_jax.helpers import rom_manifold_cases as cases


def near_identity_decoder(r, last, w=0.5, key=0):
    """An MLP ``r -> last.shape[0]`` equal to ``last @ tanh(w z) / w``."""
    n_out = int(last.shape[0])
    net = MLP(r, n_out, [r], key=scimba.random.key(key))
    net.layers[0].weight = w * scimba.xp.eye(r)
    net.layers[0].bias = scimba.xp.zeros(r)
    net.layers[1].weight = last / w
    net.layers[1].bias = scimba.xp.zeros(n_out)
    return net


def exact_encoder(basis, key=1):
    """An identity-activation MLP ``u -> Phi^T X u``."""
    r = int(basis.n_reduced)
    net = MLP(basis.n, r, [r], activation="id", key=scimba.random.key(key))
    net.layers[0].weight = basis.inner_product.apply(basis.modes).T
    net.layers[0].bias = scimba.xp.zeros(r)
    net.layers[1].weight = scimba.xp.eye(r)
    net.layers[1].bias = scimba.xp.zeros(r)
    return net


class FeatureCase:
    """A problem, training snapshots, an ``r``-mode POD and unseen parameters."""

    R = 4

    def __init__(self, n_cells, r=R):
        self.problem = cases.pulse(n_cells)
        self.train, self.test = cases.grid(40), cases.uniform(1, 6)
        self.snapshots = self.problem.snapshots(self.train)
        self.basis = POD(r=r, space=self.problem.shared).build(self.snapshots)
        self.fom, report = self.problem.solve_batch(self.test)
        assert bool(report.converged.all())
        self.l2 = self.basis.full_inner_product()
        self.free = self.problem.free(self.train[0])

    def error(self, rom):
        """Largest relative L2 error of the reduced solves against the FOM."""
        z = rom.solve_batch(self.test)
        u = np.stack(
            [np.asarray(rom.field(zi, mu).dofs()) for zi, mu in zip(z, self.test)]
        )
        gap, ref = self.l2.norm((u - self.fom).T), self.l2.norm(self.fom.T)
        return float(np.max(np.asarray(gap / ref)))
