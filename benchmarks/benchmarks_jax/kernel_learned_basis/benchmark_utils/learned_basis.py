"""Fixed (random) against trained network bases in kernel collocation.

``-Delta u = f`` on ``[0, 1]^2``, homogeneous Dirichlet, ``u = sin(pi x)
sin(pi y)``. A basis of network features is either kept at its random
initialisation (``fixed``: one collocation solve fits the coefficients) or
trained through that solve (``trained``: ``Projector`` with SS-Broyden, the
gradient crossing the solve by the implicit function theorem).

The two studies
---------------
Each study is one former comparative script
(``examples/comparative_studies_jax/kernel``), its constants kept to the digit
and its PRNG stream replayed, so that every row reproduces the script's figure:

================  ========  ===========  ===========  ======  ==========
study             n_basis   solve pts    train pts    epochs  families
================  ========  ===========  ===========  ======  ==========
``deep_basis``    50        200 + 100    3000 + 2000  100     DeepBasis
``families``      150       300 + 200    3000 + 2000  100     all three
================  ========  ===========  ===========  ======  ==========

Both weight the boundary residual by 100 (in the solve and in the loss), use
``matrix_regularization = 1e-7`` and one Gauss-Newton step per solve.

Metrics: ``l2`` (the tracked value) is the relative L2 error on a 200 x 200
grid; ``rms`` the absolute RMS error the scripts printed; ``n_theta`` the size
of the optimiser's parameter vector and ``n_declared`` the declared weights
(the project's acceptance criterion is ``n_theta == n_declared``; both are 0
for a fixed basis); ``time`` the solve (fixed) or the training (trained),
compilation included as in the scripts; ``final_loss`` the best training loss
(``nan`` for a fixed basis).
"""

import time

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.random_network_basis import (
    DeepBasis,
    RandomFeaturePOUBasis,
    RandomFeaturesBasis,
)
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.collocation_approximation_spaces import (  # noqa: E501
    CollocationEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

FAMILIES = ("DeepBasis", "RandomFeatures", "RandomFeaturePOU")
MODES = ("fixed", "trained")

_COMMON = dict(
    hidden_sizes=[20, 20],
    newton_kwargs={"max_iter": 1, "tol": 1e-7},
    n_train=(3000, 2000),
    n_epochs=100,
    weights={"interior": [1.0], "boundary": [100.0]},
    matrix_regularization=1e-7,
    n_eval=200,
)
STUDIES = {
    "deep_basis": dict(
        _COMMON, n_basis=50, n_solve=(200, 100), families=("DeepBasis",)
    ),
    "families": dict(_COMMON, n_basis=150, n_solve=(300, 200), families=FAMILIES),
}

# RandomFeatures: 7 x 7 centers on a grid, shared bandwidth.
_G = np.linspace(0.05, 0.95, 7)
RF_CENTERS = np.stack([m.ravel() for m in np.meshgrid(_G, _G)], axis=1)
RF_SCALE = 0.3
# RandomFeaturePOU: 3 x 3 patches x 6 features. Radii 0.8 so that the windows
# overlap and cover the square (0.35 left gaps: L2 ~ 0.5 instead of ~5e-3).
_GP = np.linspace(0.5 / 3, 1 - 0.5 / 3, 3)
POU_CENTERS = np.stack([m.ravel() for m in np.meshgrid(_GP, _GP)], axis=1)
POU_RADII = 0.8
POU_FEATURES_PER_PATCH = 6


def u_exact(xy):
    """Exact solution on a batch of points."""
    return scimba.xp.sin(scimba.xp.pi * xy[:, 0]) * scimba.xp.sin(
        scimba.xp.pi * xy[:, 1]
    )


def f_rhs(xy, mu=None):
    """Source ``2 pi^2 sin(pi x) sin(pi y)``."""
    x, y = xy[0:1], xy[1:2]
    return (
        2.0
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def dirichlet_bc(xy, n, mu=None):
    """Homogeneous Dirichlet datum."""
    return scimba.xp.zeros_like(xy[0:1])


DOMAIN = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
PDE = LaplacianDirichletND(DOMAIN, f_rhs, bc="weak", f_bc_rhs=dirichlet_bc)


def skip_reason(study, family):
    """Why a (study, family) pair is not run, or None."""
    if family not in STUDIES[study]["families"]:
        return f"the {study} study has no {family} row"
    return None


def make_basis(family, trainable, key, cfg):
    """One basis of the family; ``trainable`` frees the random-feature W, b."""
    if family == "DeepBasis":
        return DeepBasis(
            dim=2,
            output_dim=1,
            n_basis=cfg["n_basis"],
            hidden_sizes=cfg["hidden_sizes"],
            key=key,
            basis_type="scalar",
        )
    if family == "RandomFeatures":
        return RandomFeaturesBasis(
            dim=2,
            output_dim=1,
            centers=RF_CENTERS,
            scale=RF_SCALE,
            activation="tanh",
            learnable_features_bool=trainable,
            key=key,
            basis_type="scalar",
        )
    return RandomFeaturePOUBasis(
        dim=2,
        output_dim=1,
        centers=POU_CENTERS,
        radii=POU_RADII,
        n_features_per_patch=POU_FEATURES_PER_PATCH,
        activation="tanh",
        learnable_features_bool=trainable,
        key=key,
        basis_type="scalar",
    )


def declared_weights(basis, family):
    """Weights the basis declares trainable in its trained configuration."""
    if family == "DeepBasis":
        return sum(
            scimba.xp.size(leaf) for leaf in scimba.tree_util.tree_leaves(basis.net)
        )
    return int(scimba.xp.size(basis.w) + scimba.xp.size(basis.b))


def _row_keys(study, family, mode):
    """Replay the script's PRNG stream up to one row.

    Returns:
        ``(x_colloc, x_colloc_bc, basis_key, train_key)``; ``train_key`` is None
        for a fixed row.
    """
    cfg = STUDIES[study]
    sampler = TensorizedSampler([DomainSampler(DOMAIN)], bc=True)
    key, sample = sampler.sample(scimba.random.key(0), *cfg["n_solve"])

    x_colloc, x_colloc_bc = sample["interior"][0], sample["boundary"][0]
    train_sampler = TensorizedSampler([DomainSampler(DOMAIN)], bc=True)

    if study == "deep_basis":
        # Fixed basis from the first split, trained one from the second; the
        # training sample is then drawn from the running key.
        key, fixed_key = scimba.random.split(key)
        if mode == "fixed":
            return x_colloc, x_colloc_bc, fixed_key, None
        key, basis_key = scimba.random.split(key)
        key, _ = train_sampler.sample(key, cfg["n_train"][0])
        return x_colloc, x_colloc_bc, basis_key, key

    # families: rows in the order family x (fixed, trained); a trained row
    # splits once more and draws one sample before training.
    for fam in FAMILIES:
        for m in MODES:
            key, basis_key = scimba.random.split(key)
            train_key = None
            if m == "trained":
                key, sub = scimba.random.split(key)
                train_key, _ = train_sampler.sample(sub, cfg["n_train"][0])
            if (fam, m) == (family, mode):
                return x_colloc, x_colloc_bc, basis_key, train_key
    raise ValueError((family, mode))


def _scheme(basis, x_colloc, x_colloc_bc, cfg):
    variables = CollocationVariables(basis=basis, nb_variables=1)
    return EllipticCollocationScheme(
        PDE,
        variables,
        x_colloc,
        x_colloc_bc,
        weights=cfg["weights"],
        matrix_regularization=cfg["matrix_regularization"],
    )


def _errors(u_num, cfg):
    xs = scimba.xp.linspace(0.0, 1.0, cfg["n_eval"])
    xx, yy = scimba.xp.meshgrid(xs, xs)
    xy = scimba.xp.stack([xx.ravel(), yy.ravel()], axis=1)
    u_ref = u_exact(xy)
    err = u_num(xy) - u_ref
    rms = float(scimba.xp.sqrt(scimba.xp.mean(err**2)))
    return rms / float(scimba.xp.sqrt(scimba.xp.mean(u_ref**2))), rms


def run_row(study, family, mode):
    """Build, solve or train, and measure one row."""
    cfg = STUDIES[study]
    x_colloc, x_colloc_bc, basis_key, train_key = _row_keys(study, family, mode)
    basis = make_basis(family, mode == "trained", basis_key, cfg)
    scheme = _scheme(basis, x_colloc, x_colloc_bc, cfg)

    if mode == "fixed":
        started = time.perf_counter()
        solved = EllipticCollocationScheme.solve(scheme, **cfg["newton_kwargs"])
        scimba.block_until_ready(solved.variables.dofsl)
        seconds = time.perf_counter() - started
        l2, rms = _errors(
            lambda xy: scimba.vmap(solved.variables.evaluate)(xy)[:, 0], cfg
        )
        n_theta = n_declared = 0
        final_loss = float("nan")
    else:
        space = CollocationEllipticApproximationSpace(
            dims={"x": 2, "dofsl": 1},
            list_assemblers=[scheme],
            model_type="x_dofsl",
            newton_kwargs=cfg["newton_kwargs"],
        )
        sampler = TensorizedSampler([DomainSampler(DOMAIN)], bc=True)
        projector = Projector(
            PDE, space, sampler, weights=cfg["weights"], optimizer="SS-Broyden"
        )
        n_theta = int(projector.optimizer.n_theta)
        n_declared = declared_weights(basis, family)
        started = time.perf_counter()
        _, projector = projector.project(
            train_key, space, cfg["n_epochs"], *cfg["n_train"]
        )
        scimba.block_until_ready(scimba.tree_util.tree_leaves(projector.best_loss))
        seconds = time.perf_counter() - started
        trained = projector.space
        (u_fn,) = trained.create_variables()
        dofsl = trained.get_intermediate_values()[0]
        l2, rms = _errors(
            lambda xy: scimba.vmap(u_fn, in_axes=(None, 0, None))(trained, xy, dofsl)[
                :, 0
            ],
            cfg,
        )
        final_loss = float(projector.best_loss["total"])

    return dict(
        l2=l2,
        rms=rms,
        n_basis=int(basis.nb_centers),
        n_theta=n_theta,
        n_declared=n_declared,
        time=seconds,
        final_loss=final_loss,
    )
