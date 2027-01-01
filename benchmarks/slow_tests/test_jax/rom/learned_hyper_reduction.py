"""Slow runs moved from tests/test_jax/rom/test_learned_hyper_reduction.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.rom.test_learned_hyper_reduction import _linear_error, nonlinear, singular

import scimba
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    LearnedCoefficients,
    LearnedQuadrature,
    OperatorEIM,
)
from scimba_jax.rom.linear import LinearROM


def bench_learned_coefficients(singular):
    problem, mus, test, basis, fom = singular
    eim = LinearROM.build(problem, basis, mus, hyper_reduction=OperatorEIM(m=8))
    rom, report = LinearROM.build(
        problem,
        basis,
        mus,
        hyper_reduction=LearnedCoefficients(m=8, hidden=(16, 16)),
        return_report=True,
    )
    hyper = rom.hyper_reduction
    e_eim = _linear_error(eim, basis, test, fom)
    e_nn = _linear_error(rom, basis, test, fom)
    print(
        f"\n[H1] EIM {e_eim:.1e}, learned {e_nn:.1e}, loss {report['fit_loss']}, "
        f"{n_trainable(hyper)} trainable"
    )
    assert report["entity_programs"] == 0
    assert n_trainable(hyper) == n_trainable(hyper.model) > 0
    # Measured 4.8e-5 (EIM) and 4.5e-5 (learned by the Projector, SS-BFGS 1000
    # epochs; 5.9e-5 with the former Levenberg-Marquardt loop).
    assert e_nn < 10.0 * e_eim + 1e-4
    assert report["fit_loss"][1] < 1e-2 * report["fit_loss"][0]

    last = hyper.model.layers[-1]
    new_weight = scimba.xp.array(last.weight) * 1.01  # eager: compiled outside

    def again():
        rom.solve_batch(test)
        last.weight = new_weight
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(test)

    rom.solve_batch(test)
    assert scimba.count_compilations(again) == 0


def bench_learned_quadrature(nonlinear):
    case = nonlinear
    plain, _ = case.rom(EmpiricalQuadrature(n_entities=12, tol=0.0))
    unfitted, _ = case.rom(LearnedQuadrature(n_entities=12, tol=0.0, n_iter=0))
    a_plain = np.asarray(plain.solve_batch(case.test))
    a_zero = np.asarray(unfitted.solve_batch(case.test))
    # A zero network is the ECSW quadrature (softplus o softplus^-1: round-off).
    assert np.max(np.abs(a_zero - a_plain)) < 1e-10 * np.max(np.abs(a_plain))
    rom, report = case.rom(LearnedQuadrature(n_entities=12, tol=0.0, hidden=(8,)))
    hyper = rom.hyper_reduction
    loss = report["fit_loss"]
    learned = case.error(rom.solve_batch(case.test))
    print(
        f"\n[H2] loss {loss[0]:.3e} -> {loss[1]:.3e}; ROM error ECSW "
        f"{case.error(a_plain):.2e}, learned {learned:.2e}"
    )
    assert loss[1] < 0.95 * loss[0]
    assert n_trainable(hyper) == n_trainable(hyper.model) > 0
    weights = hyper.entity_weights(case.test[0])
    assert all(bool((w > 0).all()) for w in weights)

    last = hyper.model.layers[-1]
    new_weight = scimba.xp.array(last.weight) * 0.5  # eager: compiled outside

    def again():
        rom.solve_batch(case.test)
        last.weight = new_weight
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(case.test)

    rom.solve_batch(case.test)
    assert scimba.count_compilations(again) == 0
