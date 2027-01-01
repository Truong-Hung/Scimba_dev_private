import numpy as np
from test_jax.dev_guides.test_guide_physical_model import (
    D,
    TwoSpeciesModel,
    dg_scheme,
    exact_error,
)


def bench_the_same_model_runs_in_dg():
    errors = [exact_error(dg_scheme(TwoSpeciesModel(D), n)) for n in (4, 8)]
    assert float(np.log2(errors[0] / errors[1])) > 1.7, errors
