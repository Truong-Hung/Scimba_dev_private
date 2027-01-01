import numpy as np
import pytest
from test_jax.linear_approximation.test_gk_products import _container, _l2, _solved, xp

import scimba
from scimba_jax.linear_approximation.galerkin.fem import tensor_assembly


@pytest.mark.parametrize("factor", ["fourier", "spline"])
def bench_sum_factorisation_per_patch_equals_the_cell_by_cell_path(factor):
    """Residual (and, for the spline product, the stored-block operator) at a
    random point, 2 cells per side.

    Every product patch is sum-factorised (``assembly="auto"``) and the
    container applies ``E`` as a product; ``assembly="general"`` is the
    oracle. Measured residual gaps 1.8e-16 (Fourier) and 5.8e-16 (spline).
    """
    fast, general = _container(2, factor), _container(2, factor, assembly="general")
    assert all(tensor_assembly.applies(s) for s in fast.schemes)
    assert not any(tensor_assembly.applies(s) for s in general.schemes)
    cls = type(fast)
    rng = np.random.default_rng(0)
    dofs = xp.asarray(rng.standard_normal(fast._initial_dofs().shape))
    r_fast = scimba.jit(cls._assembly_scheme_pure)(fast, dofs)
    r_general = scimba.jit(cls._assembly_scheme_pure)(general, dofs)
    scale = float(xp.max(xp.abs(r_general)))
    assert float(xp.max(xp.abs(r_fast - r_general))) < 1e-13 * scale
    if factor == "fourier":
        return  # the stored-block operator is checked on the spline product
    x = xp.asarray(rng.standard_normal(fast.n_dofs))
    flat = dofs.reshape(-1)
    j_fast = cls.block_operator(fast, flat)(x)
    j_general = cls.block_operator(general, flat)(x)
    scale = float(xp.max(xp.abs(j_general)))
    assert float(xp.max(xp.abs(j_fast - j_general))) < 1e-13 * scale


@pytest.mark.parametrize("factor, bound", [("fourier", 1.6e-2), ("spline", 1.3e-1)])
def bench_the_torus_poisson_error_on_four_cells(factor, bound):
    """4 cells per sector side (4 in phi for the Fourier, 8 for the spline).

    Cubic C^1 section. Measured L2 errors at this size: 1.1e-2 (x Fourier
    modes 0, 1, 2) and 9.2e-2 (x periodic cubic phi spline); bound = measured
    x 1.4. The rate under refinement (measured 4.69 and 4.82, 4 to 8 cells,
    errors 4.3e-4 / 3.2e-3 at 8) is a convergence study, kept out of the
    tests.
    """
    assert _l2(_solved(4, factor)[0]) < bound
