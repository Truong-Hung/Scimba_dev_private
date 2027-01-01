import scimba
from scimba_jax.regression_testing.convergence_reference import compute_error_norms

# fixed key for the error evaluation: every point of every curve is measured
# on the same sample, so the errors of two points differ only by the solution
ERROR_KEY = 0


def nt_of_level(nt_list, level):
    """Number of time steps of refinement level ``level``.

    The levels follow the dataset's own ``nt_list`` (whose values are not
    always powers of two apart), then keep doubling past its end.
    """
    if level < len(nt_list):
        return nt_list[level]
    return nt_list[-1] * 2 ** (level - len(nt_list) + 1)


def final_errors(space, sampler, exact_sol, t_final):
    """Relative L1, L2 and Linf errors of ``space`` at ``t_final``, as floats.

    Called by the solvers' ``get_result``, which must return numbers only:
    benchopt pickles the result into its disk cache, and a trained space can
    hold functions of the dataset module (e.g. a post-processing) that pickle
    cannot serialize.
    """
    key = scimba.random.key(ERROR_KEY)

    _, errors = compute_error_norms(key, space, sampler, exact_sol, t_final)
    return errors
