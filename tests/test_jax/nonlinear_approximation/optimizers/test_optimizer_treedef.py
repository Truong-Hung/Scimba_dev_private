"""Two optimisers built identically share their treedef, hence their executable.

The line search and the batched loss were closures built in ``__init__`` and
stored on the instance: in the aux_data they compared by identity, so every new
optimiser -- a projector rebuilt at each time step, say -- recompiled its whole
step (1.5 to 3 s measured on DSGNAR). They are methods now.
"""

import contextlib

import pytest
from test_jax.nonlinear_approximation.optimizers.test_anagram import _projector

import scimba

# The assembly the projector hands DSGNAR: equal by value across projectors, a
# bound method of the projector would compare by identity.
EXTRA = {
    "DSGNAR": lambda projector: {
        "lhs_rhs_function": projector.optimizer.lhs_rhs_function
    }
}


@pytest.mark.parametrize(
    "name", ["ENG", "MFENG", "DSGNAR", "ANaGRAM", "RATATAM", "RATATAM-LM"]
)
def test_two_identical_optimisers_share_a_treedef(name):
    # DSGNAR's default parameter_sketch (2000) exceeds the 37 parameters of
    # this network, so building it warns that the sketch is clamped.
    expect_clamping = (
        pytest.warns(UserWarning, match="clamping")
        if name == "DSGNAR"
        else contextlib.nullcontext()
    )
    with expect_clamping:
        projector, _, _ = _projector(name)
        built = projector.optimizer
        extra = EXTRA.get(name, lambda _p: {})(projector)
        twins = [
            type(built)(
                projector.space,
                projector.losses_function,
                projector.evaluator,
                projector.losses,
                projector.partition,
                projector.combine,
                **extra,
            )
            for _ in range(2)
        ]
    assert scimba.tree_util.tree_structure(twins[0]) == scimba.tree_util.tree_structure(
        twins[1]
    )
    assert scimba.tree_util.tree_structure(twins[0]) == scimba.tree_util.tree_structure(
        built
    )
