"""Slow runs moved from tests/test_jax/rom/test_time_rom.py (each over 5 s); run by hand, not by pytest."""

from test_jax.rom.test_time_rom import (  # noqa: F401
    heat,
)


def bench_heat_error_falls_with_r_and_the_three_bases_agree(heat):
    """ROM error on unseen mu against r, for the three time bases (printed)."""
    table = {}
    for kind in ("pod", "greedy", "nested"):
        table[kind] = [
            heat.error(heat.model(heat.basis(kind, r))) for r in (2, 4, 6, 8)
        ]
    for kind, errors in table.items():
        print(f"heat {kind:7s} r=2,4,6,8 :", " ".join(f"{e:.2e}" for e in errors))
        assert errors[1] < errors[0] and errors[3] < errors[1]
        assert errors[3] < 1e-4
    # the greedy and the nested bases are as good as the POD one (within a factor 10)
    assert table["greedy"][3] < 10 * table["pod"][3]
    assert table["nested"][3] < 10 * table["pod"][3]
