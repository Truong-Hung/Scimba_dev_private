"""Implementations of PINN preconditioners."""

from scimba_torch.numerical_solvers.pinn_preconditioners.anagram_ng import (
    AnagramPreconditioner,
)
from scimba_torch.numerical_solvers.pinn_preconditioners.energy_ng import (
    EnergyNaturalGradientPreconditioner,
)
from scimba_torch.numerical_solvers.pinn_preconditioners.nystrom_ng import (
    NystromNaturalGradientPreconditioner,
)
from scimba_torch.numerical_solvers.pinn_preconditioners.sketchy_ng import (
    SketchyNaturalGradientPreconditioner,
)

__all__ = [
    "AnagramPreconditioner",
    "EnergyNaturalGradientPreconditioner",
    "NystromNaturalGradientPreconditioner",
    "SketchyNaturalGradientPreconditioner",
]
