"""Patches and Schwarz methods: smoothers, preconditioners and solvers in one.

See notes/schwarz_dd_plan.md and this folder's NOTES.md.
"""

from scimba_jax.linear_approximation.solvers.schwarz.coarse import (
    CoarseState,
    GDSWCoarse,
    GenEOCoarse,
    GeometricCoarse,
    NicolaidesCoarse,
    dof_components,
)
from scimba_jax.linear_approximation.solvers.schwarz.frequencies import (
    FactorFrequencies,
    FrequencyMG,
    FrequencyTemplateForm,
    FrozenFrequencyMG,
    factor_frequencies,
    frequency_template,
    section_operators,
)
from scimba_jax.linear_approximation.solvers.schwarz.local import (
    DenseComplexInverse,
    DenseInverse,
    DenseLU,
)
from scimba_jax.linear_approximation.solvers.schwarz.modes import (
    FrozenModeBlocks,
    ModeBlocks,
    ModeJacobi,
    ModePatches,
    fourier_functions,
    mode_dofs,
    mode_jacobi,
)
from scimba_jax.linear_approximation.solvers.schwarz.neumann import complex_robin
from scimba_jax.linear_approximation.solvers.schwarz.patches import (
    PatchSet,
    SplineSupportStars,
    Subdomains,
    VertexStars,
    cell_vertices,
    coordinate_bisection,
    dofs_of_cells,
)
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import (
    FrozenSchwarz,
    Schwarz,
    SchwarzOperator,
)
from scimba_jax.linear_approximation.solvers.schwarz.strips import (
    CellStrips,
    strips,
    thin_axes,
)

__all__ = [
    "CellStrips",
    "CoarseState",
    "FrozenSchwarz",
    "GDSWCoarse",
    "GenEOCoarse",
    "GeometricCoarse",
    "FactorFrequencies",
    "FrequencyMG",
    "FrequencyTemplateForm",
    "FrozenFrequencyMG",
    "FrozenModeBlocks",
    "ModeBlocks",
    "ModeJacobi",
    "mode_jacobi",
    "ModePatches",
    "NicolaidesCoarse",
    "DenseInverse",
    "DenseComplexInverse",
    "DenseLU",
    "PatchSet",
    "Schwarz",
    "SchwarzOperator",
    "Subdomains",
    "SplineSupportStars",
    "VertexStars",
    "cell_vertices",
    "complex_robin",
    "coordinate_bisection",
    "dof_components",
    "dofs_of_cells",
    "factor_frequencies",
    "frequency_template",
    "section_operators",
    "fourier_functions",
    "mode_dofs",
    "strips",
    "thin_axes",
]
