"""Transfer operators between two spaces of a multigrid hierarchy."""

from scimba_jax.linear_approximation.transfer.base import (
    AbstractTransfer,
    ComposedTransfer,
)
from scimba_jax.linear_approximation.transfer.hermite_bezier import (
    HermiteBezierTransfer,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    Level,
    build_hierarchy_nested,
    build_hierarchy_structured,
    level_from_scheme,
    transfer_between,
)
from scimba_jax.linear_approximation.transfer.modal import (
    CellwiseTransfer,
    structured_children,
)
from scimba_jax.linear_approximation.transfer.nested import (
    NestedTransfer,
    child_interpolation_matrices,
)
from scimba_jax.linear_approximation.transfer.oracle import (
    ProjectionOracle,
    expansion_as_function,
)
from scimba_jax.linear_approximation.transfer.patch import (
    ConformingPatchTransfer,
    PatchTransfer,
)
from scimba_jax.linear_approximation.transfer.spline import (
    SplineTransfer,
    bspline_prolong_1d,
)
from scimba_jax.linear_approximation.transfer.tensor import (
    StructuredTransfer,
    lagrange_prolong_1d,
)

__all__ = [
    "AbstractTransfer",
    "CellwiseTransfer",
    "ComposedTransfer",
    "HermiteBezierTransfer",
    "Hierarchy",
    "Level",
    "NestedTransfer",
    "ConformingPatchTransfer",
    "PatchTransfer",
    "SplineTransfer",
    "bspline_prolong_1d",
    "ProjectionOracle",
    "StructuredTransfer",
    "build_hierarchy_nested",
    "build_hierarchy_structured",
    "child_interpolation_matrices",
    "expansion_as_function",
    "lagrange_prolong_1d",
    "level_from_scheme",
    "structured_children",
    "transfer_between",
]
