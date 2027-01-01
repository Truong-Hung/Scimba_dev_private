"""Time ``_space_tables`` (3D Q2 on the unit cube) for several cell-chunk sizes.

For the ROCm crash of the issue "plantage de FEM classique sur GPU": the single vmap
over all cells aborts with HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION for some mesh
sizes. Which chunk sizes keep the crash away, and what do they cost?

Run one process per (n, chunk), the crash kills the process:

    for n in 14 40; do for c in 64 256 1024 4096; do
        python gpu_table_chunk.py $n $c; done; done

Prints ``n, cells, chunk, cold seconds (compilation included), warm milliseconds``.
"""

import sys
import time

import jax

from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap  # noqa: F401
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

jax.config.update("jax_enable_x64", True)

ORDER, DIM = 2, 3
n, chunk = int(sys.argv[1]), int(sys.argv[2])
fast_assembly._TABLE_CELL_CHUNK = chunk

mesh = cartesian_mesh([n] * DIM)
basis = AnalyticBasis(
    nb_basis=(ORDER + 1) ** DIM,
    out_dim=1,
    mesh=mesh,
    basis_type="scalar",
    local_basis=lambda y, i, m: local_lagrange_basis(y, i, m, order=ORDER, out_dim=1),
    local_basis_by_logical=lambda y, i, m: local_lagrange_basis_by_logical(
        y, i, m, order=ORDER, out_dim=1
    ),
)
scheme = EllipticFEscheme(
    AbstractPhysicalWeakModel.from_weak_form(LaplacianWeakForm(DIM, f=lambda x: 0.0)),
    VariablesFE(basis=basis, nb_variables=1),
)
tables = jax.jit(fast_assembly._space_tables, static_argnums=(1, 2))
start = time.time()
jax.block_until_ready(tables(scheme, 0, 1))
cold = time.time() - start
start = time.time()
for _ in range(3):
    jax.block_until_ready(tables(scheme, 0, 1))
warm = (time.time() - start) / 3
print(f"n={n} cells={n**DIM} chunk={chunk}: cold {cold:.2f} s, warm {1e3 * warm:.1f} ms")
