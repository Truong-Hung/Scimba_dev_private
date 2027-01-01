# galerkin: reasons moved from private docstrings

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### block_structured_scheme.py: `_cell_value`
- The variables' own contraction (``cell_value``: a vector element's
  ``(nb_basis, dim)`` shape functions), else one scalar basis per variable.

### block_structured_scheme.py: `_owning_pre_computation`
- The model's pre-computation runs once on the whole field
  (the container's variables); the patches assembled inside read its values.

### block_structured_scheme.py: `BlockStructuredScheme._pre_computation_context`
- Null when there are none, or when an enclosing call already holds them
  (``element_matrices`` calling ``element_matrices_and_residual``).

### block_structured_scheme.py: `BlockStructuredScheme._initial_dofs`
- From the host: an eager ``zeros`` is one program per size, so one per
  level of a hierarchy.

### galerkin.py: `_prepare_preconditioner`
- What a preconditioner set up inside the solve cannot read there (a
  Schwarz bisection reads the mesh nodes, traced inside).

### galerkin.py: `_jitted_solve`
- On JAX the scheme and the preconditioner are flattened once per call and
  enter as their leaves, the treedef static: a first call walked them a
  dozen times in the jit's own argument handling (utils NOTES).

### galerkin.py: `Galerkin._make_linearisation_blocks_fn`
- The jitted blocks a block linearisation stores (factorised if they can be).

- ``linearisation_blocks_and_residual`` when the class has it, else
  :meth:`_make_element_matrices_fn`.

### projection.py: `ConformingProjector._joined`
- The cells of all patches are one family here (plain blocks of one
  shape, plain cell projectors): one program for the level, where
  patch by patch it was one per patch shape plus the slicing and
  stacking around it (meshes/cell_family.py, galerkin NOTES).

### time_discrete_galerkin_scheme.py: `_scheme_linearisation`
- A differentiated ``pre_computation`` couples every cell to the DOFs it
  reads, which no block holds: the scheme's own JVP then.

### time_discrete_galerkin_scheme.py: `TimeDiscreteGalerkinScheme._from_template`
- The templates are shared by every copy of this scheme (``StaticRef``)
  and built on the spaces given at construction, from a stand-in of
  ``pde``: they hold no tracer, and their fast-assembly plan is built
  while the spaces are concrete. A stage scheme built in the traced time
  loop and left unprepared would come out of its solve's adjoint
  prepared, a different pytree structure.

- A learned geometry (:func:`learned_geometry`) skips the template: the
  scheme is built on the current spaces.
