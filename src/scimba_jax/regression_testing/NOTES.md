# regression_testing: design notes

Docstrings say what the code does; this file says why.

## Convergence references (`convergence_reference.py`)
- Most scheme-comparison regression tests under
  `regression_tests/time_discrete_neural_methods/discrete_pinns` sweep a list
  of `nt` values per time-integration scheme, fit the observed order, and
  compare errors, orders and timings to a JSON reference recorded on a
  previous run (`compare_and_update_reference`). A few compare every scheme
  once at a fixed `nt`, with no order fit
  (`compare_and_update_single_nt_reference`). The module factors out that
  machinery and the relative L1/L2/Linf errors, so a test script only defines
  its equation and schemes.
- Results are split in two. Errors and observed orders are numerical
  properties of the schemes, expected to be machine-independent: one shared
  reference. Wall-clock time depends on the machine: one entry per machine,
  keyed by hostname, OS and JAX device. Either part is recorded the first time
  it is missing instead of being compared, and the file is rewritten.
- `get_cpu_model`: JAX's `device_kind` is informative only on accelerators;
  on CPU it reports "cpu", which does not distinguish machines. OS-specific
  sources are queried, falling back to `platform.processor()` /
  `platform.machine()`.
- `order_tolerance` can be per method: some methods are noisier or more prone
  to order reduction (multi-stage or high-order schemes on a stiff problem).
