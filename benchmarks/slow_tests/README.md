# Slow tests moved out of the pipeline

Every test that took more than 10 s in the pipeline (a whole method: solves on
several levels, rates, iteration counts at size) is here, renamed `bench_*` in a
file without the `test_` prefix, mirroring its original path under `tests/`. The
test file keeps its fast unit tests. Run on demand:

    pytest benchmarks/slow_tests -o python_files="*.py" -o python_functions="bench_*"
