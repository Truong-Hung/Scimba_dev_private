# Runs every torch benchmark family: goes into each subdirectory and calls the
# same target in its own Makefile.
#
#     make run         # full benchmarks (hours)
#     make run_test    # short benchmarks
#     make clean       # remove every result and cache, to start again from scratch
#
# FAMILIES restricts the run to some subdirectories:
#     make run_test FAMILIES="pinns time_discrete_neural_methods"
#
# A subdirectory without a Makefile, or whose Makefile has no such target, is
# skipped. A family whose run fails does not stop the others: the failures are
# listed at the end, and make then exits with an error.
#
# `run` and `run_test` go through ../benchmark_family.sh, which keeps each family's
# output in <family>/outputs/run.log: a solver that raises an exception or
# diverges does not make benchopt fail, so this is where such failures are
# read from, here and when archiving (see benchmarks/nonregression).

FAMILIES ?= $(sort $(patsubst %/,%,$(wildcard */)))

# $(1) is the target to call in each family's Makefile. Whether the target
# exists is read from make's printed rule database (-p), asking it to build a
# target that does not exist (":") so that no recipe runs. `make -q <target>`
# would not do: -q still runs recipe lines that contain $(MAKE).
define run_families
@failed=""; \
for family in $(FAMILIES); do \
  if [ ! -f "$$family/Makefile" ]; then \
    echo "==> $$family: no Makefile, skipped"; \
    continue; \
  fi; \
  if ! $(MAKE) -C "$$family" -pRrq : 2>/dev/null | grep -q "^$(1):"; then \
    echo "==> $$family: no '$(1)' target, skipped"; \
    continue; \
  fi; \
  echo "==> $$family: make $(1)"; \
  $(if $(filter clean,$(1)),$(MAKE) -C "$$family" $(1), \
    MAKE="$(MAKE)" ../benchmark_family.sh "$$family" $(1)) \
    || failed="$$failed $$family"; \
done; \
if [ -n "$$failed" ]; then \
  echo "==> failed:$$failed"; \
  exit 1; \
fi
endef

.PHONY: help run run_test clean

help:
	@echo "  run        run the full benchmarks of every family (hours)"
	@echo "  run_test   run the short benchmarks of every family"
	@echo "  clean      remove the results and caches of every family"
	@echo "FAMILIES='$(FAMILIES)'"

run:
	$(call run_families,run)

run_test:
	$(call run_families,run_test)

# `make clean` in each family: removes its outputs/ (results), its
# benchopt_run/ (SLURM logs of benchopt) and its joblib __cache__/. Needs no
# activated environment.
clean:
	$(call run_families,clean)
