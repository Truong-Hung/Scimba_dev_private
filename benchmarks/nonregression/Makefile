# Non-regression control for the scimba benchmarks.
#
# Typical developer loop:
#     make bench-clean     # start from scratch: the final merge takes in every
#                          # parquet of outputs/, older runs included
#     make bench-test      # run the short benchmarks
#     make archive-test    # store them under dev/<commit>/<machine>/, mode=test
#     make show            # rebuild the comparison page and open it
#
# A full run becomes the reference of a release by being attached to it once
# the version is bumped on develop, then confirmed once main is tagged (the
# code it measured must be that of the release):
#     make bench-clean && make bench && make archive
#     make attach VERSION=1.3.5 FROM=<commit of the run>     # after the bump
#     make confirm VERSION=1.3.5                             # after the tag
#
# The benchmarks themselves are run by benchmarks_<backend>/Makefile, which
# goes through every family of that backend. BACKENDS selects the backends,
# and FAMILIES (default: all of them) the families:
#     make bench-test FAMILIES=neural_operators BACKENDS=torch

PYTHON ?= python
BACKENDS ?= jax torch
FAMILIES ?=
REPORT := report.html

# macOS ships `open`, most Linux desktops `xdg-open`.
OPENER := $(shell command -v xdg-open 2>/dev/null || command -v open 2>/dev/null)

# Call $(1) (run or run_test) in benchmarks_<backend>/Makefile for every
# requested backend. A failing backend does not stop the others; make exits
# with an error at the end if any failed.
define run_benchmarks
@failed=""; \
for backend in $(BACKENDS); do \
  dir="../benchmarks_$$backend"; \
  if [ ! -f "$$dir/Makefile" ]; then \
    echo "==> $$backend: no $$dir/Makefile, skipped"; \
    continue; \
  fi; \
  echo "==> $$backend: make $(1)"; \
  $(MAKE) -C "$$dir" $(1) $(if $(FAMILIES),FAMILIES="$(FAMILIES)") \
    || failed="$$failed $$backend"; \
done; \
if [ -n "$$failed" ]; then \
  echo "==> failed:$$failed"; \
  exit 1; \
fi
endef

.PHONY: help bench bench-test bench-clean archive archive-test attach confirm report show \
        fake-data clean-fake demo check clean

help:
	@echo "Benchmarks (BACKENDS='$(BACKENDS)' FAMILIES='$(or $(FAMILIES),all)'):"
	@echo "  bench            run the full benchmarks (hours)"
	@echo "  bench-test       run the short benchmarks"
	@echo "  bench-clean      remove every benchmark result and cache (not the archive)"
	@echo "Archiving:"
	@echo "  archive          store the last full run as dev/<commit>"
	@echo "  archive-test     store the last short run as dev/<commit>, mode=test"
	@echo "  attach           attach dev/FROM to release VERSION (REF=, MACHINE=, FORCE=1)"
	@echo "  confirm          confirm the runs of release VERSION against its tag (FORCE=1)"
	@echo "Reporting:"
	@echo "  report           rebuild $(REPORT) from the archive"
	@echo "  show             rebuild $(REPORT) and open it"
	@echo "Development of the tooling itself:"
	@echo "  demo             generate synthetic results and open the report"
	@echo "  fake-data        generate synthetic archived results"
	@echo "  clean-fake       remove them"
	@echo "  check            run the tooling's checks (the report's need node)"

bench:
	$(call run_benchmarks,run)

bench-test:
	$(call run_benchmarks,run_test)

# Start the benchmarks again from scratch. The archive (results/) is kept.
bench-clean:
	$(call run_benchmarks,clean)

archive:
	$(PYTHON) archive.py --mode full

archive-test:
	$(PYTHON) archive.py --mode test

# make attach VERSION=1.3.5 FROM=48a4234b [REF=<ref>] [MACHINE=<machine>] [FORCE=1]
# REF defaults to the tag v<VERSION> if it exists, to develop otherwise.
attach:
	@if [ -z "$(VERSION)" ] || [ -z "$(FROM)" ]; then \
	  echo "usage: make attach VERSION=<version> FROM=<commit> [REF=<ref>] [MACHINE=<machine>] [FORCE=1]"; \
	  exit 2; \
	fi
	$(PYTHON) attach.py $(VERSION) $(FROM) $(if $(REF),--ref $(REF)) \
	  $(if $(MACHINE),--machine $(MACHINE)) $(if $(FORCE),--force)

# make confirm VERSION=1.3.5 [FORCE=1]
confirm:
	@if [ -z "$(VERSION)" ]; then \
	  echo "usage: make confirm VERSION=<version> [FORCE=1]"; \
	  exit 2; \
	fi
	$(PYTHON) attach.py --confirm $(VERSION) $(if $(FORCE),--force)

report:
	$(PYTHON) report.py

show: report
	@$(OPENER) $(REPORT) || echo "open $(CURDIR)/$(REPORT) in a browser"

fake-data:
	$(PYTHON) make_fake_data.py --force

clean-fake:
	$(PYTHON) make_fake_data.py --clean-only

demo: fake-data show

# Regenerates the synthetic archive, so it must not be run against real
# results one cares about; it only ever deletes runs marked as fake.
check: fake-data report
	$(PYTHON) check_archive.py
	@command -v node >/dev/null 2>&1 \
	  && node check_report.js $(REPORT) \
	  || echo "node not found: skipping the report checks"

clean:
	rm -f $(REPORT)
