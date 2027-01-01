#!/usr/bin/env bash
# Newton-Krylov-MG FEM: JAX, torch eager, torch compiled, one size after the other.
# Usage (from the repository root):
#   bash notes/runs/double_backend_2026-10-06/compare_newton_mg.sh            # CPU
#   SCIMBA_TORCH_DEVICE=cuda bash notes/runs/double_backend_2026-10-06/compare_newton_mg.sh
# JAX uses the GPU by itself when jax[cuda] is installed; torch.compile on a GPU
# needs triton. Sizes: SIZES="16 32 64 128".
set -u
export MPLBACKEND=Agg
PY=${PY:-.venv/bin/python}
SCRIPT=notes/runs/double_backend_2026-10-06/newton_mg_compare.py
for n in ${SIZES:-16 32 64 128}; do
  SCIMBA_BACKEND=jax N_CELLS=$n $PY $SCRIPT 2>&1 | grep -a "RESULT\|Error"
  SCIMBA_BACKEND=torch SCIMBA_TORCH_COMPILE=off N_CELLS=$n $PY $SCRIPT 2>&1 | grep -a "RESULT\|Error"
  SCIMBA_BACKEND=torch SCIMBA_TORCH_COMPILE=on N_CELLS=$n $PY $SCRIPT 2>&1 | grep -a "RESULT\|Error"
done
