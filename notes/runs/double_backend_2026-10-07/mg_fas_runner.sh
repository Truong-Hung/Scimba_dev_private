#!/bin/bash
# Larger multigrid / FAS cases, every mode, one after the other.
# Usage: mg_fas_runner.sh MODE...   (MODE: jax | torch-eager | torch-on)
cd "$(dirname "$0")/../../.."
CASES=(
  "newton-mg fem-lagrange 32 3" "newton-mg fem-lagrange 64 4" "newton-mg fem-lagrange 128 4"
  "fas fem-lagrange 32 3" "fas fem-lagrange 64 4" "fas fem-lagrange 128 4"
  "newton-mg dg-lagrange 16 3" "newton-mg dg-lagrange 32 3" "newton-mg dg-lagrange 64 4"
)
export MPLBACKEND=Agg
for mode in "$@"; do
  case $mode in
    jax) export SCIMBA_BACKEND=jax ;;
    torch-eager) export SCIMBA_BACKEND=torch SCIMBA_TORCH_COMPILE=off ;;
    torch-on) export SCIMBA_BACKEND=torch SCIMBA_TORCH_COMPILE=on ;;
  esac
  for c in "${CASES[@]}"; do
    out=$(timeout 1800 .venv/bin/python notes/runs/double_backend_2026-10-07/mg_fas_compare.py $c 2>&1)
    rc=$?
    line=$(echo "$out" | grep -a "ndof=")
    [ -z "$line" ] && line="$c $mode FAILED rc=$rc: $(echo "$out" | grep -a "Error" | tail -1)"
    echo "$line"
  done
done
