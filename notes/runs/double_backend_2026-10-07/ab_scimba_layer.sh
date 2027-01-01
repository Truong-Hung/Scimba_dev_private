#!/bin/bash
# Original example against its scimba copy on JAX, interleaved: is the layer free?
cd "$(dirname "$0")/../../.."
E=examples/examples_jax
export MPLBACKEND=Agg SCIMBA_BACKEND=jax
for f in "$E/fem/solve/classical_approach/laplacian/solve_2d_laplacian" \
         "$E/dg/classical_approach/laplacian/solve_2d_laplacian_boundary_conditions" \
         "$E/vf/elliptic_2d" \
         "$E/pinns/stationary_pdes/elliptic_pdes/laplacian_2d_disk_parametric_dirichlet_neumann"; do
  for rep in 1 2 3 4 5; do
    for v in "" "__scimba"; do
      s=$(python3 -c 'import time; print(time.time())')
      .venv/bin/python "$f$v.py" > /dev/null 2>&1
      e=$(python3 -c 'import time; print(time.time())')
      printf "%s %-9s %6.2f\n" "$(basename $f)" "${v:-orig}" "$(python3 -c "print($e - $s)")"
    done
  done
done
