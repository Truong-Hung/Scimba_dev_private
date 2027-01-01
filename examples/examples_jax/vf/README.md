# Elliptic problems, finite volumes

Cell-centred finite volumes for stationary diffusion: `EllipticFVScheme` with the two-point flux `TPFADiffusionFlux`, solved densely (autodiff Jacobian) and matrix-free (Krylov with the finite-volume point-Jacobi preconditioner `FVJacobiPreconditioner`).

| file | problem | discretisation | solver | checks |
|---|---|---|---|---|
| `elliptic_1d.py` | $-u''=1$ on $[0,1]$ | P0 cells, two-point flux | dense solve, Krylov + point Jacobi | mesh convergence |
| `elliptic_2d.py` | $-\Delta u=f$, manufactured $u=x(1-x)y(1-y)$ | P0 cells, two-point flux | dense solve, Krylov + point Jacobi | error field, mesh convergence |

The hyperbolic examples (Burgers, Euler, transport) are in the `hyperbolic` tab.
