# physical_models/conservative_pde: design notes

Docstrings say what a PDE computes; this file says why it is written that way.

## Why this folder (2026-10-17)

- The concrete `AbstractConservativePDE`s, as `classical_weakform/` holds the
  concrete `AbstractWeakForm`s. `EulerPDE` used to sit in
  `classical_weakform/euler_weak_form.py`, but it is no weak form. The generic
  `ConservationLawPDE` (pointwise flux) stays next to the abstract class, in
  `abstract_conservative_pde.py`.

## Euler (`euler.py`)

- `EulerPDE`, `IsentropicEulerPDE` and `LinearizedEulerPDE` subclass
  `ConservationLawPDE` and override its `flux(w)`: the parameters (`gamma`)
  are attributes, so no closure is stored in the `aux_data` (a fresh lambda
  per instance would make two identical PDEs compare unequal). Rebasing
  `EulerPDE` on it left the flux tensors bitwise identical (same 200-state
  check as below).

- `EulerPDE` is the conservative counterpart of `EulerWeakForm1D` for the
  finite-volume schemes. The assembly contracts the flux tensor with each
  face normal (`F(w) @ n`, see `_normal_physical_flux`), and the FV numerical
  fluxes are written in the frame of that normal: that is what makes the same
  objects serve a 1D shock tube and a 2D explosion. `reflect` (for `Wall`)
  keeps density and energy and reverses the normal momentum.
- `RadialEulerPDE` moved here from the cylindrical-explosion example
  (2026-10-17). Its geometric source is now `(radial_flux << u) / radius`:
  it was `lambda scheme, x: ... / x[0]`, FV-only. Dividing (not multiplying
  by `1/r`) keeps the FV radial reference bitwise identical.
- `construct_F` composes the flux with the state,
  `(lambda w: euler_flux_tensor(w, gamma)) << u` (2026-10-17). It used to be
  `lambda scheme, x: euler_flux_tensor(u(scheme, x), gamma)`, which only
  accepted FV states of `x` alone: a PINN network of `(t, x)` could not use
  it. The composition keeps the state's signature, so the same object serves
  the FV schemes, `HyperbolicFluxDG` and `ConservationLawND`. Checked: old and
  new flux tensors bitwise identical on 200 random states, in 1D and 2D; the
  PINN residual vanishes on a contact wave (`test_conservation_law.py`).

## Shallow water (`shallow_water.py`, 2026-10-17)

- `ShallowWaterPDE(dim, gravity, bathymetry, args)`, 1D or 2D: the physics of
  the DG shallow-water weak forms, which wrap it. The bathymetry source
  `g h grad Z` is its reaction (`R` depends on `h`); the `h` component of `R`
  is a zero, so the generic weak form adds `0 * v_h`, exactly zero.
- The flux and the source repeat the old weak forms' arithmetic operation for
  operation (`q * (q / h) + 0.5 g (h h)`), which keeps them bitwise identical.
- `bathymetry` and `args` keep their leading underscores and their contract
  (`args` as arrays, not a closure: see `classical_weakform/NOTES.md`).
