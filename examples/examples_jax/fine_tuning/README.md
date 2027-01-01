# Fine-tuning examples

Pre-train a model once, then adapt it to a new situation by training a few adapter weights only (`fine_tune`, `src/scimba_jax/nonlinear_approximation/fine_tuning/api.py`): LoRA, PiSSA, DoRA and the spectral adapters of the FNO leave the pre-trained weights frozen, `second_order_options("ENG")` gives the damping that second-order optimizers need on adapters, `adapter_summary` prints what is adapted and the gauge of the Gram matrix, `merge_adapters` gives back a classic space. The mathematics is in `src/scimba_jax/nonlinear_approximation/fine_tuning/doc_math/` (pages 1 to 7, English and French).

Every script prints its results (no figure), runs on CPU in float64 with one seed, and is meant to be run alone (`python <script>.py`). The wall times below are those of one run on a laptop CPU (JAX, 1 process, compilation included).

| file | pre-trained | fine-tuned | adapter | wall time |
|---|---|---|---|---|
| `boundary_layer_specialisation.py` | parametric PINN on convection-diffusion with layers of width $\varepsilon \in [0.03, 0.3]$ (ENG) | one thinner layer, $\varepsilon^* = 0.015$ | PiSSA $r = 2$ and $r = 4$ (ENG) | 167 s |
| `parametric_pinn_specialisation.py` | parametric PINN for Poisson with an oscillating solution, $\mu = (k, c, a)$ (ENG) | one value $\mu^*$ (2 cases) | PiSSA $r = 1$ and $r = 4$ (ENG) | 112 s |
| `ode_flow_regime_shift.py` | explicit Euler flow of a pendulum, regime $\mu \in [0.8, 1.2]$, 2 unrolled steps | regime $\mu \in [1.4, 1.8]$, 10 unrolled steps | PiSSA $r = 1, 2, 4, 8$ (ENG) | 57 s |
| `fno_pretrain_then_physics.py` | physics-informed FNO on 128 (source, solution) pairs (data loss, Adam) | one new source, physics loss only | spectral Tucker (ENG, SS-BFGS) | 62 s |
| `api_tour_pinn.py` | PINN for Poisson (Adam) | same problem | PiSSA (SS-BFGS, then ENG) | 8 s |

## Which example to read first

* `api_tour_pinn.py` is a tour of the API on a Poisson PINN: `fine_tune`, the optimizer on the adapter vector only, `adapter_summary`, `merge_adapters`. It is not a use case (same problem before and after), and it is kept because it is the shortest script that runs every call of the package.
* `boundary_layer_specialisation.py` is the use case where pre-training and fine-tuning pay: a PINN from scratch on a thin boundary layer is slow, the specialisation of a pre-trained parametric PINN is not.
* The others are the settings where the adapted weights live in a different object: a parametric PINN (`parametric_pinn_specialisation.py`), an unrolled ODE flow (`ode_flow_regime_shift.py`), a neural operator (`fno_pretrain_then_physics.py`).

A remark on the Poisson-type examples: a PINN from scratch is easy on Poisson problems, so the specialisation there saves little (see the table of `parametric_pinn_specialisation.py` below, where the small PINN from scratch is as good as the adapters). The boundary layer is the case where a PINN from scratch is hard.

## `boundary_layer_specialisation.py`

$-\varepsilon\Delta u + \partial_{x_1} u = f$ on $(-1,1)^2$, $u = 0$ on the boundary (weak), manufactured solution $u = \cos(\pi x_2/2)\, g_\varepsilon(x_1)$ with a layer of width $\varepsilon$ at $x_1 = 1$, parameter $\mu = \log_{10}\varepsilon$. The residual is `GeneralElliptic` (`A`, `b`). Pre-training: MLP $3 \to 32^3 \to 1$ (2273 weights), 500 epochs of ENG on $\varepsilon \in [0.03, 0.3]$ (73 s). Specialisation at $\varepsilon^* = 0.015$ (a layer twice thinner than the thinnest of the range) for 100 epochs of ENG on the same points; the references are all the weights trained and a small non-parametric PINN (957 weights, same ENG) trained from scratch for 100 and for 500 epochs.

Output (relative $L^2$ error at $\varepsilon^*$; the pre-trained parametric network has $6.9 \cdot 10^{-2}$ there and $10^{-3}$ or less inside the range):

```
row                                   n_theta   err @20 ep    err final    run [s]  comp [s]
PiSSA r=2 (layers 1, 2)                   256      7.6e-03      5.0e-04       1.75      0.99
PiSSA r=4 (all layers)                    650      8.8e-04      1.1e-04       3.10      1.04
all weights, same start                  2273      5.8e-04      1.1e-04      15.21      1.25
small PINN from scratch, 100 epochs       957      9.7e-01      9.7e-01       3.75      0.79
small PINN from scratch, 500 epochs       957      9.7e-01      1.3e-04      16.10      0.70
```

In 100 epochs the adapters reach $10^{-4}$ to $5 \cdot 10^{-4}$, as the full fine-tuning does in 5 times the run time; the small PINN from scratch is still at 0.97 after 100 epochs and needs 500 epochs (5 times the epochs and run time of the 650-weight adapters) to reach $1.3 \cdot 10^{-4}$. The pre-training (73 s) is paid once for the whole range. One seed: the epoch at which the scratch network leaves its plateau depends on the seed, so only the order of magnitude counts. Details in `doc_math/07_boundary_layer.html`.

## `parametric_pinn_specialisation.py`

Poisson with the solution $\sin(\pi x_1)\sin(\pi x_2)(1 + a \sin(k\pi(x_1 - c)))$, $\mu = (k, c, a)$; parametric MLP of 2337 weights pre-trained 500 epochs (77 s, error 8.1e-3 on average over 20 random $\mu$), then 100 epochs at two values $\mu^*$ (error of the parametric network before: 6.9e-3 and 2.3e-2). Final errors after 100 epochs:

| row | $\mu^*$ interior: n_theta, error, run time | $\mu^*$ near the edge: n_theta, error, run time |
|---|---|---|
| PiSSA $r=1$ (layers 1, 2) | 128, 7.5e-4, 0.63 s | 128, 1.4e-2, 0.44 s |
| PiSSA $r=4$ (all layers) | 693, 2.1e-4, 1.47 s | 693, 5.1e-4, 1.37 s |
| all weights, same start | 2337, 2.1e-4, 7.98 s | 2337, 3.0e-4, 8.01 s |
| small PINN from scratch | 957, 4.4e-4, 1.63 s | 957, 4.4e-4, 1.64 s |

On Poisson the small PINN from scratch is as accurate as the adapters at the same budget, and the adapters only win on the time to reach $10^{-3}$ at the interior point (0.11 s against 0.65 s); a rank 1 is not enough near the edge of the box. This is why the boundary layer example above exists. Statistics over three seeds: `doc_math/06_parametric_pinn.html`.

## `ode_flow_regime_shift.py`

Explicit Euler flow with an MLP vector field, trained by unrolling on pendulum trajectories. The pre-trained model (regime A, 2 unrolled calls, 590 weights, 4.8 s) has a rollout error 6.2e-2 on regime B; the fine-tuning uses a loss five times more expensive (10 unrolled calls):

```
method                                n_theta      loss  ep<=1e-6  time[s]     error
full retraining from pre-trained          590  4.32e-07        62     11.8  2.98e-04
adapters only (pissa r=1)                  89  6.29e-05      None      3.3  2.48e-03
adapters only (pissa r=2)                 178  6.90e-07        82      4.6  2.87e-04
adapters only (pissa r=4)                 286  1.09e-07        20      6.4  1.38e-04
adapters only (pissa r=8)                 454  1.03e-07        21      8.4  1.33e-04
from scratch                              590  4.64e-07        79     10.0  3.76e-04
pre-trained space untouched: True
```

The adapters of rank 4 and 8 reach the threshold in 20 epochs, against 62 (full) and 79 (scratch), and end at half the error. Details in `doc_math/05_test_cases.html`.

## `fno_pretrain_then_physics.py`

A physics-informed FNO (16 878 weights, sine basis) is pre-trained on 128 (source, solution) pairs of $-\Delta u = f$ (600 Adam epochs), then fine-tuned on ONE new source with the strong residual only (30 epochs, 200 collocation points) through `ContinuousBatchedProjector`, training the 320 spectral Tucker adapters with ENG (`second_order_options("ENG")`) and, for contrast, with SS-BFGS. Two inputs: one out of the distribution (modes 3 to 5) and one in it (modes 1 to 3). The comparison rows (small PINN, FNO from scratch, full fine-tuning with Adam and L-BFGS, other adapters, three seeds) are not run by this script: the numbers of an earlier, longer version (700 s) are in `doc_math/05_test_cases.html` and in `optimizers/doc_math/05_physics_neural_operators.html`; there the ENG rows on the adapters reached machine precision on both inputs, SS-BFGS on the adapters $3 \cdot 10^{-4}$ in distribution and was unreliable out of it, and a PINN from scratch needed about 85 epochs to reach $10^{-2}$ out of distribution.

Output (one run, 62 s wall clock on a laptop CPU with a load average of about 12, so read the times as upper bounds; pre-training 42 s; "time" is the wall clock of the 30 epochs, "compile" the first step):

```
pre-training: 128 PDEs, 600 Adam epochs, 42s, n_theta = 16878
n_theta (active) = 320 of 19256 reals, 4 adapted layer(s), nominal gauge 64

### OUT of distribution (modes (3, 4, 5)), 30 epochs, 200 points
pre-trained FNO error: 1.83e+00
row                        n_theta  compile  time[s]     error
spectral_tucker, ENG           320     1.2s     2.96  9.40e-15
spectral_tucker, SS-BFGS       320     1.7s     1.22  4.43e-01

### IN distribution (modes (1, 2, 3)), 30 epochs, 200 points
pre-trained FNO error: 1.34e-01
row                        n_theta  compile  time[s]     error
spectral_tucker, ENG           320     1.2s     2.80  2.17e-16
spectral_tucker, SS-BFGS       320     1.9s     1.03  3.20e-03

pre-trained FNO untouched: True
merge (OUT, ENG): n_theta 320 -> 16878, error 9.40e-15 vs 9.40e-15
```

ENG reaches machine precision on the single input in 30 epochs (the problem is exactly representable by the sine basis), SS-BFGS does not in that budget. The pre-trained network is not modified by `fine_tune` or `project`, and `merge_adapters` gives back a classic space with the same output.
