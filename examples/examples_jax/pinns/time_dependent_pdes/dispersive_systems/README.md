# Dispersive equations, PINNs

The Korteweg-De Vries equation with a space-time PINN, periodic by construction.

| file | problem | conditions (BC, IC) | network |
|---|---|---|---|
| `kdv_1d.py` | KdV, $(-1,1)$ periodic | periodic by embedding, weak | MLP, periodic embedding of $x$ |

---

## 1. Korteweg-De Vries

`kdv_1d.py`

**Problem.** $x\in(-1,1)$ periodic, $t\in(0,1)$, $\eta=1$, $\mu=0.022$:

$$
\partial_tu+\eta\,u\,\partial_xu+\mu^2\,\partial_{xxx}u=0,\qquad u(0,x)=\cos(\pi x).
$$

The cosine steepens and breaks into a train of solitary waves.

**Method.**

* `KdV1D` with no boundary residual: the network receives $t$ and 4 periodic features of $x$ (period 2), so the ansatz is periodic by construction.
* Initial condition weak, weight 5; MLP $[16,16,16]$, 6000 interior and 4000 initial points, 700 ENG epochs.

**Results.** None recorded; the solution is plotted as a space-time heat map.

---

## See also

* `../parabolic_pdes/allen_cahn_1d.py`: the same domain with a weak periodic condition.
