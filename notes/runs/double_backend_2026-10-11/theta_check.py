"""Williamson 2: the effect of theta (1/2 Crank-Nicolson ... 1 implicit Euler) on the error and on its structure.

Same state and same maps as the case-2 example (Schur preconditioner, kept Jacobian), the
geopotential error on a 0.5 degree longitude-latitude grid after 15 days, one panel per theta.

    MPLBACKEND=Agg python theta_check.py [n_cells] [theta ...]

Defaults: C12 and theta = 0.5 0.55 0.6 1.0 (about 40 s per value). Writes ``theta_check.png``
next to this file.
"""

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
# The shallow-water code moved to the scimba-climate-dev repository, next to scimba.
sys.path.insert(0, str(REPO.parent / "scimba-climate-dev" / "src"))
from scimba_climate_jax.shallow_water import discretisations as disc  # noqa: E402
from scimba_climate_jax.shallow_water import williamson as w2  # noqa: E402
from scimba_climate_jax.shallow_water.shallow_water import GH0, SPEED  # noqa: E402

n_cells = int(sys.argv[1]) if len(sys.argv) > 1 else 12
thetas = [float(t) for t in sys.argv[2:]] or [0.5, 0.55, 0.6, 1.0]

lon, lat, points = w2.lonlat_grid(720, 360)
flat = jnp.asarray(points.reshape(-1, 3))
shape = points.shape[:2]
reference = np.asarray(jax.vmap(w2.williamson2_state)(flat)).reshape(shape + (4,))
phi_ref = GH0 * reference[..., 0]
wind_ref = SPEED * w2.zonal_wind(lon, reference[..., 1:])

figure, axes = plt.subplots(1, len(thetas), figsize=(5.5 * len(thetas), 4.2), squeeze=False)
for axis, theta in zip(axes[0], thetas):
    started = time.time()
    scheme, initial, _ = disc.q2_q2_scheme(n_cells, 3600.0, theta=theta, initial=w2.williamson2_state)
    variables, state, seconds, good_day, failed_day = disc.integrate(scheme, initial, 3600.0, 15)
    values = disc.evaluate_state(variables, state, flat).reshape(shape + (4,))
    error = GH0 * values[..., 0] - phi_ref
    wind_error = SPEED * w2.zonal_wind(lon, values[..., 1:]) - wind_ref
    l2, linf = w2.williamson_norms(lat, error, phi_ref)
    wind_l2, wind_linf = w2.williamson_norms(lat, wind_error, wind_ref)
    note = f"  (blew up on day {failed_day}, state of day {good_day})" if failed_day else ""
    print(f"theta {theta}: Phi l2 {l2:.2e} linf {linf:.2e}; wind l2 {wind_l2:.2e} linf {wind_linf:.2e}"
          f"  ({time.time() - started:.0f} s){note}", flush=True)
    limit = np.abs(error).max()
    axis.imshow(error, origin="lower", extent=(-180, 180, -90, 90), aspect="auto", cmap="seismic",
                vmin=-limit, vmax=limit, interpolation="nearest")
    axis.set_title(f"theta {theta}: l2 {l2:.2e}, linf {linf:.2e}")
figure.suptitle(f"C{n_cells}, day 15, geopotential error, Crank-Nicolson to implicit Euler")
path = Path(__file__).with_name("theta_check.png")
figure.savefig(path, dpi=85, bbox_inches="tight")
print(f"figure: {path}")
