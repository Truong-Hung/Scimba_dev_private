# %%

import h5py
import matplotlib.pyplot as plt
import numpy as np

file_name = "data/2STREAM_eps0.1_t10.0_ntime501_Nx1024_Nv512.h5"
data = h5py.File(f"../classical_sl/{file_name}", "r")

fdistribu = data["fdistribu_period"][()]
efield = data["efield_period"][()]
timegrid = data["timegrid"][()]

x_grid = data["xgrid_period"][()]
v_grid = data["vgrid_period"][()]

f_init = fdistribu[+0]
f_final = fdistribu[-1]

T = timegrid[-1]
dt = timegrid[1] - timegrid[0]

# %%

nx = len(x_grid)
dx = x_grid[1] - x_grid[0]
dv = v_grid[1] - v_grid[0]

plt.contourf(x_grid, v_grid, fdistribu[0].T, cmap="turbo", levels=150)
plt.colorbar()
plt.show()

rho = dv * np.sum(fdistribu[0].T, axis=0)

plt.plot(x_grid, rho)
plt.show()

rhok = np.fft.fft(rho)
k = 2 * np.pi * np.fft.fftfreq(nx, d=dx)

Ek = np.zeros_like(rhok, dtype=complex)
nonzero = k != 0
Ek[nonzero] = rhok[nonzero] / (1j * k[nonzero])
E = np.fft.ifft(Ek).real

plt.plot(x_grid, E)
plt.show()

plt.plot(x_grid, np.gradient(E, x_grid))
plt.show()

Phik = np.zeros_like(rhok, dtype=complex)
nonzero = k != 0
Phik[nonzero] = rhok[nonzero] / (-(k[nonzero] ** 2))
Phi = np.fft.ifft(Phik).real

plt.plot(x_grid, Phi)
plt.show()

plt.plot(x_grid, np.gradient(np.gradient(Phi, x_grid), x_grid))
plt.show()

# %%

for i in [0, 10, 20, 25, 30, 35, 40, 45, 50]:
    plt.contourf(x_grid, v_grid, fdistribu[i].T, levels=100, cmap="turbo")
    plt.title(f"f at t={timegrid[i]:.2f}")
    plt.colorbar()
    plt.show()

# %%
