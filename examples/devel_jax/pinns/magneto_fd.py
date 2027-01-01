from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

# =====================================================
# 1. PARAMÈTRES
# =====================================================
Bc = 1.0
mu = 1.01
C = Bc / mu

N = 101  # Points par dimension (bords compris)
x = np.linspace(0, 1, N)
y = np.linspace(0, 1, N)
X, Y = np.meshgrid(x, y, indexing="ij")
h = x[1] - x[0]

# =====================================================
# 2. LIFTING w (identique)
# =====================================================
w = np.zeros_like(X)
w = np.where(Y > 0.6, -C * (Y - 0.6), w)
w = np.where(Y < 0.3, C * (0.3 - Y), w)

# Condition de Dirichlet sur le bord extérieur (on suppose u=0)
g = -w

# =====================================================
# 3. CONSTRUCTION DU SYSTÈME LINÉAIRE A v = b
#    (points intérieurs uniquement)
# =====================================================
N_inner = N - 2
total = N_inner * N_inner

# --- Matrice A (convention -Δ : diag = +4/h², hors-diag = -1/h²) ---
main_diag = 4.0 * np.ones(total) / h**2

# Off-diagonal en y (±1) : voisins (i,j) ↔ (i,j±1).
# On annule les fausses connexions de fin de ligne : (i, N_inner-1) ↔ (i+1, 0).
off_diag_y = -1.0 * np.ones(total - 1) / h**2
off_diag_y[N_inner - 1 :: N_inner] = 0.0  # supprime le wrap-around

# Off-diagonal en x (±N_inner) : voisins (i,j) ↔ (i±1,j), pas de wrap-around.
off_diag_x = -1.0 * np.ones(total - N_inner) / h**2

diagonals = [main_diag, off_diag_y, off_diag_y, off_diag_x, off_diag_x]
offsets = [0, 1, -1, N_inner, -N_inner]
A = diags(diagonals, offsets, shape=(total, total), format="csr")

# --- Second membre b ---
# Convention : A = -Δ → contribution du voisin de bord = +g_voisin / h²
# (le terme -1/h² * g_bord passe à droite avec signe opposé : +g_bord/h²)
b = np.zeros(total)

g_left = g[0, 1:-1]  # x=0,  j intérieur → points (i=0, j)
g_right = g[-1, 1:-1]  # x=1,  j intérieur → points (i=N_inner-1, j)
g_bottom = g[1:-1, 0]  # y=0,  i intérieur → points (i, j=0)
g_top = g[1:-1, -1]  # y=1,  i intérieur → points (i, j=N_inner-1)

b[0:N_inner] += g_left / h**2
b[(N_inner - 1) * N_inner : N_inner * N_inner] += g_right / h**2
b[0 : N_inner * N_inner : N_inner] += g_bottom / h**2
b[N_inner - 1 : N_inner * N_inner : N_inner] += g_top / h**2

# =====================================================
# 4. RÉSOLUTION DIRECTE (SPARSE LU)
# =====================================================
print("Résolution du système A v = b par solveur direct (spsolve)...")
v_flat = spsolve(A, b)
print("✅ Résolution terminée.")

# --- Reconstruction de v sur la grille complète ---
v = v_flat.reshape((N_inner, N_inner))
v_full = np.zeros((N, N))
v_full[1:-1, 1:-1] = v
# Appliquer les conditions de Dirichlet sur le bord
v_full[0, :] = g[0, :]
v_full[-1, :] = g[-1, :]
v_full[:, 0] = g[:, 0]
v_full[:, -1] = g[:, -1]

# =====================================================
# 5. SOLUTION FINALE u = v + w
# =====================================================
u = v_full + w

# =====================================================
# 6. VISUALISATION
# =====================================================

x0_m, x1_m = 0.3, 0.5
y0_m, y1_m = 0.3, 0.6


def add_magnet_rect(ax, edgecolor="white"):
    rect = plt.Rectangle(
        (x0_m, y0_m),
        x1_m - x0_m,
        y1_m - y0_m,
        fill=False,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(rect)


LEVELS = 40
CMAP = "jet"

# ── u, v, w côte à côte ───────────────────────────────────────────────────────
fig, axs = plt.subplots(1, 3, figsize=(18, 5))
for ax, field, title in zip(
    axs,
    (u, v_full, w),
    ("Solution $u = v + w$", "Partie harmonique $v$", "Lifting $w$"),
):
    cf = ax.contourf(X, Y, field, levels=LEVELS, cmap=CMAP)
    ax.contour(X, Y, field, levels=LEVELS, colors="k", linewidths=0.3)
    fig.colorbar(cf, ax=ax)
    add_magnet_rect(ax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

plt.tight_layout()

# ── champ physique seul ───────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(6, 5))
cf2 = ax2.contourf(X, Y, u, levels=LEVELS, cmap=CMAP)
ax2.contour(X, Y, u, levels=LEVELS, colors="k", linewidths=0.3)
fig2.colorbar(cf2, ax=ax2)
add_magnet_rect(ax2)
ax2.set_title("FD lifting — champ physique $u$")
ax2.set_xlabel("x")
ax2.set_ylabel("y")
ax2.set_aspect("equal")
plt.tight_layout()

# ── Validation vs CSV ─────────────────────────────────────────────────────────
csv_path = Path(__file__).parent / "Magneto_bi_validation.csv"
if csv_path.exists():
    data_val = np.genfromtxt(csv_path, delimiter=";", skip_header=1)
    x_val = data_val[:, 0]
    y_val = data_val[:, 1]
    A_ref = data_val[:, 2]

    # Interpolation bilinéaire sur la grille FD
    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator((x, y), u, method="linear")
    u_val = interp(np.stack([x_val, y_val], axis=-1))

    err = u_val - A_ref
    err_abs = np.abs(err)
    l2_err = float(np.sqrt(np.mean(err**2)))
    l2_ref = float(np.sqrt(np.mean(A_ref**2)))
    l2_rel = l2_err / l2_ref
    linf_err = float(np.max(err_abs))
    linf_rel = linf_err / float(np.max(np.abs(A_ref)))
    print(
        f"\nValidation CSV → L2={l2_err:.3e}  L2_rel={l2_rel:.3e}  "
        f"Linf={linf_err:.3e}  Linf_rel={linf_rel:.3e}"
    )

    sort_idx = np.argsort(x_val)
    x_s, y_s = x_val[sort_idx], y_val[sort_idx]
    A_s = A_ref[sort_idx]
    u_s = u_val[sort_idx]
    err_s = err_abs[sort_idx]

    fig3, axs3 = plt.subplots(1, 3, figsize=(18, 5))
    sc0 = axs3[0].scatter(x_s, y_s, c=A_s, cmap=CMAP, s=1)
    fig3.colorbar(sc0, ax=axs3[0])
    axs3[0].set_title("Référence CSV")

    sc1 = axs3[1].scatter(
        x_s, y_s, c=u_s, cmap=CMAP, s=1, vmin=A_s.min(), vmax=A_s.max()
    )
    fig3.colorbar(sc1, ax=axs3[1])
    axs3[1].set_title("FD lifting")

    vmax_err = float(np.percentile(err_abs, 99))
    sc2 = axs3[2].scatter(x_s, y_s, c=err_s, cmap="hot_r", s=1, vmin=0, vmax=vmax_err)
    fig3.colorbar(sc2, ax=axs3[2])
    axs3[2].set_title(f"|FD − ref|  L2_rel={l2_rel:.2e}")

    for ax in axs3:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        rect = plt.Rectangle(
            (x0_m, y0_m),
            x1_m - x0_m,
            y1_m - y0_m,
            fill=False,
            edgecolor="white",
            linewidth=1.5,
        )
        ax.add_patch(rect)

    plt.suptitle("FD lifting vs CSV — magnétostatique 2 matériaux", fontsize=12)
    plt.tight_layout()

# ── Coupe verticale à x = 0.4 ────────────────────────────────────────────────
idx_x = np.argmin(np.abs(x - 0.4))
fig4, ax4 = plt.subplots(figsize=(7, 4))
ax4.plot(y, u[idx_x, :], label="$u$(x=0.4, y)")
ax4.axvline(y0_m, color="r", linestyle="--", label="interface")
ax4.axvline(y1_m, color="r", linestyle="--")
ax4.set_xlabel("y")
ax4.set_ylabel("$u$")
ax4.set_title("Coupe verticale à $x = 0.4$")
ax4.legend()
ax4.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()
print("✅ Code terminé.")
