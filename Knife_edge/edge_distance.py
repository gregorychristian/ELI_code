import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import h, c, electron_volt

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "text.latex.preamble": r"\usepackage{amsmath}",
})

def f_of_R(R, d2, L, lam):
    return -R**2 + L*R - L*d2/lam

def kev_to_wavelength(kev):
    energy_joules = 1e3*kev * electron_volt
    return h * c / energy_joules

L, lam = 1.8, kev_to_wavelength(10)
R = np.linspace(0.2, 1.8, 400)

# Range of d^2
d2_min, d2_max = 21e-12, 6e-11

# Compute bounds
f_min = f_of_R(R, d2_max, L, lam)   # more negative shift
f_max = f_of_R(R, d2_min, L, lam)   # less negative shift

fig, ax = plt.subplots(figsize=(7,5))

# Shade between the curves
ax.fill_between(R, f_min, f_max, color="C0", alpha=0.3,
                label=rf"$2 \times 10^{{-11}} \leq d^2 \leq 6 \times 10^{{-11}}$")

# Optionally, plot bounding curves
ax.plot(R, f_min, color="C0", linestyle="--", linewidth=1)
ax.plot(R, f_max, color="C0", linestyle="--", linewidth=1)

ax.set_xlabel(r"$R$")
ax.set_ylabel(r"$f(R) = -R^2 + LR - \dfrac{d^2 L }{\lambda}$")
ax.set_title(r"$f(R)$ for a range of $d^2$")
ax.legend()
ax.grid(True, linestyle=":")
fig.tight_layout()
plt.show()
