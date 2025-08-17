import numpy as np
import matplotlib.pyplot as plt
import xraylib as xr

# ----------------------------
# Data from the image (µm)
# ----------------------------
# Element properties (density in g/cm^3; A not used by the math here, but kept for completeness)
ELEMENTS = {
    "V":  {"Z": 23, "rho": 6.11,  "A": 50.9415, "name": "Vanadium"},
    "Fe": {"Z": 26, "rho": 7.874, "A": 55.845,  "name": "Iron"},
    "Co": {"Z": 27, "rho": 8.90,  "A": 58.933,  "name": "Cobalt"},
    "Zn": {"Z": 30, "rho": 7.14,  "A": 65.38,   "name": "Zinc"},
    "Nb": {"Z": 41, "rho": 8.57,  "A": 92.906,  "name": "Niobium"},
    "Mo": {"Z": 42, "rho":10.28,  "A": 95.95,   "name": "Molybdenum"},
    "Pd": {"Z": 46, "rho":12.023, "A":106.42,   "name": "Palladium"},
    "Sn": {"Z": 50, "rho": 7.31,  "A":118.71,   "name": "Tin"},
    "Gd": {"Z": 64, "rho": 7.90,  "A":157.25,   "name": "Gadolinium"},
    "Bi": {"Z": 83, "rho": 9.78,  "A":208.98,   "name": "Bismuth"},
    "Ni": {"Z": 28, "rho": 8.908, "A": 58.693,  "name": "Nickel"},
    "Ta": {"Z": 73, "rho":16.69,  "A":180.95,   "name": "Tantalum"},
    "W":  {"Z": 74, "rho":19.25,  "A":183.84,   "name": "Tungsten"},
}

# Unique filter options seen in the image (label -> (element key, thickness_µm))
# (Many tiles in the image repeat; listing each unique material/thickness once is enough.)
FILTERS = {
    "V 10.8µm":   ("V",  10.8),
    "Fe 6.4µm":   ("Fe",  6.4),
    "Co 5.3µm":   ("Co",  5.3),
    "Zn 4.7µm":   ("Zn",  4.7),
    "Nb 125µm":   ("Nb", 125.0),
    "Mo 100µm":   ("Mo", 100.0),
    "Pd 69µm":    ("Pd",  69.0),
    "Sn 87µm":    ("Sn",  87.0),
    "Gd 561µm":   ("Gd", 561.0),
    "Gd 1170µm":  ("Gd",1170.0),
    "Gd 2115.6µm":("Gd",2115.6),
    "Bi 80µm":    ("Bi",  80.0),
    "Bi 100µm":   ("Bi", 100.0),
    "Bi 800µm":   ("Bi", 800.0),
    "Bi 900µm":   ("Bi", 900.0),
    "Ni 150µm":   ("Ni", 150.0),
    "Ni 2000µm":  ("Ni",2000.0),
    "Ni 3000µm":  ("Ni",3000.0),
    "Ta 51µm":    ("Ta",  51.0),
    "Ta 400µm":   ("Ta", 400.0),
    "Ta 800µm":   ("Ta", 800.0),
    "Ta 2040µm":  ("Ta",2040.0),
    "W 2040µm":   ("W", 2040.0),
}

class FilterPack:
    def __init__(self, energies_keV):
        self.E_keV = np.asarray(energies_keV)

    def single_element(self, Z, density, t_um, weight_fraction=1.0, A_g_mol=0.0):
        # Beer–Lambert with mass attenuation coefficient from xraylib (cm^2/g)
        t_cm = t_um * 1e-4
        mu_over_rho = np.array([xr.CS_Photo(int(Z), float(E)) for E in self.E_keV])  # cm^2/g
        mu = density * weight_fraction * mu_over_rho  # cm^-1
        return np.exp(-mu * t_cm)

    def transmission_for(self, element_key, t_um):
        e = ELEMENTS[element_key]
        return self.single_element(e["Z"], e["rho"], t_um, 1.0, e["A"])

if __name__ == "__main__":
    # Energy grid
    ENERGIES = np.linspace(0.1, 300, 20000)

    fp = FilterPack(ENERGIES)

    # Compute transmissions for all filters from the image
    transmissions = {}
    for label, (ekey, t_um) in FILTERS.items():
        transmissions[label] = fp.transmission_for(ekey, t_um)

    # Plot them all (can be busy — comment out some if you like)
    fig, ax = plt.subplots(figsize=(10, 7), dpi=120)
    for label, T in transmissions.items():
        ax.plot(ENERGIES, T, label=label)
    ax.set_xlabel("Photon Energy (keV)")
    ax.set_ylabel("Transmission Fraction")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("Transmission_from_image_filters.png", bbox_inches="tight")
    print("Saved: Transmission_from_image_filters.png")
