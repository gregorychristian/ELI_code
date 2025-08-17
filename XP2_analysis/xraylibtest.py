import xraylib
import numpy as np
from scipy.constants import h, c, electron_volt, Avogadro

def kev_to_wavelength_cm(kev):
    """
    Convert photon energy from keV to wavelength in centimeters.
    """
    energy_joules = kev * 1e3 * electron_volt
    wavelength_m = h * c / energy_joules
    return wavelength_m * 100  # Convert to cm

def compute_delta_beta_both(composition, density, energies):
    """
    Compute δ(E) and β(E) for a material using both the Fii and CS_Photo methods.
    
    Parameters:
        composition: list of (Z, weight_fraction, atomic_mass) for each element
        density: material density in g/cm^3
        energies: array-like of photon energies in keV
        
    Returns:
        (delta, beta_fii, beta_csphoto): tuple of ndarrays for each energy
    """
    energies = np.asarray(energies, dtype=float)
    delta_vals = np.zeros_like(energies)
    beta_fii_vals = np.zeros_like(energies)
    beta_csphoto_vals = np.zeros_like(energies)
    
    r_e = xraylib.R_E * 1e2    # cm
    N_A = Avogadro             # atoms/mol
    
    total_w = sum([w for (_, w, _) in composition])
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError("Weight fractions do not sum to 1. Got total = {:.3f}".format(total_w))
    
    for i, E in enumerate(energies):
        wavelength_cm = kev_to_wavelength_cm(E)
        
        # --- Scattering factor sums for delta and beta (Fii method) ---
        sum_delta = 0.0
        sum_beta_fii = 0.0
        
        # --- Cross-section sum for beta (CS_Photo method) ---
        mu_mass = 0.0  # cm^2/g
        
        for (Z, w, A) in composition:
            f1 = xraylib.Fi(Z, E)              # Real part, dimensionless
            f2 = xraylib.Fii(Z, E) 
            co = xraylib.CS_Photo(Z, E)         # Imaginary part, dimensionless
            sum_delta += w * (Z + f1) / A
            sum_beta_fii += w * f2 / A
            mu_mass += w * co# cm^2/g
        
        # delta (always from scattering factors)
        delta_E = (r_e * N_A * (wavelength_cm ** 2) * density / (2 * np.pi)) * sum_delta
        
        # beta from Fii
        beta_fii_E = (r_e * N_A * (wavelength_cm ** 2) * density / (2 * np.pi)) * sum_beta_fii
        
        # beta from cross-section (photoelectric absorption only)
        mu = mu_mass * density  # 1/cm
        beta_csphoto_E = (mu * wavelength_cm) / (4 * np.pi)
        
        delta_vals[i] = delta_E
        beta_fii_vals[i] = beta_fii_E
        beta_csphoto_vals[i] = beta_csphoto_E
    
    return delta_vals, beta_fii_vals, beta_csphoto_vals

# Example: Pure Al at 15 keV
al = (13, 1.0, 27)
delta, beta_fii, beta_csphoto = compute_delta_beta_both([al], 2.7, [15])

print("delta (F1):     ", delta)
print("beta (Fii):     ", beta_fii)
print("beta (CS_Photo):", beta_csphoto)
