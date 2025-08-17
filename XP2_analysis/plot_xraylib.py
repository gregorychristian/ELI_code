
import xraylib
import numpy as np
import matplotlib.pyplot as plt
plt.rc('text', usetex=True)
plt.rc('font', family='serif')

r_e = xraylib.R_E*1e2      # Classical electron radius in cm
N_A = xraylib.AVOGNUM*1e24  # Avogadro's number (atoms per mol)

def compute_delta_beta(composition, density, energies):
    """
    Compute δ(E) and β(E) for a material given its composition, density, and energy range.
    Parameters:
        composition: list of (Z, weight_fraction, atomic_mass) for each element
        density: material density in g/cm^3
        energies: array-like of photon energies in keV
    Returns:
        results: Tuple of (δ(E), β(E)) nd arrays
    """
    energies = np.asarray(energies, dtype=float)
    delta_vals = np.zeros_like(energies)
    beta_vals = np.zeros_like(energies)
    
    # Ensure weight fractions sum to 1 (if not, you may normalize or warn)
    total_w = sum([w for (_, w, _) in composition])
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError("Weight fractions do not sum to 1. Got total = {:.3f}".format(total_w))
    
    # Precompute atomic scattering factor and cross-section for each element at each energy
    # (We will loop over energies; xraylib functions expect scalar energy input)
    for i, E in enumerate(energies):
        # Convert photon energy (keV) to wavelength (cm)
        wavelength_cm = 1.23984 * 1e-7 / E   # convert Å to cm by *1e-8
        
        # Initialize summations for this energy
        sum_delta = 0.0
        sum_beta = 0.0
        
        for (Z, w, A) in composition:
            # Real part of anomalous scattering factor f' for element Z at energy E
            f1 = xraylib.Fi(Z, E)             # dimensionless (in electrons)
            # Photoionization cross-section for element Z at energy E
            sigma_cm2 = xraylib.CSb_Photo(Z, E)*1e-24
            
            # Add this element's contribution to the sums
            sum_delta += w * (Z + f1) / A
            sum_beta  += w * sigma_cm2 / A
        
        # Compute δ and β using the formulas
        delta_E = (r_e * N_A * (wavelength_cm**2) * density / (2 * np.pi)) * sum_delta
        beta_E  = N_A * density * sum_beta * (wavelength_cm/(4*np.pi))
        delta_vals[i] = delta_E
        beta_vals[i] = beta_E
    
    # Stack results into a 2-column array: [δ, β] for each energy (index aligns with energies array)
    
    return (delta_vals, beta_vals)


def plotter(title, photon_energies, delta, beta):
    fig, ax1 = plt.subplots()

    # Plot data for the left y-axis
    color1 = 'tab:blue'
    ax1.set_xlabel('Photon-energy in kev')
    ax1.set_ylabel(r'$\delta$', color=color1)
    ax1.plot(photon_energies, delta, color=color1, marker='o', label='delta')
    ax1.tick_params(axis='y', labelcolor=color1)

    # Create a second y-axis sharing the same x-axis
    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.set_ylabel(r'$\beta$', color=color2)
    ax2.plot(photon_energies, beta, color=color2, marker='s', label='beta')
    ax2.tick_params(axis='y', labelcolor=color2)

    plt.title(title)
    plt.show()



# Alpha and beta for unionized "cold matter" polystrene and deuterium
poly_H = (1, 0.077418, 1.00784)
poly_C = (6, 0.922582, 12.011)
photon_energies = np.linspace(0.1, 20, 50)
kev_1_photon_energies = np.linspace(0.105, 1, 70)
DD = (1, 1, 2)
poly_delta, poly_beta =  compute_delta_beta([poly_H, poly_C], 1.1, photon_energies)
DD_delta, DD_beta =  compute_delta_beta([DD], 0.0178, photon_energies)
kev_1_poly_delta, kev_1_poly_beta =  compute_delta_beta([poly_H, poly_C], 1.1, kev_1_photon_energies)
kev_1_DD_delta, kev_1_DD_beta =  compute_delta_beta([DD], 0.0178, kev_1_photon_energies)
al = (13 , 1.0, 27)
kev_1_al_delta, kev_1_al_beta =  compute_delta_beta([al], 2.7, kev_1_photon_energies)
al_delta, al_beta =  compute_delta_beta([al], 2.7, photon_energies)

plotter('Aluminium complex refractive index', kev_1_photon_energies, kev_1_al_delta, kev_1_al_beta)