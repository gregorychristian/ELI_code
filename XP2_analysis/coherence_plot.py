import numpy as np
import matplotlib.pyplot as plt

def calculate_coherence_length(u, wavelength, source_size):
    """
    Calculates the transverse coherence length.

    Args:
        u (float or np.ndarray): Source-to-sample distance in meters.
        wavelength (float): Wavelength of the photons in meters.
        source_size (float): The size of the source (w_x,y) in meters.

    Returns:
        float or np.ndarray: The transverse coherence length (Lc) in meters.
    """
    return (wavelength * u) / (2 * np.pi * source_size)

def main():
    """
    Main function to calculate, plot, and analyze the coherence length.
    """
    # --- Constants and Parameters ---
    photon_energy_keV = 20.0  # Photon energy in keV
    source_size_microns = 1.0 # Source size (w_x,y) in microns

    # Physical constants
    h = 6.626e-34  # Planck's constant in J*s
    c = 3.0e8      # Speed of light in m/s
    eV_to_J = 1.602e-19 # Conversion factor from eV to Joules

    # --- Calculations ---
    # 1. Convert units to SI (meters, Joules)
    photon_energy_J = photon_energy_keV * 1000 * eV_to_J
    source_size_m = source_size_microns * 1e-6

    # 2. Calculate the wavelength of the photons
    wavelength_m = (h * c) / photon_energy_J

    # 3. Define a range of source-to-sample distances (u) to plot
    # Let's plot from 1 cm to 50 cm
    u_values_m = np.linspace(0.01, 0.5, 500)

    # 4. Calculate the coherence length for each distance u
    coherence_lengths_m = calculate_coherence_length(u_values_m, wavelength_m, source_size_m)

    # 5. Calculate the specific distance 'u' for 1-micron resolution
    target_resolution_m = 1.0 * 1e-6
    u_for_micron_resolution = (target_resolution_m * 2 * np.pi * source_size_m) / wavelength_m

    # --- Plotting ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot the relationship, converting lengths to microns for easier interpretation
    ax.plot(u_values_m * 100, coherence_lengths_m * 1e6, label='Coherence Length vs. Distance')

    # Plot the specific point for 1-micron resolution
    ax.plot(u_for_micron_resolution * 100, target_resolution_m * 1e6, 'ro', markersize=8,
            label=f'1 µm Resolution at u = {u_for_micron_resolution*100:.2f} cm')

    # --- Formatting the Plot ---
    ax.set_title(f'Coherence Length vs. Distance for {photon_energy_keV} keV Photons\n(Source Size = {source_size_microns} µm)', fontsize=16)
    ax.set_xlabel('Source-to-Sample Distance, u (cm)', fontsize=12)
    ax.set_ylabel('Coherence Length, Lc (µm)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Add a horizontal line for the 1-micron target resolution
    ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, label='1 µm Target')


    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
