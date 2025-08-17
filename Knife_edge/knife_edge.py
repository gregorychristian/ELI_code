import numpy as np
from numpy.linalg import solve
from scipy.constants import h, c, electron_volt
from scipy import special
from scipy.interpolate import interp1d
import os # Imported for path joining
import matplotlib.pyplot as plt
import xraylib
from scipy.ndimage import convolve1d
import h5py
class Knife_Edge():
    """
    A class that calculates the knife edge from an ideal point source
    """
    def __init__(self, kev, d, composition, rho, t, R_1, R_2):
        self.M = (R_1 + R_2)/R_1
        print(f"The magnification is: {self.M}")
        wavelength = Knife_Edge.kev_to_wavelength(kev)
        self.k = 2*np.pi/wavelength
        self.z_eff = 1/(1/R_1 + 1/R_2)
        fresnel = d**2/(wavelength*self.z_eff)
        self.mat_delta , self.mat_beta= Knife_Edge.compute_delta_beta(composition, rho, np.array([kev]), t)
        print(f"The Fresnel Number is: {fresnel}")



    @staticmethod   
    def compute_delta_beta(composition, density, energies, t):
        """
        Compute delta and beta for a material using SI units.

        This function calculates the components of the complex refractive index
        (n = 1 - delta + i*beta) for a given material composition and a range
        of energies. It uses the xraylib library for atomic form factors and
        photoelectric cross-sections.

        Args:
            composition (np.ndarray):
                A 1D NumPy array where each row represents an element in the
                material. The columns are:
                - Column 0: Atomic number (Z)
                - Column 1: Weight fraction (w)
                - Column 2: Atomic mass in g/mol (A_g_mol)
            density (float):
                The density of the material in g/cm^3.
            energies (np.ndarray):
                A 1D NumPy array of photon energies in keV.

        Returns:
            tuple[np.ndarray, np.ndarray]:
                A tuple containing two 1D NumPy arrays:
                - delta_vals: The calculated delta values for each energy.
                - beta_vals: The calculated beta values for each energy.
        """
        # Define physical constants in SI-compatible units (cm, g, s)
        PI = np.pi
        R_E = 2.8179403262e-13  # Classical electron radius (cm)
        N_A = 6.02214076e23      # Avogadro's number (mol^-1)
        HC_KEV_CM = 1.23984198e-7 # hc conversion factor (keV*cm)
        HIGH_ATTENUATION = 1.0e30

        # Initialize output arrays
        delta_vals = np.zeros_like(energies, dtype=float)
        beta_vals = np.zeros_like(energies, dtype=float)

        # Loop over each energy value
        for i, E_keV in enumerate(energies):
            try:
                # Calculate wavelength in cm
                wavelength_cm = HC_KEV_CM / E_keV

                sum_delta = 0.0
                sum_beta = 0.0

                # Loop over each element in the composition

                Z = int(composition[0])
                w = composition[1]
                A_g_mol = composition[2]

                # Get real part of the atomic form factor using xraylib
                # xraylib.Fi raises a ValueError on failure
                f1 = xraylib.Fi(Z, float(E_keV))

                # Get photoelectric cross-section in cm^2/atom
                # xraylib.CS_Photo raises a ValueError on failure
                sigma_cm2 = xraylib.CS_Photo(Z, float(E_keV))

                # Accumulate sums based on material composition
                sum_delta += w * (Z + f1) / A_g_mol
                sum_beta += w * sigma_cm2

                # If the inner loop completed without errors, calculate final values
                delta_vals[i] = (R_E * N_A * (wavelength_cm**2) * density / (2.0 * PI)) * sum_delta
                beta_vals[i] = (density * sum_beta * wavelength_cm / (4.0 * PI))

            except ValueError as e:
                # An error occurred in one of the xraylib calls (e.g., energy out of range)
                print(f"Warning: Could not calculate for energy {E_keV:.2f} keV. {e}")
                delta_vals[i] = 0.0
                beta_vals[i] = HIGH_ATTENUATION

        return delta_vals*100*t, beta_vals*100*t
    @staticmethod
    def kev_to_wavelength(kev):
        energy_joules = 1e3*kev * electron_volt
        return h * c / energy_joules

    def knife_edge_field(self, x):
        """Complex field for a knife-edge with left-side amplitude A and right-side 1."""
        xi = np.sqrt(self.k/(2*self.z_eff)) * (x / self.M)
        arg = np.exp(-1j*np.pi/4) * xi
        B = np.sqrt(np.pi)/(2*np.sqrt(self.k/(2*self.z_eff)))
        A = np.exp(-1j*self.k*(self.mat_delta[0] - 1j * self.mat_beta[0]))
        return  ((1 + A) + (1 - A) * special.erf(arg))*B
    def read_pic_rad(self):
        """
        Reads on-axis spectral data from the specified HDF5 file.
        """
        if not os.path.exists(self.filepath):
            print(f"Error: File not found at '{self.filepath}'")
            return False

        try:
            with h5py.File(self.filepath, 'r') as hf:
                if 'hf_keV' not in hf or 'ph_mrad2_BW___0.00mrad' not in hf:
                    print("Error: Required datasets not found in the HDF5 file.")
                    return False
                
                self.photon_energy = hf['hf_keV'][:]
                self.fluences = np.array([hf['ph_mrad2_BW___0.00mrad'][:], hf['ph_mrad2_BW___3.75mrad'][:], hf['ph_mrad2_BW___7.50mrad'][:], hf['ph_mrad2_BW___11.25mrad'][:],hf['ph_mrad2_BW___15.00mrad'][:]])
            
            return True
        except Exception as e:
            print(f"An error occurred while reading '{self.filepath}': {e}")
            return False

if __name__ == "__main__":
    # Calculating fresnel number
    # Try nanometer resolution
    D = 7e-6
    KEV = 5
    R_1 = 0.2
    R_2 = 1.6
    # Extent of x-ray cam in meters
    # Composition of silicone wedge
    SI_COMP = np.array([14.0, 1.0, 28.1])
    SI_RHO = 2.33
    SI_T = 2e-3
    M = (R_2 + R_1)/R_1
    EXTENT = (0.0002, 0.02)
    knife = Knife_Edge(KEV, D, SI_COMP, SI_RHO, SI_T, R_1, R_2)
    x = np.linspace(-EXTENT[0], EXTENT[0], 20000)
    sigma = 1e-6
    plane_knife = knife.knife_edge_field(x)
    dx = x[1] - x[0]

    # Source-size blur mapped to detector:
    sigma_eff = M * sigma            # if your sigma is a source-plane std dev

    # Build a compact, centered kernel covering ~±4–6 σ
    half_width = int(np.ceil(6 * sigma_eff / dx))   # 6σ is plenty
    kgrid = np.arange(-half_width, half_width + 1) * dx

    g = np.exp(-0.5 * (kgrid / sigma_eff)**2)
    g /= g.sum()                     # <-- CRITICAL: normalize!

    # Convolve; use constant padding that matches the physical "dark" side
    conv_plane_knife = convolve1d(plane_knife, g, mode='nearest', cval=0.0)
    # scale by dx because integral ≈ sum * dx
    #plane_knife = conv_plane_knife
    # Taking the convolution for the point spread function on the detector
    LANEX_ENERGY_KEV = np.array([8, 17.5, 30, 50, 70])
    LANEX_FWHM_UM = np.array([4, 5, 6.4, 9, 12])*2

    # Interpolate to find FWHM in micrometers for the given KEV
    lanex_fwhm_um = np.interp(KEV, LANEX_ENERGY_KEV, LANEX_FWHM_UM)

    # Convert FWHM from micrometers to meters
    lanex_fwhm_m = lanex_fwhm_um * 1e-6

    # Convert FWHM to sigma (standard deviation)
    sigma = lanex_fwhm_m / (2 * np.sqrt(2 * np.log(2)))

    # --- CORRECTED PSF AND CONVOLUTION ---

    # 1. Create the Gaussian PSF kernel using the spatial coordinate 'x'
    psf_kernel = np.exp(-x**2 / (2 * sigma**2))

    # 2. Normalize the kernel so its sum is 1
    psf_kernel /= np.sum(psf_kernel)

    # 3. Get the intensity of the ideal knife-edge image
    ideal_image = np.abs(plane_knife)**2

    
    # 4. Convolve the ideal image with the PSF kernel
    #detector_image = convolve1d(ideal_image, psf_kernel, mode='nearest')
    detector_image = ideal_image
    #detector_image = convolve1d(ideal_image, g, mode='constant', cval=0.0)
    # --- Plotting ---
    plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "text.latex.preamble": r"\usepackage{amsmath}",
    })
    fig, ax = plt.subplots()
    ax.plot(x, detector_image)

    #ax.plot(kgrid, g)
    ax.set_title(r"Knife-Edge Profile (point source 5 Kev)")
    ax.set_xlabel("Position (m)")
    ax.set_ylabel("Intensity")
    plt.show()
    
    #point_knife = knife.analytic_point()


