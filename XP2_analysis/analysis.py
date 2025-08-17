import numpy as np
from data_reader import DataReader      # Assuming data_reader.py exists
from plotter import Plotter              # Import the new Plotter class
from scipy.constants import h, c, electron_volt
from scipy.signal.windows import tukey # Import the Tukey window
from scipy.interpolate import interp1d
import os # Imported for path joining

class XP2_analysis(Plotter):
    """
    A class for performing analysis on XP2 simulation data, including an
    energy-dependent LANEX scintillator Point Spread Function (PSF).
    """
    # --- Data points for LANEX PSF interpolation ---
    # Based on typical performance data for LANEX Regular screens.
    # Energies are in keV, FWHM is in micrometers (µm).
    _LANEX_ENERGY_KEV = np.array([8, 17.5, 30, 50, 70])
    _LANEX_FWHM_UM = np.array([4, 5, 6.4, 9, 12])

    def __init__(self, ngb, resolx, resoly, std_factor, z, E, a, L, pad, output_path='.', file_prefix='', pic_data_filepath = ''):
        """
        Initializes the analysis object with data grid dimensions and path.
        """
        super().__init__(filepath=pic_data_filepath)
        
        self.ngb = ngb
        self.resolx = resolx
        self.resoly = resoly
        self.output_path = output_path
        self.file_prefix = file_prefix
        self.std_factor = std_factor
        self.L = L
        self.z = z
        self.selected_energies = E
        self.a = a
        self.pad = pad
        self.fluence_grid_list = []
        self.block_index = None
        self.phase_data = None
        self.attenuation_data = None
        self.group_centres = None
        self.U_0_proped = None
        self.spatially_resolved_spectrum = None
        self._phase_filename_base = "_spatially_resolved_c_phase.dat"
        self._attenuation_filename_base = "_spatially_resolved_c_attenuation.dat"
        self._tabular_filename_base = "_spatially_integrated_tabular_spectrum.dat"
        self._spatially_resolved_spectrum_filename_base = "_spatially_resolved_tabular_spectrum.dat"

    def calc_plot_idx(self):
        if self.group_centres is None:
            print("Warning: Group centres not loaded. Cannot calculate plot index.")
            return False
        self.block_index = np.argmin(np.abs(self.group_centres - self.selected_energies))
        return True


    @staticmethod
    def get_lanex_fwhm_by_energy(energy_ev):
        """
        Calculates the LANEX scintillator FWHM based on X-ray energy.
        This function interpolates linearly between known data points.
        """
        energy_kev = energy_ev / 1000.0
        fwhm_um = np.interp(energy_kev, XP2_analysis._LANEX_ENERGY_KEV, XP2_analysis._LANEX_FWHM_UM)
        return fwhm_um * 1e-6 # Convert to meters

    @staticmethod
    def prepare_field_for_propagation(U0, pad_factor=2, alpha=0.4):
        """
        Prepares a field for propagation using reflection padding and a Tukey window.
        """
        pad_width_x = U0.shape[0] * pad_factor
        pad_width_y = U0.shape[1] * pad_factor
        pad_widths = ((pad_width_x, pad_width_x), (pad_width_y, pad_width_y))
        U0_padded = np.pad(U0, pad_widths, mode='reflect')
        tukey_x = tukey(U0_padded.shape[0], alpha=alpha)
        tukey_y = tukey(U0_padded.shape[1], alpha=alpha)
        window_2d = np.outer(tukey_x, tukey_y)
        return U0_padded * window_2d
        
    @staticmethod
    def fresnel_propagate(U0_prepared, L, wavelength, z, original_shape, pad_factor=2, lanex_fwhm_m=None):
        """
        Propagates a prepared field using the Fresnel approximation and optionally applies the LANEX PSF.
        """
        Nx_orig, Ny_orig = original_shape
        Lx, Ly = L
        Nx_pad, Ny_pad = U0_prepared.shape
        dx, dy = Lx / Nx_orig, Ly / Ny_orig
        k = 2 * np.pi / wavelength
        
        fx = np.fft.fftfreq(Nx_pad, d=dx)
        fy = np.fft.fftfreq(Ny_pad, d=dy)
        FX, FY = np.meshgrid(fx, fy, indexing='ij')

        H = np.exp(-1j * np.pi * wavelength * z * (FX**2 + FY**2))
        
        U0_ft = np.fft.fft2(U0_prepared)
        Uz_ft = U0_ft * H
        
        # --- LANEX PSF Convolution in Fourier Domain (if FWHM is provided) ---
        if lanex_fwhm_m is not None and lanex_fwhm_m > 0:
            sigma = lanex_fwhm_m / (2 * np.sqrt(2 * np.log(2))) # Convert FWHM to sigma
            psf_ft = np.exp(-2 * (np.pi * sigma)**2 * (FX**2 + FY**2))
            Uz_ft = Uz_ft * psf_ft
        
        Uz_padded = np.fft.ifft2(Uz_ft)
        Uz_padded *= np.exp(1j * k * z) / (1j * wavelength * z)

        pad_width_x = Nx_orig * pad_factor
        pad_width_y = Ny_orig * pad_factor
        start_x, end_x = pad_width_x, pad_width_x + Nx_orig
        start_y, end_y = pad_width_y, pad_width_y + Ny_orig
        
        return Uz_padded[start_x:end_x, start_y:end_y]

    def propagate(self):
        """
        Prepares and propagates the field, using an energy-dependent PSF.
        """
        print("--- Initialising Propagation ---")
        
        if self.group_centres is None or self.phase_data is None:
            raise ValueError("Data must be read before propagation. Call read_data() and read_tabular_spectrum() first.")

        # Determine which data block corresponds to the selected energy
        self.calc_plot_idx()
        actual_energy = self.group_centres[self.block_index]
        print(f"Selected energy: {self.selected_energies} eV. Using closest data block at {actual_energy:.2f} eV.")

        wavelength = self.ev_to_wavelength(actual_energy)
        k = 2 * np.pi / wavelength
        N_f = (self.a)**2 / (wavelength * self.z)
        print(f"Fresnel Number: {N_f:.4f}")

        # --- Get the energy-dependent PSF ---
        lanex_fwhm = self.get_lanex_fwhm_by_energy(actual_energy)
        print(f"LANEX FWHM for {actual_energy:.2f} eV is {lanex_fwhm*1e6:.2f} µm.")

        attenuation_slice = self.attenuation_data[self.block_index, :, :]
        phase_slice = self.phase_data[self.block_index, :, :]
        U_0 = np.exp(-1j * k * (phase_slice - 1j * attenuation_slice))
        U_0_prepared = self.prepare_field_for_propagation(U_0, self.pad)
        
        # Pass the dynamically calculated FWHM to the propagation function
        self.U_0_proped = self.fresnel_propagate(
            U_0_prepared, self.L, wavelength, self.z, U_0.shape, self.pad, lanex_fwhm_m=lanex_fwhm
        )
        
        print("--- Propagation Complete ---")
        return True

    @staticmethod
    def ev_to_wavelength(ev):
        energy_joules = ev * electron_volt
        return h * c / energy_joules
        
    @staticmethod
    def interpolate_flux_arrays(angles, flux_arrays, new_angles, kind='cubic'):
        """
        Interpolates 2D photon flux data to find flux arrays at intermediate angles.
        """
        angles = np.asarray(angles)
        flux_arrays = np.asarray(flux_arrays)
        new_angles = np.asarray(new_angles)
        n_angles, n_energy_bins = flux_arrays.shape
        n_new_angles = len(new_angles)
        interpolated_fluxes = np.zeros((n_new_angles, n_energy_bins))
        for i in range(n_energy_bins):
            flux_energy_data = flux_arrays[:, i]
            interpolation_function = interp1d(
                angles, flux_energy_data, kind=kind, bounds_error=False, fill_value=0
            )
            interpolated_fluxes[:, i] = interpolation_function(new_angles)
        return interpolated_fluxes

    def calculate_spatial_fluence_grid(self, angular_fluences, angles_mrad, propagation_distance, resolution=501):
        """
        Calculates a 2D spatial fluence grid from a 1D angular distribution.
        """
        angles_rad = angles_mrad / 1000.0
        radial_positions_m = propagation_distance * np.tan(angles_rad)
        mrad2_to_rad2 = 1e6
        spatial_fluence = (angular_fluences * mrad2_to_rad2) / (propagation_distance**2)
        fluence_interpolator = interp1d(radial_positions_m, spatial_fluence, kind='linear', bounds_error=False, fill_value=0)
        max_radius_m = radial_positions_m.max()
        if max_radius_m == 0:
            print("Warning: Beam has zero divergence. Cannot generate grid.")
            return None, None
        axis_coords_m = np.linspace(-max_radius_m, max_radius_m, resolution)
        X_m, Y_m = np.meshgrid(axis_coords_m, axis_coords_m)
        R_grid_m = np.sqrt(X_m**2 + Y_m**2)
        fluence_grid_2d = fluence_interpolator(R_grid_m) # Removed the extra scaling factor for generality
        return fluence_grid_2d, max_radius_m

# --- EXAMPLE USAGE ---
if __name__ == '__main__':
    # 1. Configure the parameters for your simulation
    NG_BLOCKS = 1000
    RESOLUTION_X = 1000
    RESOLUTION_Y = 1000
    ENERGY_PLOT = 20000  # Energy in eV
    PROPAGATION_DISTANCE = 0.162 # The specified distance in meters
    #DATA_PATH = r'C:\Users\grego\Documents\HPC_local_copy\XP2\L4n-solid' # Using local path for demonstration
    DATA_PATH = r'C:\Users\grego\Documents\HPC_local_copy\XP2\OMEGA'

    PIC_DATA_PATH = 'pic_rad_data/smooth_spectra_Wood2018.h5'
    #DATA_PREFIX = 'cylin-L4n-200'
    DATA_PREFIX = 'boom-3076'
    #DATA_PREFIX = 'test-200'
    STD_FACTOR = 0.01
    PAD = 2
    L = (2e-3, 2e-3)
    Z = 1.5e-2
    A = 1e-6

    # 2. Create an instance of your analysis class
    print("Initializing XP2 Analysis object...")
    analysis_run = XP2_analysis(
        ngb=NG_BLOCKS,
        resolx=RESOLUTION_X,
        resoly=RESOLUTION_Y,
        output_path=DATA_PATH,
        file_prefix=DATA_PREFIX,
        std_factor=STD_FACTOR,
        L=L,
        z=Z,
        E=ENERGY_PLOT,
        a=A,
        pad=PAD, 
        pic_data_filepath=PIC_DATA_PATH
    )
    # 3. Call the reader methods to load the data
    analysis_run.read_tabular_spectrum()
    #analysis_run.read_data('all')
    #analysis_run.read_pic_rad()
    analysis_run.read_spatially_resolved_spectrum()
    analysis_run.calc_plot_idx()
    analysis_run.plot_single_spectrum(analysis_run.block_index)
    analysis_run.plot_total_spectrum()
    # 4. Proceed with analysis if data loaded successfully
    # if analysis_run.phase_data is not None:
    #     analysis_run.plot_energy_group("phase", ENERGY_PLOT)
    #     print("\n--- Performing Analysis ---")
    #     analysis_run.propagate()
    #     analysis_run.prop_plotter()
    # else:
        # print("\n--- Analysis skipped due to data loading errors ---") 

    # # The rest of your fluence calculation logic can follow
    # print("\n--- Starting Fluence Calculations ---")
    # original_mrad_angles = [0.00, 3.75, 7.50, 11.25, 15.00]
    # new_mrad_angles = np.linspace(0, 15.00, 100)

    # interpolated_flux = analysis_run.interpolate_flux_arrays(
    #     angles=original_mrad_angles,
    #     flux_arrays=analysis_run.fluences,
    #     new_angles=new_mrad_angles,
    #     kind='cubic'
    # )
    
    # print(f"Success! Created interpolated flux array with shape: {interpolated_flux.shape}")

    # analysis_run.calc_plot_idx()
    # # Loop to calculate and plot fluence grids (optional)
    # # This part is kept from your example to show it still works
    # for i, energy_ev in enumerate(analysis_run.group_centres):
    #     if i != analysis_run.block_index: # Only calculate for the selected energy for this example
    #         continue

    #     angular_fluence_for_energy_i = interpolated_flux[:, i]
    #     energy_kev = energy_ev / 1000
        
    #     grid, max_radius = analysis_run.calculate_spatial_fluence_grid(
    #         angular_fluences=angular_fluence_for_energy_i,
    #         angles_mrad=new_mrad_angles,
    #         propagation_distance=PROPAGATION_DISTANCE
    #     )
            
    #     if grid is not None:
    #         analysis_run.fluence_grid_list.append(grid)
    #         title = f"Photon Radiance at {energy_kev:.2f} keV (Distance: {PROPAGATION_DISTANCE} m)"
    #         analysis_run.plot_fluence_grid(
    #             fluence_grid_2d=grid,
    #             propagation_distance=PROPAGATION_DISTANCE,
    #             max_radius_m=max_radius/2, 
    #             plot_title=title
    #         )
    
    