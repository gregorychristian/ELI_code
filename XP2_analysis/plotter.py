import numpy as np
import matplotlib.pyplot as plt
from data_reader import DataReader 
from scipy.interpolate import interp1d
class Plotter(DataReader):
    """
    A class dedicated to plotting analysis results.
    It is intended to be inherited by an analysis class that holds the data.
    """
    def __init__(self, filepath):
        super().__init__(filepath)
    def plot_energy_group(self, data_type, energy):
        """
        Plots the 2D data for a single energy group as an image.
        """
        if self.group_centres is None:
            print("Error: Group centres not loaded. Please run read_tabular_spectrum() first.")
            return

        self.block_index = np.argmin(np.abs(self.group_centres - energy))
        
        data_to_plot = getattr(self, f"{data_type}_data", None)
        
        if data_to_plot is None:
            print(f"Error: {data_type.capitalize()} data not loaded. Please run read_data() first.")
            return

        image_data = data_to_plot[self.block_index, :, :]
        
        energy_val = self.group_centres[self.block_index]
        energy_val_str = f" (Energy: {energy_val:.2f} eV)"
        print(np.min(image_data))
        plt.figure(figsize=(8, 6))
        im = plt.imshow(image_data, cmap='viridis', origin='lower')
        plt.colorbar(im, label=f'{data_type.capitalize()} Value')
        plt.title(f'{data_type.capitalize()} Data for Energy Group {self.block_index}{energy_val_str}')
        plt.xlabel("X Pixel")
        plt.ylabel("Y Pixel")
        plt.savefig(f"{data_type}.png", dpi=300, format="png")
        plt.close()


    def prop_plotter(self):

        """
        Plots the normalised intensity of the propagated field as a 2D image
        and includes a 1D lineout through the center of the intensity distribution.
        """

        # Verify propagation has been performed

        if self.U_0_proped is None:
            print("Error: Propagated field data not found.")
            print("Please run the 'propagate()' method before plotting.")
            return


        # Calculate intensity (magnitude squared)

        intensity = np.abs(self.U_0_proped)**2
        # Normalise intensity
        max_intensity = np.max(intensity)
        if max_intensity > 0:
            normalised_intensity = intensity / max_intensity
        else:
            normalised_intensity = intensity
        # Create subplots
        fig, (ax_img, ax_line) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [2, 1]})

        # 2D Intensity plot
        Lx, Ly = self.L
        im = ax_img.imshow(
            normalised_intensity,
            cmap='viridis',
            origin='lower',
            extent=[-Lx/2, Lx/2, -Ly/2, Ly/2]
        )
        fig.colorbar(im, ax=ax_img, label='Normalised Intensity')
        ax_img.set_xlabel("X [m]")
        ax_img.set_ylabel("Y [m]")
        ax_img.set_title(f'Normalised Intensity at z = {self.z} m')

        # Extract 1D lineout (horizontal center line)
        center_y_idx = normalised_intensity.shape[0] // 2
        lineout = normalised_intensity[center_y_idx, :]
        x_axis = np.linspace(0, Lx, normalised_intensity.shape[1])
        
        # Plot lineout
        ax_line.plot(x_axis, lineout, '-k')
        ax_line.set_xlabel("X [m]")
        ax_line.set_ylabel("Normalised Intensity")
        ax_line.set_title("Horizontal Central Lineout")
        ax_line.grid(True)
        plt.tight_layout()
        plt.show() 
    def plot_all_angle_spectra(self):
        """
        Plots the photon fluence against photon energy for all available mrad angles.

        This method will generate and display a plot if the required data
        has been loaded by `read_pic_rad`.
        """
        # Check if the data has been loaded first
        if self.photon_energy is None or self.fluences is None:
            print("Error: Spectral data not loaded. Please run 'read_pic_rad()' first.")
            return

        # A list of the mrad angles corresponding to the rows in self.fluences
        mrad_angles = [0.00, 3.75, 7.50, 11.25, 15.00]

        plt.figure(figsize=(10, 6))
        
        # Find the index for energies up to 100 keV
        target_value = 100  # 100 keV
        closest_index = (np.abs(self.photon_energy - target_value)).argmin()

        # Loop through each set of fluence data and plot it
        for i, fluence_data in enumerate(self.fluences):
            plt.plot(self.photon_energy[0:closest_index], 
                    fluence_data[0:closest_index], 
                    label=f'{mrad_angles[i]:.2f} mrad')
        
        plt.title('Photon Spectrum at Different Angles')
        plt.xlabel('Photon Energy (keV)')
        plt.ylabel('Photon Fluence (photons/mrad² per 0.1% BW)')
        
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.legend()
        plt.tight_layout()
        
        print("Displaying plot...")
        plt.show()

    def plot_fluence_grid(self, fluence_grid_2d, max_radius_m, propagation_distance, plot_title=None):
        """
        Generates a 2D plot from a pre-calculated spatial fluence grid.
        """
        plt.figure(figsize=(10, 8))
        extent_mm = max_radius_m * 1000
        plt.imshow(fluence_grid_2d, extent=[-extent_mm, extent_mm, -extent_mm, extent_mm], cmap='inferno', origin='lower')
        
        if plot_title:
            plt.title(plot_title)
        else:
            plt.title(f'Spatial Photon Radiance at {propagation_distance} m')
            
        plt.xlabel('X (mm)')
        plt.ylabel('Y (mm)')
        cbar = plt.colorbar()
        cbar.set_label('Photon radiance W/(m^2-sr )')
        plt.axis('equal')
        plt.tight_layout()
        plt.show()

    def plot_single_spectrum(self, ngb_index):
        """
        Plots the 2D spectrum for a single, specified ngb index.

        Args:
            ngb_index (int): The index of the spectrum to plot (from 0 to ngb-1).
        """
        # Check if the data has been loaded successfully
        if self.spatially_resolved_spectrum is None:
            print("Error: Spectrum data not loaded. Please run 'read_spatially_resolved_spectrum' first.")
            return

        # Validate the ngb_index
        if not 0 <= ngb_index < self.ngb:
            print(f"Error: ngb_index {ngb_index} is out of bounds. Must be between 0 and {self.ngb - 1}.")
            return
            
        print(f"--- Plotting spectrum for NGB index: {ngb_index} ---")

        # Extract the specific 2D spectrum
        spectrum_2d = self.spatially_resolved_spectrum[ngb_index, :, :]

        # Plotting
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(spectrum_2d, cmap='viridis', aspect='auto', origin='lower')
        
        # Adding a colorbar to show the intensity scale
        fig.colorbar(im, ax=ax, label='Intensity w/(sr m^2)')
        
        ax.set_title(f'Spatially Resolved Spectrum for 20 KeV')
        ax.set_xlabel(f'X-axis (pixels, resolx={self.resolx})')
        ax.set_ylabel(f'Y-axis (pixels, resoly={self.resoly})')
        
        plt.show()

    def plot_total_spectrum(self):
        """
        Calculates the sum of all spectra and plots the resulting total 2D spectrum.
        """
        # Check if the data has been loaded successfully
        if self.spatially_resolved_spectrum is None:
            print("Error: Spectrum data not loaded. Please run 'read_spatially_resolved_spectrum' first.")
            return

        print("--- Plotting total summed spectrum ---")

        # Sum the spectra along the 'ngb' axis (axis=0)
        total_spectrum = np.sum(self.spatially_resolved_spectrum, axis=0)

        # Plotting
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(total_spectrum, cmap='inferno', aspect='auto', origin='lower')
        
        # Adding a colorbar to show the intensity scale
        fig.colorbar(im, ax=ax, label='Total Intensity W/(sr m^2)')
        
        ax.set_title(f'Total Summed Spectrum (Sum of all {self.ngb} spectra)')
        ax.set_xlabel(f'X-axis (pixels, resolx={self.resolx})')
        ax.set_ylabel(f'Y-axis (pixels, resoly={self.resoly})')
        
        plt.show()