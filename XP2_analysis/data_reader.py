# data_readers.py

import os
import numpy as np
import datatable as dt
import concurrent.futures
import h5py

class DataReader:
    def __init__(self, filepath):
        self.photon_energy = None
        self.fluences = None
        self.filepath = filepath
        # Attributes to be set by a subclass or configuration
        self.output_path = '.'
        self.file_prefix = ''
        self.ngb = 0
        self.resolx = 0
        self.resoly = 0
        self.spatially_resolved_spectrum = None
        # Base filenames
        self._phase_filename_base = "_phase.dat"
        self._attenuation_filename_base = "_attenuation.dat"
        self._tabular_filename_base = "_tabular_spectrum.dat"

    def _read_fortran_file(self, base_filename):
        full_filename = self.file_prefix + base_filename
        filepath = os.path.join(self.output_path, full_filename)

        if not os.path.exists(filepath):
            return None

        try:
            # Use datatable with its default verbose setting, which shows a progress bar
            frame = dt.fread(filepath, header=False)
            flat_data = frame.to_numpy().flatten()
            
            expected_elements = self.ngb * self.resolx * self.resoly
            if flat_data.size != expected_elements:
                if frame.shape[1] > 1:
                    flat_data = frame[:, 0].to_numpy().flatten()
                    if flat_data.size != expected_elements:
                        return None
                else:
                    return None
            
            return flat_data.reshape((self.ngb, self.resoly, self.resolx))

        except Exception:
            return None

    def read_tabular_spectrum(self):
        full_filename = self.file_prefix + self._tabular_filename_base
        filepath = os.path.join(self.output_path, full_filename)
        
        print(f"--- Reading tabular file: {full_filename} ---")

        if not os.path.exists(filepath):
            print(f"Error: File not found at '{filepath}'")
            return False
        try:
            data = np.loadtxt(filepath)
            expected_shape = (self.ngb, 3)
            if data.shape != expected_shape:
                print(f"Error: Dimension mismatch in '{full_filename}'. Expected {expected_shape}, found {data.shape}.")
                return False
            self.group_centres = data[:, 0]
            
            print(f"Success! 'group_centres' array created with {len(self.group_centres)} elements.")
            return True
        except Exception as e:
            print(f"An unexpected error occurred while reading '{filepath}': {e}")
            return False

    def read_spatially_resolved_spectrum(self):
        """
        Reads the spatially resolved spectrum data using the datatable library.
        
        This method uses datatable.fread to read the entire file in a single,
        highly optimized operation. Datatable provides its own progress indicator.
        """
        filename = f"{self.file_prefix}_spatially_resolved_tabular_spectrum.dat"
        filepath = os.path.join(self.output_path, filename)

        print(f"--- Reading spatially resolved spectrum file with datatable: {filename} ---")

        if not os.path.exists(filepath):
            print(f"Error: File not found at '{filepath}'")
            return False

        try:
            # Use datatable.fread to read the entire file quickly.
            # It has its own built-in progress bar.
            frame = dt.fread(filepath, header=False)

            # Convert to a 2D NumPy array
            data_2d = frame.to_numpy()

            # Verify the shape of the 2D data
            expected_shape_2d = (self.ngb * self.resoly, self.resolx)
            if data_2d.shape != expected_shape_2d:
                print(f"\nError: Dimension mismatch in '{filename}'. "
                      f"Expected 2D shape {expected_shape_2d}, but found {data_2d.shape}.")
                return False

            # Reshape the 2D array into a 3D array
            self.spatially_resolved_spectrum = data_2d.reshape((self.ngb, self.resoly, self.resolx))

            print(f"\nSuccess! 'spatially_resolved_spectrum' array created with shape {self.spatially_resolved_spectrum.shape}.")
            return True

        except Exception as e:
            print(f"\nAn unexpected error occurred while reading '{filepath}': {e}")
            return False

    def read_data(self, data_type='all'):
        """
        Reads 'phase' and/or 'attenuation' data in parallel.
        The datatable library will show a progress bar for each file read.
        """
        files_to_process = []
        attr_names = []

        if data_type.lower() in ('phase', 'all'):
            files_to_process.append(self._phase_filename_base)
            attr_names.append('phase_data')

        if data_type.lower() in ('attenuation', 'all'):
            files_to_process.append(self._attenuation_filename_base)
            attr_names.append('attenuation_data')

        if not files_to_process:
            print("No data type specified to read.")
            return

        print(f"--- Reading data files in parallel ---")
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(files_to_process)) as executor:
            results_iterator = executor.map(self._read_fortran_file, files_to_process)
            
            # Process results as they complete
            for attr_name, data in zip(attr_names, results_iterator):
                setattr(self, attr_name, data)
                if data is None:
                    print(f"\nWarning: Failed to read data for '{attr_name}'.")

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