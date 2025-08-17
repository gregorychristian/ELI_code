import os 
import numpy as np
import struct
import xraylib
import pandas as pd
class SpectraGenerator():
    def __init__(self, comp, cgs_rho, grp_file):

        self.rho = cgs_rho*1000
        # Converting Kev to eV
        grps = SpectraGenerator._process_single_file(grp_file)
        self.grp_cen = 0.5*(grps[:-1]+grps[1:])
        self.data = dict(zip(["delta", "beta"],
                             SpectraGenerator.compute_delta_beta(comp, cgs_rho, self.grp_cen/1000)))
        
    @staticmethod
    def _process_single_file(file):    
        
        with open(file,'rb') as f:
            line = f.readline()
            # print(line)
            junk = np.fromfile(f,dtype='c',count=9)
            ints = np.fromfile(f,dtype='int16',count=1)
            junk = np.fromfile(f,dtype='c',count=2)
            nTe = np.fromfile(f,dtype='int16',count=1)[0]
            # print("Number of Te points: %i"%nTe)
            junk = np.fromfile(f,dtype='c',count=2)
            nrho = np.fromfile(f,dtype='int16',count=1)[0]
            # print("Number of rho points: %i"%nrho)
            junk = np.fromfile(f,dtype='c',count=2)
            ngrp = np.fromfile(f,dtype='int16',count=1)[0]
            # print("Number of energy groups: %i"%ngrp)
            junk = np.fromfile(f,dtype='c',count=2)
            Te = np.fromfile(f,dtype='float32',count=int(nTe))
            # print(Te)
            # junk = np.fromfile(f,dtype='c',count=2)
            rho = np.fromfile(f,dtype='float32',count=int(nrho))
            # print(rho)
            grps = np.fromfile(f,dtype='float32',count=int(ngrp+1))
            # print(grps)
            data = np.fromfile(f,dtype='float32',count=-1)
            data = data.reshape(int(ngrp),int(nrho),int(nTe))
            # print(opa_data.shape)    
        return grps
    @staticmethod   
    def compute_delta_beta(composition, density, energies):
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

        return delta_vals, beta_vals
    def write(self, spectra, filename):
    
        rho = self.rho
        grps = self.grp_cen
        data = self.data[spectra]
        file = f"{filename}.spk"
        
        crlf = chr(13)+chr(10)
        ngrp = len(grps)
        notes = " "
        stamp = "SPK_DATA"
        space = chr(32)
        real_precision = 4
        
        with open(file,'wb') as f:
            
            f.write("# Notes: ".encode())
            f.write(notes.encode())
            f.write(crlf.encode())
            f.write(stamp.encode())
            f.write(space.encode())
            f.write(struct.pack('i',real_precision))
            f.write(struct.pack('i',ngrp-1))
            
            for k in range(ngrp):
                f.write(np.float32(grps[k]))
                
            for k in range(ngrp-1):
                f.write(np.float32(data[k]))
if __name__ == "__main__":
    # Initializing the file names
    BETA_F = "beta_Al_Full_linear"
    DELTA_F = "delta_Al_Full_linear"
    # File path for Al SPK data
    AL_spk_file = r"Z:\live\adearlin\Prism\spk_conversion\Al\opa_Al_NLTE_Full_log1000.spk"
    # Composition of material [Z, w, A_g_mol]
    AL_COMP = np.array([13.0, 1.0, 27.0])
    AL_RHO = 2.7

    reader = SpectraGenerator(AL_COMP, AL_RHO, AL_spk_file)
    reader.write("beta", BETA_F)
    reader.write("delta", DELTA_F)
    
    
