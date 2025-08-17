import os
import vtk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import multiprocessing
from vtkmodules.util import numpy_support

# ===================================================================
# PART 1: VTK FILE PROCESSING
# ===================================================================
def get_max_density_per_r(filepath):
    """
    For a single file, finds the (r, z) coordinate of the max density for each
    radial path, and returns the r-coord, z-coord, and max-density value.
    """
    print(f"Processing: {os.path.basename(filepath)}")
    if not os.path.exists(filepath):
        return None
    reader = vtk.vtkXMLStructuredGridReader()
    reader.SetFileName(filepath)
    reader.Update()
    grid = reader.GetOutput()
    if not grid or grid.GetNumberOfPoints() == 0:
        return None
    extent = grid.GetExtent()
    nx_points = extent[1] - extent[0] + 1
    ny_points = extent[3] - extent[2] + 1
    nz_points = extent[5] - extent[4] + 1
    point_data = grid.GetPointData()
    cell_data = grid.GetCellData()
    if cell_data.GetNumberOfArrays() > 0:
        data_source = cell_data
        dims = (extent[1] - extent[0], extent[3] - extent[2], extent[5] - extent[4])
    elif point_data.GetNumberOfArrays() > 0:
        data_source = point_data
        dims = (nx_points, ny_points, nz_points)
    else:
        return None
    density_vtk_array = data_source.GetArray('rho_Al')
    if not density_vtk_array: return None
    density_numpy = numpy_support.vtk_to_numpy(density_vtk_array)
    if np.prod(dims) != density_numpy.size: return None
    density_grid = density_numpy.reshape(dims, order='F')
    num_r, _, num_z = dims
    r_coords_full = np.array([grid.GetPoint(i)[0] for i in range(nx_points)])
    z_coords_all = np.array([grid.GetPoint(k * nx_points * ny_points)[2] for k in range(nz_points)])
    r_coords = r_coords_full[:num_r]
    max_z_indices = np.argmax(density_grid, axis=2).squeeze()
    max_density_values = np.amax(density_grid, axis=2).squeeze()
    z_coords_of_max = z_coords_all[max_z_indices]
    return np.stack([r_coords, z_coords_of_max, max_density_values], axis=1)


# ===================================================================
# PART 2: ANIMATION FUNCTION (Corrected)
# ===================================================================
def create_animation(final_3d_array, output_filename="density_surface.gif"):
    """
    Creates a clean 3D animation with only the main surface and cylinder.
    No axes, grid, or floor contour plot are displayed.
    """
    if final_3d_array is None or final_3d_array.size == 0:
        print("Input array is empty. Cannot create animation.")
        return

    num_frames, _, _ = final_3d_array.shape

    # --- Setup the plot and color mapping ---
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Color map is based on DENSITY values
    density_min = final_3d_array[:, :, 2].min()
    density_max = final_3d_array[:, :, 2].max()
    cmap = plt.get_cmap('viridis')
    norm = plt.Normalize(vmin=density_min, vmax=density_max)
    
    # Setup the color bar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.5, aspect=10, pad=0.0)
    cbar.set_label('Max Density Value', fontsize=12)

    # --- Set stable axis limits for a stable camera ---
    z_min_global = final_3d_array[:, :, 1].min()
    z_max_global = final_3d_array[:, :, 1].max()
    
    # We still calculate the floor Z to set a consistent bottom limit for the view
    view_bottom_z = z_min_global - (z_max_global - z_min_global) * 0.05

    def update(frame):
        ax.cla()
        ax.set_axis_off() # Turn off the axis and grid

        frame_data = final_3d_array[frame]
        r_coords = frame_data[:, 0]
        z_coords = frame_data[:, 1]
        density_values = frame_data[:, 2]

        # --- Create the cylindrical coordinate grid ---
        theta = np.linspace(0, 2 * np.pi, 80)
        R, THETA = np.meshgrid(r_coords, theta)
        X = R * np.cos(THETA)
        Y = R * np.sin(THETA)
        
        # Surface height is physical Z
        Z_surface = np.broadcast_to(z_coords, R.shape)
        
        # Surface color is density
        Z_color = np.broadcast_to(density_values, R.shape)

        # Plot the main surface
        ax.plot_surface(X, Y, Z_surface, facecolors=cmap(norm(Z_color)), shade=False)

        # --- KEY CHANGE: The line below has been removed ---
        # ax.contourf(X, Y, Z_color, zdir='z', offset=contour_floor_z, cmap=cmap, norm=norm, levels=8, alpha=0.6)
        
        # Draw the reference cylinder
        # Set stable Z limits (keeps the camera from jumping)
        ax.set_zlim(view_bottom_z, z_max_global)

    # --- Create and save the animation ---
    anim = FuncAnimation(fig, update, frames=num_frames, interval=(1000 / 30))
    print(f"\n🎥 Saving animation to {output_filename}... This may take a few minutes.")
    anim.save(output_filename, writer='pillow', fps=30)
    print(f"✅ Animation saved successfully to {output_filename}")


# ===================================================================
# PART 3: MAIN EXECUTION LOGIC
# ===================================================================
def main():
    """ Main function to orchestrate file processing and animation. """
    # --- Configuration ---
    # ❗ IMPORTANT: Update this directory to your data location
    data_directory = r"Z:\live\Greg\Laserslab\xy05\vti" 
    file_basename = "x05_rho_Al-"
    file_range = range(201)
    output_gif_name = "density_value_animation.gif"

    # --- Step 1: Parallel File Processing ---
    print("--- Starting Parallel File Processing ---")
    filepaths = [os.path.join(data_directory, f"{file_basename}{i}.vts") for i in file_range]
    # Use a specific number of processes or let Pool decide
    with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
        results_list = pool.map(get_max_density_per_r, filepaths)
    successful_results = [res for res in results_list if res is not None and res.ndim == 2]

    # --- Step 2: Create Final Array and Start Animation ---
    if successful_results:
        final_3d_array = np.array(successful_results)
        print("\n--- ✅ File Processing Complete ---")
        print(f"Created a 3D NumPy array with shape: {final_3d_array.shape}")

        # Call the animation function with your desired parameters
        create_animation(
            final_3d_array,
            output_gif_name
        )
    else:
        print("\n\n--- ❌ No data was processed. Cannot create animation. ---")
        print("Please check your data directory and file names.")


if __name__ == "__main__":
    # This ensures the multiprocessing works correctly on all platforms
    multiprocessing.freeze_support() 
    main()