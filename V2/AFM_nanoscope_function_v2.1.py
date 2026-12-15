import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import find_peaks
from scipy.fft import fft2, ifft2, fftshift
from skimage.measure import label, regionprops
from scipy.ndimage import rotate
from scipy.ndimage import correlate, gaussian_filter # for the slope distribution
import pandas as pd # for the database

def detrend_lines_poly(image, order=1):
    """
    Same function as the conventional flatten function called Row flatten or Align rows
    Subtracts a best-fit polynomial (of given order) from each line (row) of the image.
    """
    flattened = np.zeros_like(image)
    nx, ny = image.shape
    x = np.arange(ny)
    for i in range(nx):
        line = image[i, :]
        # Handle nan values (skip if all nan)
        valid = ~np.isnan(line)
        if np.sum(valid) > order:  # Need at least order+1 points
            coeffs = np.polyfit(x[valid], line[valid], order)
            poly = np.polyval(coeffs, x)
            flattened[i, :] = line - poly
        else:
            flattened[i, :] = line
    return flattened

def psd_x_direction(image, dx=1.0, average='mean'):
    """
    Calculate the average power spectral density along x (rows).
    image: 2D numpy array (AFM data, shape [nx, ny]).
    dx: pixel size in x (nm/px).
    average: 'mean' or 'median' for averaging spectra from all lines.
    Returns:
        kx: spatial frequency (1/nm)
        psd: Power spectral density (mean/median over rows)
    """
    # Remove mean from each row -- optional
    image_detrended = image - np.nanmean(image, axis=1, keepdims=True)
    nx, ny = image_detrended.shape
    
    # FFT frequencies (cycles per unit length)
    kx = np.fft.rfftfreq(ny, dx)
    
    # PSD per line (row)
    psd_lines = np.abs(np.fft.rfft(image_detrended, axis=1))**2 / ny
    # Average (mean/median) across all lines
    if average == 'median':
        psd = np.median(psd_lines, axis=0)
    else:
        psd = np.mean(psd_lines, axis=0)
    return kx, psd

def psd_y_direction(image, dy=1.0, average='mean'):
    """
    Calculate the average power spectral density along y (columns).
    image: 2D numpy array (AFM data, shape [nx, ny]).
    dy: pixel size in y (nm/px). 
    average: 'mean' or 'median' for averaging spectra from all lines.
    Returns:
        ky: spatial frequency (1/nm)
        psd: Power spectral density (mean/median over rows)
    """
    # Remove mean from each row -- optional
    image_detrended = image - np.nanmean(image, axis=0, keepdims=True)
    nx, ny = image_detrended.shape
    
    # FFT frequencies (cycles per unit length)
    ky = np.fft.rfftfreq(nx, dy)
    
    # PSD per line (column)
    psd_lines = np.abs(np.fft.rfft(image_detrended, axis=0))**2 / nx
    # Average (mean/median) across all lines
    if average == 'median':
        psd = np.median(psd_lines, axis=1)
    else:
        psd = np.mean(psd_lines, axis=1)
    return ky, psd

def get_pixel_size_x(size, size_units, image):
    """Returns pixel size in nm, size: float, size_units: 'nm', 'µm', or 'um'."""
    nx = image.shape[0]
    if size_units == 'nm':
        scan_size_nm = size
    elif size_units in ['µm', 'um']:
        scan_size_nm = size * 1000
    else:
        raise ValueError(f"Unknown size_units: '{size_units}'")
    pixel_size_x = scan_size_nm / nx
    return pixel_size_x

def get_pixel_size_y(size, size_units, image):
    """Returns pixel size in nm, size: float, size_units: 'nm', 'µm', or 'um'."""
    ny = image.shape[1]
    if size_units == 'nm':
        scan_size_nm = size
    elif size_units in ['µm', 'um']:
        scan_size_nm = size * 1000
    else:
        raise ValueError(f"Unknown size_units: '{size_units}'")
    pixel_size_y = scan_size_nm / ny
    return pixel_size_y

def psd_2d(image, pixel_size=1.0, detrend=True):
    """
    Calculate and return 2D Power Spectral Density of an AFM image.
    image        : 2D numpy array (height data).
    pixel_size   : pixel size in nm (or whatever unit you want the axes in).
    detrend      : if True, subtract the mean (flatten image DC component).
    Returns:
        kx (2D grid), ky (2D grid), psd2D (2D array)
    """
    if detrend:
        image = image - np.nanmean(image)
    nx, ny = image.shape

    # 2D FFT
    F = np.fft.fft2(image)
    F = np.fft.fftshift(F)
    psd2D = np.abs(F)**2 / (nx * ny)
    
    # Frequency axes (in 1/[length unit], e.g., 1/nm)
    kx = np.fft.fftshift(np.fft.fftfreq(nx, d=pixel_size))
    ky = np.fft.fftshift(np.fft.fftfreq(ny, d=pixel_size))
    KX, KY = np.meshgrid(ky, kx)  # meshgrid is reversed as imshow is (y,x)
    
    return KX, KY, psd2D

def azimuthal_average(psd2D, pixel_size):
    """
    Compute the radially averaged (1D) PSD from the 2D PSD.
    Returns:
        k (array): spatial frequency (1/length unit)
        psd_1d (array): power spectral density (azimuthal avg)
    """
    ny, nx = psd2D.shape
    # Coordinates, centered
    y, x = np.indices((ny, nx))
    cx = (nx-1)/2
    cy = (ny-1)/2
    r = np.sqrt((x-cx)**2 + (y-cy)**2)
    r = r * (1.0/(pixel_size*nx))  # Convert to cycles/unit (e.g., 1/nm)
    
    # Radial binning
    r_flat = r.flatten()
    psd_flat = psd2D.flatten()
    # Bin edges (frequency in cycles/unit). Use enough bins!
    nbins = min(200, int(nx/2))
    rmax = r.max()
    bins = np.linspace(0, rmax, nbins+1)
    # Radial bin indices
    inds = np.digitize(r_flat, bins)
    psd_1d = np.array([psd_flat[inds == i].mean() for i in range(1, len(bins))])
    # Corresponding k
    k = 0.5 * (bins[1:] + bins[:-1])
    return k, psd_1d

def afm_direction_analysis(data, threshold_level=0.5, crop_frac=0.2):
    """
    1. Computes 2D ACF.
    2. extracts orientation as an angle
    3. visualizes results

    Parameters:
    - threshold_level: 0.0 to 1.0. 
                       Higher = focus on Core peak only.
                       Lower = include more of the surrounding ripple pattern.
    - crop_frac: How much of the ACF center to look at (0.5 = half the image).
    """
    # 1. ACF Calculation (FFT method)
    data_norm = data - np.mean(data)
    F = fft2(data_norm)
    acf = np.real(fftshift(ifft2(F * np.conj(F))))
    
    # Normalize ACF for visualization (0 to 1)
    acf_norm = (acf - acf.min()) / (acf.max() - acf.min())

    # Focus on the central region for orientation analysis
    # We take a crop of the center (1/2 of the total image size)
    h, w = acf_norm.shape
    ch, cw = h // 2, w // 2
    cr = int(min(h, w) * crop_frac)
    center_acf = acf_norm[ch-cr : ch+cr, cw-cr : cw+cr]

    # 2. Apply the Manual Threshold
    # We calculate the threshold based on the local max/min of the center
    c_max = center_acf.max()
    c_min = center_acf.min()
    val = c_min + (threshold_level * (c_max - c_min))
    binary = center_acf > val

    # 3. Calculate Orientation
    label_img = label(binary)
    props = regionprops(label_img, intensity_image=center_acf)
    props = sorted(props, key=lambda x: x.area, reverse=True)
    
    if len(props) > 0:
        # Note: we use the largest detected blob
        angle_rad = props[0].orientation
        angle_deg = 90 - np.degrees(angle_rad)
    else:
        angle_deg = 0

    # 4. Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(center_acf, cmap='magma', origin='lower')
    axes[0].set_title("Central ACF")

    axes[1].imshow(center_acf, cmap='magma', origin='lower')
    axes[1].contour(binary, colors='white', levels=[0.5], linewidths=1.5, alpha=0.8)
    # Draw the calculated angle line
    L = cr * 0.7
    rad = np.radians(angle_deg)
    axes[1].plot([cr - L*np.cos(rad), cr + L*np.cos(rad)],
                 [cr - L*np.sin(rad), cr + L*np.sin(rad)], 
                 color='cyan', linestyle='--', label=f'Angle: {angle_deg:.1f}°')
    axes[1].set_title(f"Threshold Mask (Level={threshold_level})")
    axes[1].legend()
    
    plt.show()
    return angle_deg

def rotation_average(psd2D, ACF_angle_deg, pixel_size, KX, KY, PSD2D_constant, savepath, savename, plot=True):
    """
    Rotates the 2D PSD and extracts a 1D slice along the periodicity direction.
    
    Parameters:
    - psd2D            : The 2D array returned by your psd_2d function.
    - ACF_angle_deg    : Elongation angle from ACF (degree).
    - pixel_size       : Physical size per pixel (nm).
    - KX, KY           : K axis, transferred from previously calculation.
    - PSD2D_constant   : for better contrast, transferred from previously calculation.
    - savepath         : directory for saving the plots, transferred from previously calculation.
    - savename         : transferred from previously calculation.
    - plot             : Visualize the PSD rotation.
    
    Returns:
    - k_pos            : 1D frequency axis (positive values, 1/nm).
    - psd_1d_pos       : 1D PSD intensity axis.
    """
    ny, nx = psd2D.shape
    
    # 1. Rotation Angle Calculation
    # Your ripples are at 'theta'. Periodic peaks appear at 'theta + 90'.
    # We rotate by (theta + 90) to align those peaks with the horizontal X-axis.
    rot_angle = ACF_angle_deg + 90
    
    # 2. Rotate the 2D PSD
    # order=1 is bilinear interpolation, ideal for intensity data
    psd_rotated = rotate(psd2D, rot_angle, reshape=False, order=1)

    if plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        ext = [KX.min(), KX.max(), KY.min(), KY.max()]

        # Plot 1: Raw PSD
        im1 = ax1.imshow(np.log10(psd2D+PSD2D_constant),
                        extent=ext,
                        origin='lower',
                        cmap='inferno',
                        aspect='equal'
                        )
        ax1.set_title(f"Raw 2D PSD\n(Ripple Elongation: {ACF_angle_deg:.2f}°)")
        ax1.set_xlabel("$k_x$ (1/nm)")
        ax1.set_ylabel("$k_y$ (1/nm)")
        plt.colorbar(im1, ax=ax1, label="log10(Intensity)")

        # Plot 2: Rotated PSD
        im2 = ax2.imshow(np.log10(psd_rotated+PSD2D_constant),
                        extent=ext,
                        origin='lower',
                        cmap='inferno',
                        aspect='equal'
                        )
        # Draw a line where the 1D slice will be taken (through the center)
        ax2.axhline(0, color='cyan', linestyle='--', linewidth=1.5, alpha=0.7, label='1D Slice Path')
        
        ax2.set_title(f"Rotated 2D PSD\n(Periodicity aligned to horizontal)")
        ax2.set_xlabel("k_along_periodicity (1/nm)")
        ax2.set_ylabel("k_perpendicular (1/nm)")
        ax2.legend()
        plt.colorbar(im2, ax=ax2, label="log10(Intensity)")
        
        plt.tight_layout()
        
        os.makedirs(savepath + 'plots/', exist_ok=True)
        fp = savepath + 'plots/' + 'psd2D_rotated_' + savename + '.png'
        plt.savefig(fp,bbox_inches='tight', transparent=True)
        
        plt.show()
    
    # 3. Extract 1D slice
    # We take the middle row (y = center). 
    # Averaging 3-5 rows around the center improves signal-to-noise.
    cy = ny // 2
    psd_1d = np.mean(psd_rotated[cy-2:cy+3, :], axis=0)
    
    # 4. Generate 1D Frequency axis (k)
    k_full = np.fft.fftshift(np.fft.fftfreq(nx, d=pixel_size))
    
    # 5. Return only the positive half (the spectrum is symmetric)
    # This ignores the DC component (k=0) and negative frequencies
    half_idx = nx // 2
    k_pos = k_full[half_idx+1:] 
    psd_1d_pos = psd_1d[half_idx+1:]
    
    return k_pos, psd_1d_pos

def delete_entry(scan_id, file_path):
    """
    for delete entry from the AFM analysis database
    - scan_id: the unique key for a certain AFM data
    - file_path: the location of the database
    """
    if not os.path.isfile(file_path):
        return "File not found."
    
    df = pd.read_csv(file_path)
    initial_len = len(df)
    df = df[df['scan_id'] != scan_id]
    
    if len(df) < initial_len:
        df.to_csv(file_path, index=False)
        return f"Deleted {scan_id}."
    else:
        return f"{scan_id} not found."


def plot_2d_slope_distribution_with_local_plane_fit(data, size, size_units, scale_units, savepath, savename, plt_new_kwargs=dict(), pixel_size=1.0, window_size=3, use_degrees=True, bins=150, sigma=1.0, save=True, plotAFM=True):
    """
    Computes local slopes using a customizable N x N local plane fit,
    and plots both the AFM and its 2D slope distribution.
    
    Parameters:
    - data         : 2D numpy array (AFM topography height data).
    - size         : AFM lateral scan size (in nm).
    - size_units   : AFM lateral scan size unit.
    - scale_units  : AFM scan height unit.
    - savepath     : Saving directory.
    - savename     : Saving filename.
    - plt_new_kwargs : For plotting the AFM image.
    - pixel_size   : Lateral pixel size (MUST be in the same units as the height data, e.g., both in nm).
    - window_size  : Odd integer >= 3 (e.g., 3, 5, 7...). Controls the size of the local fitting plane.
                     Larger window = stronger high-frequency noise filtering.
    - use_degrees  : If True, plots local slopes as angles in degrees.
                     If False, plots raw dimensionless slopes (dz/dx, dz/dy).
    - bins         : Number of bins for the 2D density histogram.
    - sigma        : Standard deviation for Gaussian smoothing of the histogram grid.
    - save         : Save the slope as npz file and save the plot.
    - plotAFM      : If True, plots both AFM and slope dist; If False, only plots slope dist.
    """
    # 1. Validation for window size
    if window_size % 2 == 0 or window_size < 3:
        raise ValueError("window_size must be an odd integer >= 3.")
        
    N = window_size
    M = (N - 1) // 2  # Window radius
    
    # 2. Calculate the Analytical Denominator for Least-Squares plane fitting
    norm_factor = (N**2 * M * (M + 1)) / 3.0
    denominator = norm_factor * pixel_size
    
    # 3. Dynamically build the coordinate grids for the kernels
    coords = np.arange(-M, M + 1)
    # x-kernel (horizontal gradient): weights increase left-to-right
    kernel_dx = np.tile(coords, (N, 1)).astype(float) / denominator
    # y-kernel (vertical gradient): weights increase bottom-to-top
    kernel_dy = np.tile(coords[:, None], (1, N)).astype(float) / denominator
    
    # 4. Perform Correlation (avoids kernel flipping of convolve to preserve signs)
    dx_raw = correlate(data, kernel_dx, mode='nearest')
    dy_raw = correlate(data, kernel_dy, mode='nearest')
    
    # 5. Convert to chosen representation (Degrees or Raw Slopes)
    if use_degrees:
        bx = np.degrees(np.arctan(dx_raw))
        by = np.degrees(np.arctan(dy_raw))
        unit_label = "Slope Angle (Degrees)"
    else:
        bx = dx_raw
        by = dy_raw
        unit_label = "Dimensionless Slope ($dz/dx$, $dz/dy$)"
        
    # Flatten arrays for 2D histogramming
    bx_flat = bx.ravel()
    by_flat = by.ravel()
    
    # 6. Establish symmetric boundaries around (0,0)
    # Clip extreme 0.5% outliers to prevent noisy hot-pixels from squishing the scale
    lim_val = max(np.percentile(np.abs(bx_flat), 99.5), np.percentile(np.abs(by_flat), 99.5))
    range_lims = [[-lim_val, lim_val], [-lim_val, lim_val]]
    
    # 7. Generate 2D Histogram
    counts, xedges, yedges = np.histogram2d(bx_flat, by_flat, bins=bins, range=range_lims)
    
    # Apply Gaussian blur on the histogram density (statistical smoothing)
    if sigma > 0:
        counts = gaussian_filter(counts, sigma=sigma)

    if plotAFM:
        # 8. Visualization (2-Panel Plot)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Panel 1: Original AFM Topography
        # Define extent for imshow, so axes are in real units
        extent = [0, size, 0, size]  # [x_min, x_max, y_min, y_max]
        aspect = 1  # for square pixels
        im1 = ax1.imshow(data, extent=extent, aspect=aspect, **plt_new_kwargs)
        ax1.set_xlabel(f'X [{size_units}]')
        ax1.set_ylabel(f'Y [{size_units}]')
        # cb = plt.colorbar(im, ax=ax1)
        # cb.set_label(f'Height [{scale_units}]')
        ax1.set_title("AFM Image")
        fig.colorbar(im1, ax=ax1, label=f'Height [{scale_units}]')
        
        # Panel 2: 2D Slope Distribution (Gwyddion Style)
        extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
        # We transpose counts (counts.T) to align x-edges horizontally and y-edges vertically
        im2 = ax2.imshow(counts.T, origin='lower', extent=extent, cmap='magma', interpolation='bilinear')
        
        # Draw reference line crosshairs at (0,0) representing flat facets
        ax2.axvline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
        ax2.axhline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
        
        ax2.set_xlabel(f"X Slope ($b_x$) [{unit_label}]")
        ax2.set_ylabel(f"Y Slope ($b_y$) [{unit_label}]")
        ax2.set_title(f"2D Slope Distribution (Plane Fit: {N}x{N}, Hist Blur: $\sigma$={sigma})")
        fig.colorbar(im2, ax=ax2, label="Point Density")
        
        plt.tight_layout()
    else:
        # 8. Visualization (one plot)
        fig, ax = plt.subplots(figsize=(7, 6))
        
        extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
        im = ax.imshow(counts.T, origin='lower', extent=extent, cmap='magma', interpolation='bilinear')
        
        # Draw reference line crosshairs at (0,0) representing flat facets
        ax.axvline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.axhline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
        
        ax.set_xlabel(f"X Slope ($b_x$) [{unit_label}]")
        ax.set_ylabel(f"Y Slope ($b_y$) [{unit_label}]")
        ax.set_title(f"2D Slope Distribution (Plane Fit: {N}x{N}, Hist Blur: $\sigma$={sigma})")
        fig.colorbar(im, ax=ax, label="Point Density")
        
        plt.tight_layout()

    if save:
        os.makedirs(savepath + 'processed_data/', exist_ok=True)
        fp = savepath + 'processed_data/' + 'slope_dist_' + savename + '.npz'
        np.savez_compressed(
        fp, 
        bx=bx, 
        by=by
        )
        
        os.makedirs(savepath + 'plots/', exist_ok=True)
        fp = savepath + 'plots/' + 'slope_dist_' + savename + '.png'
        plt.savefig(fp,bbox_inches='tight', transparent=True)
    
    plt.show()
    
    return bx, by

def plot_2d_slope_distribution_no_local_plane_fit(data, pixel_size=1.0, use_degrees=True, bins=150, sigma=1.0):
    """
    Computes and plots the 2D slope distribution of an AFM topograph,
    matching Gwyddion's analysis approach.
    
    Parameters:
    - data         : 2D numpy array (AFM height data, e.g., 'flattened').
    - pixel_size   : Lateral pixel size (must be in the SAME units as the height data, e.g., both in nm).
    - use_degrees  : If True, plots local slopes as angles in degrees.
                     If False, plots raw dimensionless slopes (dz/dx, dz/dy).
    - bins         : Number of bins for the 2D density histogram.
    - sigma        : Standard deviation for Gaussian smoothing of the histogram 
                     (for a clean, continuous Gwyddion-like visualization).
    """
    # 1. Calculate central derivatives using numpy gradient
    # np.gradient returns: [axis-0 (y) derivative, axis-1 (x) derivative]
    dy_raw, dx_raw = np.gradient(data, pixel_size)
    
    # 2. Convert to representation of choice
    if use_degrees:
        bx = np.degrees(np.arctan(dx_raw))
        by = np.degrees(np.arctan(dy_raw))
        unit_label = "Slope Angle (Degrees)"
    else:
        bx = dx_raw
        by = dy_raw
        unit_label = "Dimensionless Slope ($dz/dx$, $dz/dy$)"
        
    # Flatten arrays for histogramming
    bx_flat = bx.ravel()
    by_flat = by.ravel()
    
    # 3. Establish symmetric boundaries around (0,0)
    # Clip extreme 0.5% outliers to prevent the plot limits from being skewed by noise spikes
    lim_val = max(np.percentile(np.abs(bx_flat), 99.5), np.percentile(np.abs(by_flat), 99.5))
    range_lims = [[-lim_val, lim_val], [-lim_val, lim_val]]
    
    # 4. Generate 2D Histogram
    # Note: np.histogram2d assigns x to rows and y to columns. 
    # We transpose 'counts' when plotting to correctly display x horizontally.
    counts, xedges, yedges = np.histogram2d(bx_flat, by_flat, bins=bins, range=range_lims)
    
    # 5. Apply smooth Gaussian blur (Gwyddion does this for visualization)
    if sigma > 0:
        counts = gaussian_filter(counts, sigma=sigma)
        
    # 6. Visualization
    fig, ax = plt.subplots(figsize=(7, 6))
    
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    im = ax.imshow(counts.T, origin='lower', extent=extent, cmap='magma', interpolation='bilinear')
    
    # Draw reference line crosshairs at (0,0) representing flat facets
    ax.axvline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.axhline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
    
    ax.set_xlabel(f"X Slope ($b_x$) [{unit_label}]")
    ax.set_ylabel(f"Y Slope ($b_y$) [{unit_label}]")
    ax.set_title("2D Slope Distribution (no local plane fit)")
    fig.colorbar(im, ax=ax, label="Point Density")
    
    plt.tight_layout()
    plt.show()
    
    return bx, by