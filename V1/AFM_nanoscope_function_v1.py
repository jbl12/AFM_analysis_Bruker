import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import find_peaks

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