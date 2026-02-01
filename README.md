# Wavelet and Fourier Transform: Image Processing Examples

This repository contains three small experimental projects developed for university research and training, focused on advanced image processing techniques for feature extraction, denoising, and frequency domain filtering using wavelet and Fourier transforms. The code is based on foundational methods from digital image processing and statistical signal denoising literature.

## Technical Specifications

- **Python 3.9+**
- **NumPy**
- **OpenCV** (`opencv-python`)
- **Matplotlib**
- **PyWavelets**

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

- **DLMAIEFSCVAS02_wavelet_decomposition/**
  - wavelet_decomposition.py: Performs a two-level 2D discrete wavelet transform (DWT) on grayscale images using the Haar basis. Visualizes approximation and detail coefficients at each scale, highlighting multi-resolution analysis for feature extraction.
  - wavelet_denoise.py: Implements wavelet-based image denoising using soft-thresholding, following the approach of Donoho & Johnstone. Estimates noise via the median absolute deviation (MAD) and applies thresholding to wavelet coefficients for effective noise reduction.
  - fourier_filter.py: Applies a low-pass filter in the frequency domain using the 2D Fourier transform. Visualizes the original image, filtered image, and magnitude spectra before and after filtering. Useful for removing high-frequency noise and analyzing frequency components.

## Usage

1. Set the `IMAGE_PATH` environment variable to your image path, or place your input images (e.g., `field-533541_1280.jpg`, `noised-sky.jpg`) in the working directory.
2. Run the scripts directly:
   ```
   python wavelet_decomposition.py
   python wavelet_denoise.py
   python fourier_filter.py
   ```
3. The scripts will display visualizations of the original and processed images.

## Notes

- These examples are intended for educational and research purposes, illustrating key concepts in wavelet-based and Fourier-based image analysis and denoising.
- The code is modular and can be adapted for other grayscale images or extended to color/multispectral data.

## Bibliography

- Gonzalez, R. C., & Woods, R. E. (2017). *Digital image processing* (Fourth edition, global edition). Pearson.
- Donoho, D. L. (1995). De-noising by soft-thresholding. *IEEE Transactions on Information Theory*, 41(3), 613–627. https://doi.org/10.1109/18.382009
- Donoho, D. L., & Johnstone, I. M. (1992). Ideal spatial adaptation by wavelet shrinkage.
