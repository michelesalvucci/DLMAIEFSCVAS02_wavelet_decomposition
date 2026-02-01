import numpy as np
import cv2
from matplotlib import pyplot as plt
import os

def fourier_high_pass_filter(img, radius=30):
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Fourier transform
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    # Magnitude spectrum before filtering
    magnitude_spectrum_before = 20 * np.log(np.abs(fshift) + 1)

    # Create a high-pass mask
    rows, cols = img_gray.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.ones((rows, cols), np.uint8)
    cv2.circle(mask, (ccol, crow), radius, 0, thickness=-1)

    # Apply mask and inverse DFT
    fshift_filtered = fshift * mask

    # Magnitude spectrum after filtering
    """
    np.abs(fshift_filtered): Gets the magnitude (absolute value) of the complex numbers in the filtered Fourier transform.
    np.log(... + 1): Applies a logarithmic scale to compress the wide range of values, making the spectrum easier to visualize. Adding 1 avoids log(0).
    20 * ...: Scales the result for better contrast in the image
    """
    magnitude_spectrum_after = 20 * np.log(np.abs(fshift_filtered) + 1)
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    return img_back, magnitude_spectrum_before, magnitude_spectrum_after

# Example usage:
if __name__ == "__main__":
    img_path = os.environ.get('IMAGE_PATH', 'field-533541_1280.jpg')
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    filtered_img, magnitude_spectrum_before, magnitude_spectrum_after = fourier_high_pass_filter(img, radius=75)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plt.figure(figsize=(12, 8))
    plt.subplot(221), plt.imshow(img_gray, cmap='gray'), plt.title('Original (Gray)')
    plt.subplot(222), plt.imshow(filtered_img, cmap='gray'), plt.title('High-pass Filtered')
    plt.subplot(223), plt.imshow(magnitude_spectrum_before, cmap='gray'), plt.title('Freq. Domain (Before)')
    plt.subplot(224), plt.imshow(magnitude_spectrum_after, cmap='gray'), plt.title('Freq. Domain (After)')
    plt.tight_layout()
    plt.show()
