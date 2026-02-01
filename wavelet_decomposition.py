import numpy as np
import cv2
from matplotlib import pyplot as plt
import pywt
import os


def two_scale_dwt(img_gray):
    """
    Perform two-scale discrete wavelet transform using Haar wavelet.
    The approximation from level 1 is decomposed further.
    """
    # First scale
    coeffs1 = pywt.dwt2(img_gray, 'haar')
    cA1, (cH1, cV1, cD1) = coeffs1
    
    # Second scale - decompose the approximation
    coeffs2 = pywt.dwt2(cA1, 'haar')
    cA2, (cH2, cV2, cD2) = coeffs2
    
    # Create visualization grid
    h2, w2 = cA2.shape
    h1, w1 = cA1.shape
    result = np.zeros((h1*2, w1*2))
    
    # Place second-scale coefficients in top-left quadrant
    result[0:h2, 0:w2] = cA2
    result[0:h2, w2:h1] = cH2
    result[h2:h1, 0:w2] = cV2
    result[h2:h1, w2:h1] = cD2
    
    # Place first-scale details in remaining quadrants
    result[0:h1, w1:2*w1] = cH1
    result[h1:2*h1, 0:w1] = cV1
    result[h1:2*h1, w1:2*w1] = cD1
    
    return result, (coeffs1, coeffs2)

def scale_coefficients(dwt_result, scale_factor=3.0):
    """
    Scale detail coefficients to make structure more visible.
    Approximation coefficients are kept unchanged.
    """
    scaled = dwt_result.copy()
    h, w = scaled.shape
  
    # Top-right (horizontal)
    scaled[0:h//2, w//2:w] *= scale_factor
    # Bottom-left (vertical)
    scaled[h//2:h, 0:w//2] *= scale_factor
    # Bottom-right (diagonal)
    scaled[h//2:h, w//2:w] *= scale_factor
    
    return scaled

# Example usage:
if __name__ == "__main__":
    image_path = os.environ.get('IMAGE_PATH', 'field-533541_1280.jpg')
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Resize to 512x512 for simplicity (as per requirements)
    img_gray = cv2.resize(img_gray, (512, 512))
    img_normalized = img_gray.astype(np.float64)
    
    # Perform two-scale DWT on original
    dwt_two_scale, _ = two_scale_dwt(img_normalized)
    dwt_two_scale_scaled = scale_coefficients(dwt_two_scale, scale_factor=10.0)
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Original image
    axes[0].imshow(img_gray, cmap='gray')
    axes[0].set_title('Original Image (512x512)')
    axes[0].axis('off')
    
    # Two-scale DWT (original)
    axes[1].imshow(dwt_two_scale_scaled, cmap='gray')
    axes[1].set_title('Two-Scale DWT (Scaled Details)')
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()
    print(f"Original image shape: {img_gray.shape}")