import numpy as np
import cv2
from matplotlib import pyplot as plt
import pywt
import os


def wavelet_denoise(img_gray, wavelet='haar', level=2):
    coeffs = pywt.wavedec2(img_gray, wavelet, mode='per', level=level)

    cH, cV, cD = coeffs[-1]
    detail_coeffs = np.concatenate([cH.ravel(), cV.ravel(), cD.ravel()])

    sigma = np.median(np.abs(detail_coeffs)) / 0.6745
    n = img_gray.size
    threshold = sigma * np.sqrt(2 * np.log(n))

    new_coeffs = [coeffs[0]]
    for i in range(1, len(coeffs)):
        cH, cV, cD = coeffs[i]
        level_coeffs = (
            pywt.threshold(cH, threshold, mode='soft'),
            pywt.threshold(cV, threshold, mode='soft'),
            pywt.threshold(cD, threshold, mode='soft')
        )
        new_coeffs.append(level_coeffs)

    img_denoised = pywt.waverec2(new_coeffs, wavelet, mode='per')
    img_denoised = np.clip(img_denoised, 0, 255)
    return img_denoised

# Example usage:
if __name__ == "__main__":
    img_path = os.environ.get('IMAGE_PATH', 'noised-sky.jpg')
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Resize to 512x512 for simplicity (as per requirements)
    img_gray = cv2.resize(img_gray, (512, 512))
    img_normalized = img_gray.astype(np.float64)

    img_denoised = wavelet_denoise(img_normalized, wavelet='db1', level=3)
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Original image
    axes[0].imshow(img_gray, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Original Image (512x512)')
    axes[0].axis('off')

    # Denoised image
    axes[1].imshow(img_denoised.astype(np.uint8), cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('Wavelet Denoised Image')
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()
    
    print("Wavelet Denoising Complete!")
    print(f"Original image shape: {img_gray.shape}")
