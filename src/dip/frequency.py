# Frequency-domain filtering: Gaussian high-pass filter using a 2-D FFT.
import numpy as np


def gaussian_highpass_fft(image):
    # Gaussian HPF: H(u,v) = 1 - exp(-D(u,v)^2 / (2 * D0^2)).
    # Based on 04.DIP. Filtering.Frequency.pdf, pages 47-50.
    height, width = image.shape
    yy, xx = np.ogrid[:height, :width]
    distance2 = (yy - height // 2) ** 2 + (xx - width // 2) ** 2
    cutoff = 20.0  # Frequency-bin radius for input size 256x256.
    transfer = 1.0 - np.exp(-distance2 / (2.0 * cutoff ** 2))
    spectrum = np.fft.fftshift(np.fft.fft2(image.astype(np.float32)))
    filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * transfer)).real
    # Recenter signed edge-like response for a CNN input in [0, 255].
    return np.clip(filtered + 128.0, 0, 255).astype(np.uint8)
