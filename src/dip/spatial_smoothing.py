# Spatial smoothing: Gaussian low-pass and median filtering.
import cv2


def gaussian_filter(image):
    # Gaussian low-pass filter (03.DIP. Filtering.pdf).
    return cv2.GaussianBlur(image, (3, 3), sigmaX=0.8)


def median_filter(image):
    # Median 3x3 filter for impulse-noise reduction (03.DIP. Filtering.pdf).
    return cv2.medianBlur(image, 3)
