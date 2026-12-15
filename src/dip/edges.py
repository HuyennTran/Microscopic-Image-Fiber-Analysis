# Edge detection: Sobel gradient magnitude and Canny edge map.
import cv2
import numpy as np


def sobel_edges(image):
    # Sobel gradient magnitude (07.DIP.EdgeDetection.pdf).
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny_edges(image):
    # Canny: smooth first, then detect thin boundaries.
    smoothed = cv2.GaussianBlur(image, (3, 3), sigmaX=0.8)
    return cv2.Canny(smoothed, threshold1=50, threshold2=120, L2gradient=True)
