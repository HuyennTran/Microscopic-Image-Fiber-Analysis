# Spatial sharpening: unsharp masking.
import cv2


def unsharp_mask(image):
    # Original + 0.5 * (original - blurred): mild sharpening.
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
