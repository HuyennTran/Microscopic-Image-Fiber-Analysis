# DIP method dispatch: compare one transformation per experiment.
from .spatial_smoothing import gaussian_filter, median_filter
from .spatial_sharpening import unsharp_mask
from .edges import sobel_edges, canny_edges
from .frequency import gaussian_highpass_fft

METHODS = (
    "original",
    "gaussian",
    "median",
    "unsharp",
    "sobel",
    "canny",
    "fft_highpass",
)


def apply_dip(image, method):
    """Apply a deterministic DIP method to a uint8 grayscale image."""
    transforms = {
        "original": lambda x: x,
        "gaussian": gaussian_filter,
        "median": median_filter,
        "unsharp": unsharp_mask,
        "sobel": sobel_edges,
        "canny": canny_edges,
        "fft_highpass": gaussian_highpass_fft,
    }
    if method not in transforms:
        raise ValueError(f"Unknown method: {method}. Available: {list(transforms)}")
    return transforms[method](image)
