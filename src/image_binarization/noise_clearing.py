
from cv2.typing import MatLike
from numpy.lib.stride_tricks import sliding_window_view

from image_binarization.base_defs import *


def apply_weighed_median_filter(img: MatLike, weights: np.ndarray = DEFAULT_WMF_WEIGHTS) -> np.ndarray:
    if img is None or np.asarray(img).size == 0:
        raise ValueError("No image supplied to apply_weighed_median_filter().")
    img = np.asarray(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, got shape {img.shape}.")

    weights = np.asarray(weights)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError(
            f"weights must be a square matrix, got shape {weights.shape}.")
    kernel_size = weights.shape[0]
    if kernel_size % 2 == 0:
        raise ValueError(
            f"weights size must be odd, got {kernel_size}x{kernel_size}.")
    if np.any(weights < 0) or not np.all(np.mod(weights, 1) == 0):
        raise ValueError("weights must be non-negative integers.")

    counts = weights.ravel().astype(np.intp)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("weights must not all be zero.")
    median_index = (total - 1) // 2

    # fill the outbound of image if the resolution isn't fitting.
    radius = kernel_size // 2
    pad = ((radius, radius), (radius, radius)) + \
        (((0, 0),) if img.ndim == 3 else ())
    padded = np.pad(img, pad, mode="edge")

    height, _ = img.shape[:2]

    # split image to k x k windows
    # straighten those windows and then change their middle element
    out = np.empty_like(img)
    for top in range(0, height, 512):
        bottom = min(top + 512, height)
        strip = padded[top: bottom + 2 * radius]
        windows = sliding_window_view(
            strip, (kernel_size, kernel_size), axis=(0, 1))
        windows = windows.reshape(
            *windows.shape[:-2], kernel_size * kernel_size)
        extended = np.repeat(windows, counts, axis=-1)
        out[top:bottom] = np.partition(extended, median_index, axis=-1)[
            ..., median_index
        ]
    return out
