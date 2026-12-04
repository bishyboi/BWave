"""Image preprocessing and vessel-wall segmentation."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from skimage import filters, measure, morphology, segmentation

# Watershed label assigned to dark (lumen) pixels.
_LUMEN = 2
_TISSUE = 1


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Convert a BGR frame to an equalized, edge-preserving smoothed grayscale image."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    equalized = cv.equalizeHist(gray)
    return cv.bilateralFilter(equalized, 9, 75, 75)


def _watershed(image: np.ndarray, edges: np.ndarray, low: float, high: float) -> np.ndarray:
    markers = np.zeros(image.shape, dtype=np.uint8)
    markers[image > high] = _TISSUE
    markers[image < low] = _LUMEN
    return segmentation.watershed(edges, markers)


def _smooth(labels: np.ndarray) -> np.ndarray:
    return morphology.opening(morphology.closing(labels))


def segment_vessel_walls(image: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the inner boundaries between lumen and tissue."""
    edges = filters.sobel(image)

    low, high = filters.threshold_multiotsu(image)
    regions = _smooth(_watershed(image, edges, low, high))

    # Multi-Otsu sometimes merges the lumen with surrounding tissue; fall back to a binary split.
    _, lumen_regions = measure.label(regions == _LUMEN, return_num=True)
    if lumen_regions < 3:
        threshold = filters.threshold_otsu(image)
        regions = _watershed(image, edges, threshold, threshold)

    return segmentation.find_boundaries(_smooth(regions), mode="inner")
