"""Vessel diameter estimation from segmented wall boundaries."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from skimage import measure

from bwave.models import Roi
from bwave.processing.preprocessing import enhance_contrast, segment_vessel_walls


@dataclass(frozen=True)
class WallFit:
    """Two parallel lines fitted to the vessel walls.

    If ``row_major`` the lines are ``col = slope * row + intercept``,
    otherwise ``row = slope * col + intercept``.
    """

    slope: float
    intercepts: tuple[float, float]
    row_major: bool = False

    @property
    def distance(self) -> float:
        return abs(self.intercepts[0] - self.intercepts[1]) / np.sqrt(1 + self.slope**2)


@dataclass(frozen=True)
class FrameAnalysis:
    """Intermediate results for a single frame, useful for visual inspection."""

    diameter: float
    enhanced: np.ndarray
    boundaries: np.ndarray
    walls: np.ndarray
    fit: WallFit | None


def _is_row_major(coords: list[np.ndarray]) -> bool:
    """True when the points spread more along rows than columns (steep lines)."""
    return sum(c[:, 0].var() for c in coords) > sum(c[:, 1].var() for c in coords)


def _line_residual(coords: np.ndarray) -> float:
    """RMS distance of the points from their best-fit line, in pixels."""
    # Regress along the dominant direction so steep lines stay well conditioned.
    y, x = coords[:, 0], coords[:, 1]
    if _is_row_major([coords]):
        x, y = y, x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        residuals = np.polyfit(x, y, 1, full=True)[1]
    # polyfit returns no residual when the fit is degenerate (e.g. a single point).
    # Normalise by point count so longer boundaries aren't penalised for their length.
    return float(np.sqrt(residuals[0] / len(coords))) if residuals.size else np.inf


def fit_parallel_walls(wall_coords: list[np.ndarray]) -> WallFit:
    """Least-squares fit of two parallel lines sharing a slope, one per wall."""
    row_major = _is_row_major(wall_coords)
    dep, ind = (1, 0) if row_major else (0, 1)

    y_mean = np.array([c[:, dep].mean() for c in wall_coords])
    x_mean = np.array([c[:, ind].mean() for c in wall_coords])
    xy_mean = np.array([(c[:, dep] * c[:, ind]).mean() for c in wall_coords])
    xx_mean = np.array([(c[:, ind] ** 2).mean() for c in wall_coords])

    slope = (xy_mean - x_mean * y_mean).sum() / (xx_mean - x_mean**2).sum()
    intercepts = y_mean - slope * x_mean
    return WallFit(float(slope), (float(intercepts[0]), float(intercepts[1])), row_major)


def find_walls(boundaries: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Select the two straightest boundaries spanning the image.

    Returns a label image containing only candidate walls, and the (row, col)
    coordinates of the selected walls (empty if fewer than two were found).
    """
    labeled = measure.label(boundaries, connectivity=2)
    # A wall must span roughly the full width of the (transposed) ROI.
    min_length = boundaries.shape[0] // 1.1
    candidates = [r for r in measure.regionprops(labeled) if r.axis_major_length > min_length]

    walls = np.where(np.isin(labeled, [r.label for r in candidates]), labeled, 0)
    if len(candidates) < 2:
        return walls, []

    coords = [r.coords for r in candidates]
    if len(coords) > 2:
        order = np.argsort([_line_residual(c) for c in coords])
        coords = [coords[i] for i in order[:2]]
    return walls, coords


def analyze_frame(frame: np.ndarray, roi: Roi) -> FrameAnalysis:
    """Measure the vessel diameter (in pixels) inside ``roi`` of a BGR frame."""
    # Transposed so the (horizontal) vessel walls run along the row axis.
    enhanced = enhance_contrast(roi.crop(frame)).T
    boundaries = segment_vessel_walls(enhanced)
    walls, coords = find_walls(boundaries)

    if not coords:
        return FrameAnalysis(np.nan, enhanced, boundaries, walls, None)

    fit = fit_parallel_walls(coords)
    return FrameAnalysis(fit.distance, enhanced, boundaries, walls, fit)


def measure_diameter(frame: np.ndarray, roi: Roi) -> float:
    try:
        return analyze_frame(frame, roi).diameter
    except ValueError:
        # Thresholding fails on frames without enough contrast (e.g. blank frames).
        return np.nan
