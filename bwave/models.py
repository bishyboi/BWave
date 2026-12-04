from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Roi:
    """Axis-aligned rectangle in frame pixel coordinates."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"ROI must have positive size, got {self.width}x{self.height}")

    @classmethod
    def from_ranges(cls, x_range: tuple[int, int], y_range: tuple[int, int]) -> Roi:
        return cls(x_range[0], y_range[0], x_range[1] - x_range[0], y_range[1] - y_range[0])

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y : self.y + self.height, self.x : self.x + self.width]

    def as_tuple(self) -> tuple[int, int, int, int]:
        """(x, y, width, height), matching the layout of ``cv2.selectROI``."""
        return (self.x, self.y, self.width, self.height)


@dataclass(frozen=True)
class RoiSection:
    """Frames ``start`` (inclusive) to ``stop`` (exclusive) measured with their own ROI."""

    start: int
    stop: int
    roi: Roi

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.stop:
            raise ValueError(f"Section needs 0 <= start < stop, got {self.start}-{self.stop}")


def insert_section(sections: tuple[RoiSection, ...], new: RoiSection) -> tuple[RoiSection, ...]:
    """Add ``new``; older sections it overlaps are trimmed or split around it."""
    kept = []
    for old in sections:
        if old.stop <= new.start or old.start >= new.stop:
            kept.append(old)
            continue
        if old.start < new.start:
            kept.append(RoiSection(old.start, new.start, old.roi))
        if old.stop > new.stop:
            kept.append(RoiSection(new.stop, old.stop, old.roi))
    return tuple(sorted([*kept, new], key=lambda section: section.start))


def roi_spans(
    base: Roi, sections: tuple[RoiSection, ...], start: int, stop: int
) -> list[tuple[int, int, Roi]]:
    """Split frames ``[start, stop)`` into ``(start, stop, roi)`` runs that share one ROI."""
    rois = [base] * (stop - start)
    for section in sections:
        for frame in range(max(start, section.start), min(stop, section.stop)):
            rois[frame - start] = section.roi
    spans: list[tuple[int, int, Roi]] = []
    for offset, roi in enumerate(rois):
        frame = start + offset
        if spans and spans[-1][2] == roi and spans[-1][1] == frame:
            spans[-1] = (spans[-1][0], frame + 1, roi)
        else:
            spans.append((frame, frame + 1, roi))
    return spans


@dataclass(frozen=True)
class FilterParams:
    """Parameters for :func:`bwave.processing.filtering.filter_diameters`."""

    cutoff_frequency: float = 0.05
    filter_order: int = 2
    # Statistical stages; each can be switched off so it never removes frames.
    spike_filter: bool = True
    band_filter: bool = True
    highpass_std_factor: float = 0.9
    # Samples at each end ignored for outlier detection to avoid high-pass ringing.
    edge_guard: int = 30
    removal_padding: int = 1
    band_std_factor: float = 2.0
    cutoff_frame: int | None = None
    median_filter: bool = False
    median_window_divisor: int = 50
    # Gross-error exclusions (in px), applied before the statistical filters.
    diameter_range: tuple[float, float] | None = None
    max_peak_prominence: float | None = None
    max_peak_width: int | None = None
