"""Outlier removal and smoothing for per-frame diameter series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import interpolate, ndimage, signal

from bwave.models import FilterParams

# A cubic spline needs at least k + 1 points.
_MIN_SPLINE_POINTS = 4

# Per-frame flags, in the order the filter stages apply them. A frame keeps the
# first flag it receives.
KEPT = "kept"
MISSING = "missing"
OUT_OF_RANGE = "out of range"
PEAK = "prominent peak"
SPIKE = "spike"
NEIGHBOUR = "spike neighbour"
OUTSIDE_BAND = "outside band"
TRUNCATED = "truncated"
FLAGS = (MISSING, OUT_OF_RANGE, PEAK, SPIKE, NEIGHBOUR, OUTSIDE_BAND, TRUNCATED)


@dataclass(frozen=True)
class FilterResult:
    """Filtered series plus why each raw frame was kept or removed."""

    filtered: np.ndarray
    flags: np.ndarray
    band: tuple[float, float] | None


def interpolate_nan(values: np.ndarray) -> np.ndarray:
    """Fill NaNs with an interpolating cubic spline through the valid samples."""
    values = np.asarray(values, dtype=float).copy()
    missing = np.isnan(values)
    if not missing.any():
        return values

    valid = np.flatnonzero(~missing)
    if valid.size < _MIN_SPLINE_POINTS:
        raise ValueError(f"Need at least {_MIN_SPLINE_POINTS} valid measurements, got {valid.size}")

    spline = interpolate.UnivariateSpline(valid, values[valid], s=0)
    values[missing] = spline(np.flatnonzero(missing))
    return values


def _highpass_outliers(values: np.ndarray, params: FilterParams) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(spikes, spikes plus padding)`` masks."""
    sos = signal.butter(params.filter_order, params.cutoff_frequency, "highpass", output="sos")
    highpass = signal.sosfilt(sos, interpolate_nan(values))

    threshold = np.std(highpass) * params.highpass_std_factor
    outliers = np.abs(highpass) > threshold

    if params.edge_guard > 0:
        outliers[: params.edge_guard] = False
        outliers[-params.edge_guard :] = False

    padded = outliers
    if params.removal_padding > 0 and outliers.any():
        padded = ndimage.binary_dilation(outliers, iterations=params.removal_padding)
    return outliers, padded


def _prominent_peaks(values: np.ndarray, params: FilterParams) -> np.ndarray:
    """Frames covered by peaks or dips more prominent than ``max_peak_prominence``.

    Each peak removes the frames within its width at half prominence. With
    ``max_peak_width`` set, only peaks at most that wide count (narrow spikes).
    """
    excluded = np.zeros(len(values), dtype=bool)
    valid = np.flatnonzero(~np.isnan(values))
    if valid.size < 3:
        return excluded
    filled = np.interp(np.arange(len(values)), valid, values[valid])
    width = (0, params.max_peak_width) if params.max_peak_width else 0
    for series in (filled, -filled):
        _, props = signal.find_peaks(
            series, prominence=params.max_peak_prominence, width=width, rel_height=0.5
        )
        for left, right in zip(props["left_ips"], props["right_ips"], strict=True):
            excluded[int(np.floor(left)) : int(np.ceil(right)) + 1] = True
    return excluded


def filter_diameters_detailed(
    diameters: np.ndarray, params: FilterParams | None = None
) -> FilterResult:
    """Filter a diameter series and label every raw frame with the reason it was removed.

    1. Frames without a measurement are flagged ``missing``.
    2. Optional gross-error exclusions: values outside ``diameter_range`` and
       peaks or dips more prominent than ``max_peak_prominence``.
    3. If ``spike_filter``: samples whose high-pass component deviates strongly
       (plus neighbours) are dropped.
    4. If ``band_filter``: remaining samples outside ``median +/- k * std`` are dropped.
    5. Optional truncation and rolling-median smoothing.

    Removed samples are NaN in ``filtered`` so it stays frame-aligned.
    """
    params = params or FilterParams()
    raw = np.asarray(diameters, dtype=float)
    values = raw.copy()
    flags = np.full(len(raw), KEPT, dtype=object)
    flags[np.isnan(raw)] = MISSING

    def exclude(mask: np.ndarray, flag: str) -> None:
        newly = mask & (flags == KEPT)
        flags[newly] = flag
        values[newly] = np.nan

    band = None
    with np.errstate(invalid="ignore"):
        if params.diameter_range is not None:
            low, high = sorted(params.diameter_range)
            exclude((raw < low) | (raw > high), OUT_OF_RANGE)
        if params.max_peak_prominence is not None:
            exclude(_prominent_peaks(values, params), PEAK)

        if params.spike_filter:
            spikes, padded = _highpass_outliers(values, params)
            exclude(spikes, SPIKE)
            exclude(padded, NEIGHBOUR)

        if params.band_filter and np.isfinite(values).any():
            median = np.nanmedian(values)
            spread = np.nanstd(values) * params.band_std_factor
            band = (float(median - spread), float(median + spread))
            exclude(np.abs(values - median) > spread, OUTSIDE_BAND)

    filtered = values
    if params.cutoff_frame:
        tail = flags[params.cutoff_frame :]
        tail[tail == KEPT] = TRUNCATED
        filtered = filtered[: params.cutoff_frame]

    if params.median_filter:
        window = max(1, len(filtered) // params.median_window_divisor)
        filtered = pd.Series(filtered).rolling(window, min_periods=1).median().to_numpy()

    return FilterResult(filtered, flags, band)


def missing_runs(flags: np.ndarray, min_length: int = 3) -> list[tuple[int, int]]:
    """Inclusive ``(first, last)`` frames of each run of at least ``min_length`` missing frames."""
    mask = np.asarray(flags) == MISSING
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(a), int(b) - 1) for a, b in zip(starts, stops, strict=True) if b - a >= min_length]


def filter_diameters(diameters: np.ndarray, params: FilterParams | None = None) -> np.ndarray:
    """Remove spikes and gross outliers; see :func:`filter_diameters_detailed`."""
    return filter_diameters_detailed(diameters, params).filtered


def bandpass(
    values: np.ndarray, fps: float, band_hz: tuple[float, float], order: int = 2
) -> np.ndarray:
    """Zero-phase Butterworth band-pass of a frame series; NaN frames stay NaN.

    Gaps are bridged by linear interpolation for filtering only. The result is
    centred on zero because the pass band excludes the mean (DC) level.
    """
    values = np.asarray(values, dtype=float)
    nyquist = fps / 2
    low, high = sorted(band_hz)
    if fps <= 0 or not 0 < low < high < nyquist:
        raise ValueError(f"Pass band must lie between 0 and {nyquist:g} Hz, got {low:g}-{high:g}")
    valid = np.flatnonzero(~np.isnan(values))
    sos = signal.butter(order, [low, high], "bandpass", fs=fps, output="sos")
    # sosfiltfilt pads the signal; it needs a series longer than its default pad length.
    min_length = 3 * (2 * len(sos) + 1) + 1
    if valid.size < min_length:
        raise ValueError(f"Need at least {min_length} valid frames to band-pass")
    filled = np.interp(np.arange(len(values)), valid, values[valid])
    result = signal.sosfiltfilt(sos, filled)
    result[np.isnan(values)] = np.nan
    return result
