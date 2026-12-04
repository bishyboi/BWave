import numpy as np
import pytest

from bwave.models import FilterParams
from bwave.processing.filtering import (
    KEPT,
    MISSING,
    NEIGHBOUR,
    OUT_OF_RANGE,
    PEAK,
    SPIKE,
    TRUNCATED,
    bandpass,
    filter_diameters,
    filter_diameters_detailed,
    interpolate_nan,
)


def test_interpolate_nan_fills_gaps():
    values = np.arange(20, dtype=float)
    values[[5, 11]] = np.nan

    filled = interpolate_nan(values)

    np.testing.assert_allclose(filled, np.arange(20))


def test_interpolate_nan_does_not_mutate_input():
    values = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    interpolate_nan(values)
    assert np.isnan(values[1])


def test_interpolate_nan_requires_enough_points():
    with pytest.raises(ValueError):
        interpolate_nan(np.array([1.0, np.nan, np.nan, 2.0]))


def test_filter_removes_spike_and_neighbours():
    rng = np.random.default_rng(1)
    diameters = 50 + rng.normal(0, 0.2, 400)
    diameters[200] = 80

    filtered = filter_diameters(diameters)

    assert np.isnan(filtered[199:202]).all()
    assert np.isclose(np.nanmean(filtered), 50, atol=0.1)
    assert len(filtered) == len(diameters)


def test_filter_cutoff_and_median():
    diameters = np.linspace(40, 60, 500)
    params = FilterParams(cutoff_frame=100, median_filter=True)

    filtered = filter_diameters(diameters, params)

    assert len(filtered) == 100
    assert not np.isnan(filtered).any()


def test_filter_zero_edge_guard_keeps_length():
    diameters = 50 + np.random.default_rng(2).normal(0, 1, 100)
    filtered = filter_diameters(diameters, FilterParams(edge_guard=0, removal_padding=0))
    assert len(filtered) == 100


def test_detailed_filter_labels_each_removal_reason():
    rng = np.random.default_rng(1)
    diameters = 50 + rng.normal(0, 0.2, 400)
    diameters[200] = 80
    diameters[100] = np.nan

    result = filter_diameters_detailed(diameters, FilterParams(cutoff_frame=350))

    assert result.flags[100] == MISSING
    assert result.flags[200] == SPIKE
    assert set(result.flags[199:202]) <= {SPIKE, NEIGHBOUR}
    assert NEIGHBOUR in result.flags
    tail = result.flags[350:]
    assert KEPT not in tail and TRUNCATED in tail
    assert result.flags[50] == KEPT
    low, high = result.band
    assert low < 50 < high


def test_diameter_range_excludes_values_too_large_or_small():
    diameters = np.full(200, 50.0) + np.random.default_rng(3).normal(0, 0.2, 200)
    diameters[[20, 150]] = [70.0, 30.0]

    result = filter_diameters_detailed(diameters, FilterParams(diameter_range=(40.0, 60.0)))

    assert list(np.flatnonzero(result.flags == OUT_OF_RANGE)) == [20, 150]
    assert np.isnan(result.filtered[[20, 150]]).all()


def test_prominent_narrow_peaks_are_excluded_but_slow_waves_kept():
    frames = np.arange(300)
    diameters = 50 + 3 * np.sin(2 * np.pi * frames / 60)
    diameters[150] += 20
    diameters[230] -= 20

    result = filter_diameters_detailed(
        diameters, FilterParams(max_peak_prominence=8.0, max_peak_width=5)
    )

    peaks = np.flatnonzero(result.flags == PEAK)
    assert 150 in peaks and 230 in peaks
    assert len(peaks) <= 8


def test_disabled_statistical_stages_remove_nothing():
    rng = np.random.default_rng(1)
    diameters = 50 + rng.normal(0, 0.2, 400)
    diameters[200] = 80

    result = filter_diameters_detailed(
        diameters, FilterParams(spike_filter=False, band_filter=False)
    )

    assert (result.flags == KEPT).all()
    assert result.band is None
    np.testing.assert_array_equal(result.filtered, diameters)


def test_bandpass_keeps_pulsation_and_removes_offset_and_drift():
    fps = 30.0
    t = np.arange(600) / fps
    pulse = np.sin(2 * np.pi * 1.2 * t)
    diameters = 50 + 0.5 * t + pulse
    diameters[100:105] = np.nan

    result = bandpass(diameters, fps, (0.5, 5.0))

    assert np.isnan(result[100:105]).all()
    core = slice(60, -60)  # away from filter edge effects
    mask = ~np.isnan(result[core])
    np.testing.assert_allclose(result[core][mask], pulse[core][mask], atol=0.1)


def test_bandpass_rejects_band_above_nyquist():
    with pytest.raises(ValueError):
        bandpass(np.ones(100), 10.0, (0.5, 6.0))


def test_missing_runs_finds_contiguous_gaps_of_minimum_length():
    from bwave.processing.filtering import missing_runs

    diameters = np.full(30, 50.0)
    diameters[[3]] = np.nan  # single frame: not a band
    diameters[10:15] = np.nan
    diameters[27:] = np.nan
    flags = filter_diameters_detailed(
        diameters, FilterParams(spike_filter=False, band_filter=False)
    ).flags

    assert missing_runs(flags) == [(10, 14), (27, 29)]
