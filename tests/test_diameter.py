import numpy as np

from bwave.models import Roi
from bwave.processing.diameter import (
    _line_residual,
    analyze_frame,
    fit_parallel_walls,
    measure_diameter,
)


def test_line_residual_is_independent_of_boundary_length():
    # Long enough that its *summed* squared residual exceeds the wavy line's.
    long_x = np.arange(1500)
    long_straight = np.column_stack([20 + (long_x % 2), long_x])
    short_x = np.arange(60)
    short_wavy = np.column_stack([20 + np.round(3 * np.sin(short_x / 5)), short_x])

    assert _line_residual(long_straight) < _line_residual(short_wavy)


def test_fit_parallel_walls_horizontal_lines():
    x = np.arange(50)
    top = np.column_stack([np.full_like(x, 10), x])
    bottom = np.column_stack([np.full_like(x, 40), x])

    fit = fit_parallel_walls([top, bottom])

    assert abs(fit.slope) < 1e-9
    assert np.isclose(fit.distance, 30)


def test_fit_parallel_walls_sloped_lines():
    x = np.arange(100)
    slope = 0.5
    top = np.column_stack([slope * x + 5, x])
    bottom = np.column_stack([slope * x + 25, x])

    fit = fit_parallel_walls([top, bottom])

    assert np.isclose(fit.slope, slope)
    assert np.isclose(fit.distance, 20 / np.sqrt(1 + slope**2))


def test_fit_parallel_walls_vertical_lines():
    rows = np.arange(80)
    left = np.column_stack([rows, np.full_like(rows, 12)])
    right = np.column_stack([rows, np.full_like(rows, 57)])

    fit = fit_parallel_walls([left, right])

    assert fit.row_major
    assert np.isclose(fit.distance, 45)


def test_analyze_frame_measures_synthetic_vessel(vessel_frame, vessel_roi):
    analysis = analyze_frame(vessel_frame, vessel_roi)

    assert analysis.fit is not None
    # Lumen spans rows 68-131 (64 px); inner boundaries sit on its edge.
    assert 58 < analysis.diameter < 70


def test_measure_diameter_returns_nan_without_vessel():
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    assert np.isnan(measure_diameter(blank, Roi(10, 10, 50, 50)))
