import numpy as np

from bwave.models import FilterParams
from bwave.processing.filtering import filter_diameters_detailed
from bwave.ui.plots import diameter_review_figure


def test_review_figure_shades_missing_frames_and_marks_limits():
    diameters = 50 + np.sin(np.arange(200) / 5)
    diameters[50:56] = np.nan
    limits = (49.5, 50.5)
    result = filter_diameters_detailed(diameters, FilterParams(diameter_range=limits))

    fig = diameter_review_figure(
        np.arange(200) / 30.0,
        diameters,
        result,
        scale=1.0,
        unit="px",
        time_label="Time (s)",
        diameter_range=limits,
        bandpassed=np.zeros(200),
    )

    shaded = [s for s in fig.layout.shapes if s.type == "rect" and s.yref.endswith("domain")]
    assert {s.xref for s in shaded} == {"x", "x2", "x3"}, "missing span should shade every panel"
    assert sorted(s.y0 for s in fig.layout.shapes if s.type == "line" and s.yref == "y") == list(
        limits
    )
    panels = {axis: [t.name for t in fig.data if t.xaxis == axis] for axis in ("x2", "x3")}
    assert panels == {"x2": ["Band-passed"], "x3": ["Filtered"]}, "band-pass sits in the middle"


def test_review_figure_outlines_roi_sections_once_labelled():
    from bwave.models import Roi, RoiSection

    diameters = 50 + np.sin(np.arange(100) / 5)
    result = filter_diameters_detailed(diameters, FilterParams(spike_filter=False))
    fig = diameter_review_figure(
        np.arange(100) / 30.0,
        diameters,
        result,
        scale=1.0,
        unit="px",
        time_label="Time (s)",
        bandpassed=np.zeros(100),
        sections=(RoiSection(20, 40, Roi(0, 0, 5, 5)),),
    )

    outlines = [s for s in fig.layout.shapes if s.line.dash == "dot" and s.type == "rect"]
    assert {s.xref for s in outlines} == {"x", "x2", "x3"}
    assert [a.text for a in fig.layout.annotations] == ["ROI 1"]


def test_section_trace_axis_fits_the_data_instead_of_starting_at_zero():
    from bwave.ui.sections import _section_trace_chart

    values = np.array([47.0, 47.4, np.nan, 46.8, 47.2])
    spec = _section_trace_chart(values, first=320, marker=322).to_dict()

    low, high = spec["layer"][0]["encoding"]["y"]["scale"]["domain"]
    assert 40 < low < 46.8 and 47.4 < high < 50
