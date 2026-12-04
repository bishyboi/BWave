from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from bwave.models import Roi
from bwave.ui.roi import _roi_from_edges

APP = Path(__file__).parents[1] / "app.py"


def test_app_starts_without_video():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert app.info, "Expected a prompt to select a video"


@pytest.mark.parametrize(
    ("edges", "expected"),
    [
        ([10, 20, 25, 180], Roi(10, 20, 15, 160)),
        ([180, 90, 20, 30], Roi(20, 30, 160, 60)),
        ([-10, -5, 500, 300], Roi(0, 0, 240, 200)),
        ([240, 200, 240, 200], Roi(239, 199, 1, 1)),
    ],
)
def test_image_selection_preserves_rectangular_pixel_coordinates(edges, expected):
    assert _roi_from_edges(edges, 240, 200) == expected


def test_app_with_direct_image_selection(tmp_path, vessel_frame, monkeypatch):
    from bwave.ui import roi as roi_module
    from bwave.ui import sources

    mounted_regions = []
    selector = roi_module._SELECTOR

    def record_selection(**kwargs):
        mounted_regions.append(kwargs["data"]["roi"])
        return selector(**kwargs)

    monkeypatch.setattr(roi_module, "_SELECTOR", record_selection)

    video_path = tmp_path / "vessel.avi"
    height, width = vessel_frame.shape[:2]
    writer = cv.VideoWriter(str(video_path), cv.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
    assert writer.isOpened()
    try:
        for _ in range(5):
            writer.write(vessel_frame)
    finally:
        writer.release()
    monkeypatch.setattr(sources, "select_video", lambda: (video_path, video_path.stem))

    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["scale_240x200_selection"] = Roi(5, 20, 10, 100)
    app.session_state["vessel_240x200_selection"] = Roi(40, 30, 160, 140)
    app.run()

    assert not app.exception
    assert not app.error
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Scale height (px)"] == "100"
    assert 58 < float(metrics["Diameter (px)"]) < 70
    assert [slider.label for slider in app.slider] == ["Reference frame"]

    app.session_state["scale_240x200_0"] = {"roi": [25, 40, 45, 190]}
    mounted_regions.clear()
    app.run()

    assert not app.exception
    assert mounted_regions[0] == [25, 40, 45, 190]
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Scale height (px)"] == "150"


def test_filters_are_opt_in_and_reset_restores_defaults(tmp_path, vessel_frame, monkeypatch):
    from bwave.ui import sources
    from bwave.ui.sections import MeasurementRun

    video_path = tmp_path / "vessel.avi"
    height, width = vessel_frame.shape[:2]
    writer = cv.VideoWriter(str(video_path), cv.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
    for _ in range(5):
        writer.write(vessel_frame)
    writer.release()
    monkeypatch.setattr(sources, "select_video", lambda: (video_path, video_path.stem))

    roi = Roi(40, 30, 160, 140)
    diameters = 64 + np.random.default_rng(0).normal(0, 1, 60)
    diameters[30] = 90
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["vessel_240x200_selection"] = roi
    app.session_state["measurement"] = MeasurementRun(video_path, roi, diameters)
    app.run()

    def frames_kept():
        return next(m.value for m in app.metric if m.label == "Frames kept")

    def checkbox(label):
        return next(c for c in app.checkbox if c.label == label)

    assert not app.exception
    assert frames_kept() == "60 / 60", "no stage should remove frames until enabled"

    checkbox("Outlier band").check().run()
    assert frames_kept() != "60 / 60"

    next(button for button in app.button if button.label == "Reset").click().run()
    assert not app.exception
    assert not checkbox("Outlier band").value
    assert frames_kept() == "60 / 60"
