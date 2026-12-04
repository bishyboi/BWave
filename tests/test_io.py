import io

import cv2 as cv
import numpy as np
import pytest
from scipy.io import loadmat

from bwave.io.export import Measurement, safe_name, save_measurement
from bwave.io.video import get_video_info, measure_video
from bwave.models import Roi


@pytest.fixture
def measurement() -> Measurement:
    return Measurement(np.array([1.0, np.nan, 3.0]), Roi(1, 2, 3, 4), 0.01)


def test_npz_roundtrip(measurement):
    data = np.load(io.BytesIO(measurement.to_npz_bytes()))
    np.testing.assert_array_equal(data["diameters"], measurement.diameters)
    np.testing.assert_array_equal(data["roi"], [1, 2, 3, 4])
    assert data["px_to_cm"] == 0.01


def test_mat_roundtrip(measurement):
    data = loadmat(io.BytesIO(measurement.to_mat_bytes()))
    np.testing.assert_array_equal(data["diameters"].ravel(), measurement.diameters)
    np.testing.assert_array_equal(data["roi"].ravel(), [1, 2, 3, 4])


def test_save_measurement_writes_files(tmp_path, measurement):
    paths = save_measurement(measurement, tmp_path, "ASCI004", "trial 1")
    assert [p.name for p in paths] == ["trial 1.npz", "trial 1.mat"]
    assert all(p.parent == tmp_path / "ASCI004" and p.exists() for p in paths)


def test_save_measurement_blocks_traversal(tmp_path, measurement):
    paths = save_measurement(measurement, tmp_path, "../../etc", "x")
    assert all(p.resolve().is_relative_to(tmp_path.resolve()) for p in paths)


@pytest.mark.parametrize("name", ["", "...", "  "])
def test_safe_name_rejects_empty(name):
    with pytest.raises(ValueError):
        safe_name(name)


def test_roi_rejects_empty():
    with pytest.raises(ValueError):
        Roi(0, 0, 0, 5)


def test_measure_video_end_to_end(tmp_path, vessel_frame, vessel_roi):
    path = tmp_path / "synthetic.avi"
    height, width = vessel_frame.shape[:2]
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
    for _ in range(5):
        writer.write(vessel_frame)
    writer.release()

    info = get_video_info(path)
    diameters = measure_video(path, vessel_roi)

    assert (info.width, info.height, info.frame_count) == (width, height, 5)
    assert diameters.shape == (5,)
    assert np.all((diameters > 58) & (diameters < 70))


def test_insert_section_trims_and_splits_overlapping_sections():
    from bwave.models import RoiSection, insert_section

    a, b = Roi(0, 0, 5, 5), Roi(1, 1, 5, 5)
    sections = insert_section((RoiSection(0, 100, a),), RoiSection(40, 60, b))

    assert sections == (RoiSection(0, 40, a), RoiSection(40, 60, b), RoiSection(60, 100, a))


def test_roi_spans_groups_frames_by_roi():
    from bwave.models import RoiSection, roi_spans

    base, other = Roi(0, 0, 5, 5), Roi(1, 1, 5, 5)
    spans = roi_spans(base, (RoiSection(3, 6, other),), 0, 8)

    assert spans == [(0, 3, base), (3, 6, other), (6, 8, base)]


def test_remeasure_frames_only_changes_the_section(tmp_path, vessel_frame, vessel_roi):
    from bwave.io.video import remeasure_frames
    from bwave.models import RoiSection

    path = tmp_path / "synthetic.avi"
    height, width = vessel_frame.shape[:2]
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
    for _ in range(8):
        writer.write(vessel_frame)
    writer.release()
    diameters = measure_video(path, vessel_roi)
    # Inside the lumen only: no vessel walls, so these frames measure differently.
    lumen = Roi(60, 80, 100, 40)

    result = remeasure_frames(
        path, diameters, vessel_roi, (RoiSection(3, 6, lumen),), 0, len(diameters)
    )

    np.testing.assert_array_equal(result[[0, 1, 2, 6, 7]], diameters[[0, 1, 2, 6, 7]])
    assert not np.allclose(result[3:6], diameters[3:6], equal_nan=True)


def test_export_includes_section_rois():
    from bwave.models import RoiSection

    measurement = Measurement(
        np.zeros(10), Roi(1, 2, 3, 4), 0.01, (RoiSection(2, 5, Roi(5, 6, 7, 8)),)
    )

    data = np.load(io.BytesIO(measurement.to_npz_bytes()))
    np.testing.assert_array_equal(data["roi_sections"], [[2, 5, 5, 6, 7, 8]])
    mat = loadmat(io.BytesIO(measurement.to_mat_bytes()))
    np.testing.assert_array_equal(mat["roi_sections"], [[2, 5, 5, 6, 7, 8]])
