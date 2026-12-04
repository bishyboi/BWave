"""Video access helpers built on OpenCV."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from bwave.models import Roi, RoiSection, roi_spans
from bwave.processing.diameter import measure_diameter


@dataclass(frozen=True)
class VideoInfo:
    frame_count: int
    fps: float
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


@contextmanager
def open_video(path: str | Path) -> Iterator[cv.VideoCapture]:
    capture = cv.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {path}")
    try:
        yield capture
    finally:
        capture.release()


def get_video_info(path: str | Path) -> VideoInfo:
    with open_video(path) as capture:
        return VideoInfo(
            frame_count=int(capture.get(cv.CAP_PROP_FRAME_COUNT)),
            fps=float(capture.get(cv.CAP_PROP_FPS)),
            width=int(capture.get(cv.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv.CAP_PROP_FRAME_HEIGHT)),
        )


def read_frame(path: str | Path, index: int = 0) -> np.ndarray:
    """Return frame ``index`` as a BGR array."""
    with open_video(path) as capture:
        capture.set(cv.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
    if not ok:
        raise OSError(f"Could not read frame {index} from {path}")
    return frame


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    with open_video(path) as capture:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame


def measure_video(
    path: str | Path,
    roi: Roi,
    on_progress: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Measure the pixel diameter inside ``roi`` for every frame of the video.

    ``on_progress`` is called with the number of frames processed so far.
    """
    diameters = []
    for index, frame in enumerate(iter_frames(path), start=1):
        diameters.append(measure_diameter(frame, roi))
        if on_progress:
            on_progress(index)
    return np.asarray(diameters, dtype=float)


def measure_frames(
    path: str | Path,
    roi: Roi,
    start: int,
    stop: int,
    on_progress: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Measure frames ``[start, stop)`` inside ``roi`` (shorter if the video ends first)."""
    diameters = []
    with open_video(path) as capture:
        capture.set(cv.CAP_PROP_POS_FRAMES, start)
        for _ in range(start, stop):
            ok, frame = capture.read()
            if not ok:
                break
            diameters.append(measure_diameter(frame, roi))
            if on_progress:
                on_progress(len(diameters))
    return np.asarray(diameters, dtype=float)


def remeasure_frames(
    path: str | Path,
    diameters: np.ndarray,
    base: Roi,
    sections: tuple[RoiSection, ...],
    start: int,
    stop: int,
    on_progress: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Return a copy of ``diameters`` with frames ``[start, stop)`` re-measured.

    Each frame uses the ROI of the section covering it, or ``base`` elsewhere.
    ``on_progress`` receives the number of frames re-measured so far.
    """
    result = np.asarray(diameters, dtype=float).copy()
    stop = min(stop, len(result))
    done = 0
    for span_start, span_stop, roi in roi_spans(base, sections, start, stop):
        offset = done
        measured = measure_frames(
            path,
            roi,
            span_start,
            span_stop,
            (lambda count, offset=offset: on_progress(offset + count)) if on_progress else None,
        )
        result[span_start : span_start + len(measured)] = measured
        done += span_stop - span_start
    return result
