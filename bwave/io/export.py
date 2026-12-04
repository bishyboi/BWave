"""Serialization of measurement results (formats compatible with the original bwave.py)."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import savemat

from bwave.models import Roi, RoiSection

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9 ._()-]+")


@dataclass(frozen=True)
class Measurement:
    diameters: np.ndarray
    roi: Roi
    cm_per_px: float
    sections: tuple[RoiSection, ...] = ()

    def _payload(self) -> dict[str, object]:
        # Key names match files written by the original bwave.py.
        payload: dict[str, object] = {
            "diameters": self.diameters,
            "roi": np.asarray(self.roi.as_tuple()),
            "px_to_cm": self.cm_per_px,
        }
        if self.sections:
            # One row per section: start frame, stop frame (exclusive), x, y, width, height.
            payload["roi_sections"] = np.asarray(
                [(s.start, s.stop, *s.roi.as_tuple()) for s in self.sections]
            )
        return payload

    def to_npz_bytes(self) -> bytes:
        buffer = io.BytesIO()
        np.savez(buffer, **self._payload())
        return buffer.getvalue()

    def to_mat_bytes(self) -> bytes:
        buffer = io.BytesIO()
        savemat(buffer, self._payload())
        return buffer.getvalue()


def safe_name(name: str) -> str:
    """Strip characters that are unsafe in file or directory names."""
    cleaned = _UNSAFE_CHARS.sub("_", name).strip(" .")
    if not cleaned:
        raise ValueError(f"Invalid name: {name!r}")
    return cleaned


def save_measurement(
    measurement: Measurement, output_root: Path, subject: str, stem: str
) -> list[Path]:
    """Write ``<output_root>/<subject>/<stem>.npz`` and ``.mat``; return the written paths."""
    root = output_root.resolve()
    folder = (root / safe_name(subject)).resolve()
    if not folder.is_relative_to(root):
        raise ValueError(f"Subject folder escapes output directory: {subject!r}")
    folder.mkdir(parents=True, exist_ok=True)

    stem = safe_name(stem)
    paths = [folder / f"{stem}.npz", folder / f"{stem}.mat"]
    paths[0].write_bytes(measurement.to_npz_bytes())
    paths[1].write_bytes(measurement.to_mat_bytes())
    return paths
