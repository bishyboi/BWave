"""Sidebar video source selection."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

VIDEO_TYPES = ["avi", "mp4", "mov", "mkv", "wmv"]
UPLOAD_DIR = Path(tempfile.gettempdir()) / "bwave_uploads"


def select_video() -> tuple[Path, str] | None:
    """Return ``(video path, file stem)`` for the chosen video, or None."""
    source = st.segmented_control(
        "Source",
        ["Upload", "Local folder"],
        default="Upload",
        required=True,
        key="video_source",
        width="stretch",
    )
    if source == "Local folder":
        return _pick_local_video()
    return _pick_uploaded_video()


def _pick_uploaded_video() -> tuple[Path, str] | None:
    upload = st.file_uploader("Ultrasound video", type=VIDEO_TYPES)
    if upload is None:
        return None
    return _store_upload(upload), Path(upload.name).stem


def _pick_local_video() -> tuple[Path, str] | None:
    folder = Path(st.text_input("Folder", "raw_video"))
    if not folder.is_dir():
        st.warning(f"Folder `{folder}` does not exist.")
        return None

    videos = sorted(p for p in folder.iterdir() if p.suffix.lower().lstrip(".") in VIDEO_TYPES)
    if not videos:
        st.info(f"No videos found in `{folder}`.")
        return None

    path = st.selectbox("Video", videos, format_func=lambda p: p.name)
    return path, path.stem


def _store_upload(upload: UploadedFile) -> Path:
    """Copy the upload to disk (OpenCV needs a file path), replacing this session's last one."""
    UPLOAD_DIR.mkdir(exist_ok=True)
    path = UPLOAD_DIR / f"{upload.file_id}{Path(upload.name).suffix.lower()}"
    if path.exists():
        return path

    previous = st.session_state.get("uploaded_video_path")
    if previous:
        Path(previous).unlink(missing_ok=True)
    with path.open("wb") as out:
        shutil.copyfileobj(upload, out)
    st.session_state.uploaded_video_path = str(path)
    return path
