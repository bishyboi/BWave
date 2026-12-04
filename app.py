"""BWave Streamlit app: measure brachial artery diameter from ultrasound video.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from bwave.io import VideoInfo, get_video_info, read_frame
from bwave.ui.sections import calibration_section, results_section, vessel_region_section
from bwave.ui.sources import select_video

st.set_page_config(page_title="BWave", page_icon=":material/vital_signs:", layout="wide")


@st.cache_data(show_spinner=False, max_entries=16)
def load_video_info(path: str) -> VideoInfo:
    return get_video_info(path)


@st.cache_data(show_spinner=False, max_entries=64)
def load_frame(path: str, index: int) -> np.ndarray:
    return read_frame(path, index)


with st.sidebar:
    st.title("BWave", icon=":material/vital_signs:")
    st.caption("Brachial artery diameter from ultrasound video")
    st.subheader("Video", icon=":material/movie:")
    selection = select_video()

if selection is None:
    st.info(
        "Upload a video or pick one from a local folder in the sidebar. Then calibrate the "
        "depth scale, frame the vessel, and measure every frame.",
        title="Select a video to begin",
        icon=":material/upload:",
    )
    st.stop()

video_path, video_stem = selection
try:
    video_info = load_video_info(str(video_path))
except OSError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

with st.sidebar:
    st.caption(
        f"{video_info.width}×{video_info.height} px · {video_info.frame_count} frames · "
        f"{video_info.fps:.1f} fps · {video_info.duration:.1f} s"
    )
    last_frame = video_info.frame_count - 1
    frame_index = (
        # Frame count in the key keeps the slider in range when switching videos.
        st.slider(
            "Reference frame",
            0,
            last_frame,
            0,
            key=f"frame_index_{last_frame}",
            help="Frame shown while calibrating and framing the vessel.",
        )
        if last_frame > 0
        else 0
    )

try:
    reference_frame = load_frame(str(video_path), frame_index)
except OSError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

calibrate_tab, vessel_tab, results_tab = st.tabs(
    [
        ":material/straighten: Calibrate",
        ":material/crop: Vessel region",
        ":material/monitoring: Results",
    ]
)
with calibrate_tab:
    cm_per_px = calibration_section(reference_frame, video_info)
with vessel_tab:
    vessel_roi = vessel_region_section(reference_frame, video_info, cm_per_px)
with results_tab:
    results_section(video_path, video_stem, video_info, vessel_roi, cm_per_px)
