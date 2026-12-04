"""Main-area sections of the Streamlit app, one per workflow step."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from bwave.io import (
    Measurement,
    VideoInfo,
    measure_video,
    read_frame,
    remeasure_frames,
    safe_name,
    save_measurement,
)
from bwave.models import FilterParams, Roi, RoiSection, insert_section
from bwave.processing import analyze_frame, bandpass, filter_diameters_detailed, filtering
from bwave.ui import palette
from bwave.ui.context_menu import chart_context_menu
from bwave.ui.plots import diameter_review_figure, frame_analysis_figure, frame_with_rois
from bwave.ui.roi import image_roi_selector, roi_coordinates_popover
from bwave.ui.widgets import filter_params_form

PROGRESS_EVERY = 10
SELECTION_HINT = (
    "Drag outside the box to draw a new one, inside it to move it, or its edges to resize. "
    "Arrow keys nudge it (Shift = 10 px)."
)


@dataclass(frozen=True)
class MeasurementRun:
    """Raw per-frame diameters (px) for one video, its vessel region and section overrides."""

    video: Path
    roi: Roi
    diameters: np.ndarray
    sections: tuple[RoiSection, ...] = ()


def _fractional_roi(info: VideoInfo, x: float, y: float, w: float, h: float) -> Roi:
    """ROI given as fractions of the frame size."""
    return Roi(
        int(info.width * x),
        int(info.height * y),
        max(1, int(info.width * w)),
        max(1, int(info.height * h)),
    )


def calibration_section(frame: np.ndarray, info: VideoInfo) -> float:
    """Let the user frame the reference scale; return centimetres per pixel."""
    image_col, controls_col = st.columns([3, 1], gap="medium")
    with image_col:
        scale_roi = image_roi_selector(
            frame,
            _fractional_roi(info, 0.02, 0.1, 0.03, 0.5),
            key="scale",
            color=palette.SCALE,
            label="Reference scale selection",
        )
    with controls_col:
        st.caption(
            "Frame a known length of the depth scale with the **amber** box. " + SELECTION_HINT
        )
        scale_cm = st.number_input("Scale length (cm)", min_value=0.01, value=1.0, step=0.1)
        cm_per_px = scale_cm / scale_roi.height
        st.metric("Scale height (px)", scale_roi.height, border=True)
        st.metric("cm per pixel", f"{cm_per_px:.5f}", border=True)
        roi_coordinates_popover(frame, scale_roi, key="scale")
    return cm_per_px


def vessel_region_section(frame: np.ndarray, info: VideoInfo, cm_per_px: float) -> Roi:
    """Let the user frame the vessel and preview the measurement on ``frame``."""
    image_col, preview_col = st.columns([3, 2], gap="medium")
    with image_col:
        roi = image_roi_selector(
            frame,
            _fractional_roi(info, 0.35, 0.3, 0.3, 0.4),
            key="vessel",
            color=palette.VESSEL,
            label="Vessel region selection",
        )
    with preview_col:
        st.caption(
            "Frame a straight segment of the artery, both walls included, with the **pink** box. "
            + SELECTION_HINT
        )
        _frame_preview(frame, roi, cm_per_px)
        roi_coordinates_popover(frame, roi, key="vessel")
    return roi


def _frame_preview(
    frame: np.ndarray, roi: Roi, cm_per_px: float, key: str = "analysis_preview"
) -> None:
    try:
        analysis = analyze_frame(frame, roi)
    except ValueError as exc:
        st.warning(f"Could not segment this region: {exc}", icon=":material/warning:")
        return

    if analysis.fit is None:
        st.warning(
            "Fewer than two vessel walls were detected. Adjust the region.",
            icon=":material/warning:",
        )
    else:
        px_col, cm_col = st.columns(2)
        px_col.metric("Diameter (px)", f"{analysis.diameter:.2f}", border=True)
        cm_col.metric("Diameter (cm)", f"{analysis.diameter * cm_per_px:.4f}", border=True)
    st.plotly_chart(frame_analysis_figure(analysis), key=key)


def _progress_callback(bar, total: int, label: str):
    def on_progress(done: int) -> None:
        if done % PROGRESS_EVERY:
            return
        # Frame count metadata can be missing (0) or slightly off.
        if total:
            bar.progress(min(done / total, 1.0), f"{label} {done} / {total}")
        else:
            bar.progress(0.0, f"{label} {done}")

    return on_progress


def _run_measurement(
    path: Path, roi: Roi, info: VideoInfo, slot, sections: tuple[RoiSection, ...] = ()
) -> MeasurementRun:
    """Measure every frame with ``roi``, then re-apply any section overrides."""
    bar = slot.progress(0.0, text="Measuring frames...")
    diameters = measure_video(path, roi, _progress_callback(bar, info.frame_count, "Frame"))
    for section in sections:
        bar.progress(0.0, f"Re-applying section ROI, frames {section.start}–{section.stop - 1}")
        diameters = remeasure_frames(path, diameters, roi, sections, section.start, section.stop)
    slot.empty()
    return MeasurementRun(path, roi, diameters, sections)


@st.cache_data(show_spinner=False, max_entries=32)
def _load_frame(path: str, index: int) -> np.ndarray:
    return read_frame(path, index)


def _update_sections(
    run: MeasurementRun,
    sections: tuple[RoiSection, ...],
    start: int,
    stop: int,
    slot,
) -> MeasurementRun:
    """Re-measure frames ``[start, stop)`` under ``sections`` and return the updated run."""
    bar = slot.progress(0.0, text="Re-measuring section...")
    diameters = remeasure_frames(
        run.video,
        run.diameters,
        run.roi,
        sections,
        start,
        stop,
        _progress_callback(bar, stop - start, "Frame"),
    )
    slot.empty()
    return replace(run, diameters=diameters, sections=sections)


def _format_frames(start: int, stop: int, fps: float) -> str:
    """Human-readable inclusive frame range ``[start, stop)`` with times."""
    text = f"frames {start}–{stop - 1}"
    if fps > 0:
        text += f" ({start / fps:.2f}–{(stop - 1) / fps:.2f} s)"
    return text


def _section_trace_chart(values: np.ndarray, first: int, marker: int) -> alt.LayerChart:
    """Raw diameters for a frame range on a y axis fitted to the data, not to zero.

    A minimum padding keeps near-constant traces from being zoomed into pure noise.
    The dashed rule marks the preview frame.
    """
    finite = values[np.isfinite(values)]
    low, high = float(finite.min()), float(finite.max())
    pad = max((high - low) * 0.15, 1.0)
    data = pd.DataFrame({"Frame": np.arange(first, first + len(values)), "Raw (px)": values})
    y = alt.Y("Raw (px):Q", scale=alt.Scale(domain=[low - pad, high + pad], zero=False, nice=False))
    line = (
        alt.Chart(data)
        .mark_line(color=palette.RAW, clip=True)
        .encode(x=alt.X("Frame:Q", scale=alt.Scale(zero=False, nice=False)), y=y)
    )
    rule = (
        alt.Chart(pd.DataFrame({"Frame": [marker]}))
        .mark_rule(color=palette.VESSEL, strokeDash=[4, 3])
        .encode(x="Frame:Q")
    )
    return (line + rule).properties(height=130)


def _range_around(frame: int, n_frames: int) -> tuple[int, int]:
    """Inclusive frame range of about a tenth of the recording centred on ``frame``."""
    half_width = max(n_frames // 20, 5)
    return max(0, frame - half_width), min(n_frames - 1, frame + half_width)


@st.dialog("Fix a section", width="large", icon=":material/healing:")
def _section_dialog(
    run: MeasurementRun,
    info: VideoInfo,
    cm_per_px: float,
    index: int | None,
    initial_range: tuple[int, int] | None = None,
):
    """Pick a frame range and draw the ROI to use there; re-measure only those frames.

    ``index`` edits an existing section; ``initial_range`` (inclusive frames) sets
    where a new range starts.
    """
    n_frames = len(run.diameters)
    editing = run.sections[index] if index is not None else None
    if editing is not None:
        default = (editing.start, editing.stop - 1)
    elif initial_range is not None:
        low, high = sorted(int(np.clip(f, 0, n_frames - 1)) for f in initial_range)
        default = (low, high)
    else:
        default = (n_frames // 3, min(n_frames - 1, n_frames // 3 + max(n_frames // 10, 1)))

    first, last = st.slider(
        "Frames to fix",
        0,
        n_frames - 1,
        default,
        key=f"fixsec_range_{index}_{default}_{n_frames}",
        help="Inclusive frame range that will be measured with the ROI drawn below.",
    )
    count = last - first + 1
    plural = "" if count == 1 else "s"
    st.caption(
        f"{_format_frames(first, last + 1, info.fps).capitalize()} · {count} frame{plural}. "
        "Draw the ROI on a frame from this section, then measure."
    )

    image_col, preview_col = st.columns([3, 2], gap="medium")
    with image_col:
        preview_index = (
            st.slider(
                "Preview frame",
                first,
                last,
                (first + last) // 2,
                key=f"fixsec_preview_{index}_{first}_{last}",
            )
            if last > first
            else first
        )
        frame = _load_frame(str(run.video), preview_index)
        roi = image_roi_selector(
            frame,
            editing.roi if editing is not None else run.roi,
            key="fixsec",
            color=palette.VESSEL,
            label="Section vessel region selection",
            max_viewport_height=0.45,
        )
        roi_coordinates_popover(frame, roi, key="fixsec")
    with preview_col:
        current = run.diameters[first : last + 1]
        if np.isnan(current).all():
            st.caption(":material/warning: No frame in this range has a measurement yet.")
        else:
            st.altair_chart(
                _section_trace_chart(current, first, preview_index),
                alt="Current raw diameter across the selected frames",
            )
        _frame_preview(frame, roi, cm_per_px, key="fixsec_analysis")

    slot = st.empty()
    with st.container(horizontal=True):
        if st.button(
            f"Measure {count} frame{plural} with this ROI",
            type="primary",
            icon=":material/play_arrow:",
        ):
            others = tuple(s for i, s in enumerate(run.sections) if i != index)
            sections = insert_section(others, RoiSection(first, last + 1, roi))
            start = min(first, editing.start) if editing else first
            stop = max(last + 1, editing.stop) if editing else last + 1
            st.session_state.measurement = _update_sections(run, sections, start, stop, slot)
            st.rerun()
        if editing is not None and st.button(
            "Remove section", icon=":material/delete:", type="tertiary"
        ):
            sections = tuple(s for i, s in enumerate(run.sections) if i != index)
            st.session_state.measurement = _update_sections(
                run, sections, editing.start, editing.stop, slot
            )
            st.rerun()


def _open_section_dialog(
    run: MeasurementRun,
    info: VideoInfo,
    cm_per_px: float,
    index: int | None,
    initial_range: tuple[int, int] | None = None,
) -> None:
    # Start each dialog from the section's (or base) ROI rather than the last one drawn.
    for key in [k for k in st.session_state if str(k).startswith("fixsec")]:
        del st.session_state[key]
    _section_dialog(run, info, cm_per_px, index, initial_range)


def _roi_for_frame(run: MeasurementRun, frame: int) -> tuple[Roi, str]:
    """The ROI used to measure ``frame`` and a label naming where it comes from."""
    for number, section in enumerate(run.sections, start=1):
        if section.start <= frame < section.stop:
            return section.roi, f"Section ROI {number}"
    return run.roi, "Main vessel region"


def _step_inspected_frame(step: int, n_frames: int) -> None:
    frame = st.session_state.get("inspect_frame", 0) + step
    st.session_state.inspect_frame = int(np.clip(frame, 0, n_frames - 1))


@st.dialog("Inspect frame", width="large", icon=":material/search:")
def _inspect_dialog(
    run: MeasurementRun, info: VideoInfo, cm_per_px: float, flags: np.ndarray | None
) -> None:
    """The vessel-region analysis view for one measured frame, with frame stepping."""
    n_frames = len(run.diameters)
    index = int(np.clip(st.session_state.get("inspect_frame", 0), 0, n_frames - 1))
    roi, source = _roi_for_frame(run, index)

    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Previous",
            icon=":material/chevron_left:",
            on_click=_step_inspected_frame,
            args=(-1, n_frames),
            disabled=index == 0,
            shortcut="Left",
        )
        time = f" · {index / info.fps:.2f} s" if info.fps > 0 else ""
        st.markdown(f"**Frame {index}**{time} · {source}", width="content")
        st.button(
            "Next",
            icon=":material/chevron_right:",
            icon_position="right",
            on_click=_step_inspected_frame,
            args=(1, n_frames),
            disabled=index == n_frames - 1,
            shortcut="Right",
        )

    recorded = run.diameters[index]
    details = (
        f"Recorded raw diameter: **{recorded:.2f} px** ({recorded * cm_per_px:.4f} cm)"
        if np.isfinite(recorded)
        else "Recorded raw diameter: **missing** (no measurement)"
    )
    if flags is not None and index < len(flags):
        flag = flags[index]
        color = "green" if flag == filtering.KEPT else palette.FLAG_COLORS[flag][1]
        details += f" · :{color}-badge[{flag.capitalize()}]"
    st.markdown(details + f" · ROI {roi.width}×{roi.height} px at ({roi.x}, {roi.y})")

    frame = _load_frame(str(run.video), index)
    image_col, analysis_col = st.columns([3, 2], gap="medium")
    with image_col:
        st.plotly_chart(
            frame_with_rois(frame, [(roi, palette.VESSEL, "")], height=380),
            key="inspect_frame_view",
        )
    with analysis_col:
        _frame_preview(frame, roi, cm_per_px, key="inspect_analysis")

    if st.button(
        "Fix a section around this frame",
        icon=":material/healing:",
        help="Close this view and draw a different ROI for the frames around this one.",
    ):
        st.session_state.fix_around = index
        st.rerun()


def _section_list(run: MeasurementRun, info: VideoInfo, cm_per_px: float) -> None:
    """One row per section override with edit and remove actions."""
    for index, section in enumerate(run.sections):
        roi = section.roi
        with st.container(horizontal=True, vertical_alignment="center", border=True, gap="small"):
            st.markdown(
                f":material/crop: **Section ROI {index + 1}** · "
                f"{_format_frames(section.start, section.stop, info.fps)} · "
                f"{roi.width}×{roi.height} px at ({roi.x}, {roi.y})",
                width="stretch",
            )
            if st.button("Edit", icon=":material/edit:", key=f"section_edit_{index}"):
                _open_section_dialog(run, info, cm_per_px, index)
            if st.button(
                "Remove", icon=":material/delete:", type="tertiary", key=f"section_rm_{index}"
            ):
                with st.spinner("Re-measuring with the main vessel region..."):
                    sections = run.sections[:index] + run.sections[index + 1 :]
                    st.session_state.measurement = _update_sections(
                        run, sections, section.start, section.stop, st.empty()
                    )
                st.rerun()


def results_section(path: Path, stem: str, info: VideoInfo, roi: Roi, cm_per_px: float) -> None:
    run: MeasurementRun | None = st.session_state.get("measurement")
    has_run = run is not None and run.video == path
    stale = has_run and run.roi != roi

    toolbar = st.container(horizontal=True, vertical_alignment="center")
    progress_slot = st.empty()
    if toolbar.button(
        "Re-measure" if has_run else "Measure all frames",
        type="secondary" if has_run and not stale else "primary",
        icon=":material/play_arrow:",
        shortcut="M",
        help="Measure the vessel diameter in every frame with the current region.",
    ):
        previous = run.sections if has_run else ()
        st.session_state.measurement = _run_measurement(path, roi, info, progress_slot, previous)
        # Rerun so the toolbar reflects the new result (button label and emphasis).
        st.rerun()

    if not has_run:
        st.info(
            f"Calibration: {cm_per_px:.5f} cm/px · vessel region {roi.width}×{roi.height} px "
            f"at ({roi.x}, {roi.y}). Press **Measure all frames** (or **M**) to analyze "
            f"all {info.frame_count} frames.",
            title="Ready to measure",
            icon=":material/play_circle:",
        )
        return

    with toolbar:
        unit = st.segmented_control(
            "Units",
            ["cm", "px"],
            default="cm",
            required=True,
            key="units",
            label_visibility="collapsed",
        )
        if st.button(
            "Fix a section",
            icon=":material/healing:",
            help="Draw a different vessel region for a range of frames that measured badly.",
        ):
            _open_section_dialog(run, info, cm_per_px, None)
        elif "fix_around" in st.session_state:
            # Handed over from the inspect dialog (a dialog cannot open another directly).
            frame = st.session_state.pop("fix_around")
            _open_section_dialog(
                run, info, cm_per_px, None, _range_around(frame, len(run.diameters))
            )
        if stale:
            st.badge(
                "Vessel region changed — re-measure to update",
                icon=":material/warning:",
                color="orange",
            )
        st.space("stretch")
        with st.popover("Export", icon=":material/download:", type="primary"):
            _export_section(Measurement(run.diameters, run.roi, cm_per_px, run.sections), stem)

    chart_col, filter_col = st.columns([3, 1], gap="medium")
    scale = cm_per_px if unit == "cm" else 1.0
    with filter_col, st.container(border=True):
        params, bandpass_hz = filter_params_form(run.diameters, scale, unit, info.fps)
    with chart_col:
        flags = _filtered_results(
            run.diameters, params, bandpass_hz, info.fps, cm_per_px, unit, run.sections
        )
        choice = chart_context_menu(
            "diameters",
            fps=info.fps,
            n_frames=len(run.diameters),
            items=[
                {"action": "inspect", "label": "Inspect frame {frame} ({time} s)"},
                {"action": "fix", "label": "Fix a section around frame {frame}"},
                {
                    "action": "fix_view",
                    "label": "Fix all frames in view (frames {start}–{end})",
                    "requires_zoom": True,
                },
            ],
            key="diameters_menu",
        )
        action = choice.get("action") if choice else None
        n_frames = len(run.diameters)
        if action == "inspect":
            st.session_state.inspect_frame = int(choice["frame"])
            _inspect_dialog(run, info, cm_per_px, flags)
        elif action == "fix":
            frame_range = _range_around(int(choice["frame"]), n_frames)
            _open_section_dialog(run, info, cm_per_px, None, frame_range)
        elif action == "fix_view":
            frame_range = (int(choice["start"]), int(choice["end"]))
            _open_section_dialog(run, info, cm_per_px, None, frame_range)
        if flags is not None:
            _missing_band_prompt(run, info, cm_per_px, flags)
        _section_list(run, info, cm_per_px)


_MAX_MISSING_PROMPTS = 5


def _missing_band_prompt(
    run: MeasurementRun, info: VideoInfo, cm_per_px: float, flags: np.ndarray
) -> None:
    """Offer a one-click ROI fix for each stretch of consecutive missing frames."""
    runs = filtering.missing_runs(flags)
    if not runs:
        return
    with st.container(border=True):
        st.markdown(
            f":orange[:material/warning:] **{len(runs)} stretch"
            f"{'' if len(runs) == 1 else 'es'} of missing frames.** "
            "Draw a new ROI for a stretch to re-measure just those frames."
        )
        for first, last in runs[:_MAX_MISSING_PROMPTS]:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(
                    f"{_format_frames(first, last + 1, info.fps).capitalize()} · "
                    f"{last - first + 1} missing",
                    width="stretch",
                )
                if st.button(
                    "Draw new ROI",
                    icon=":material/healing:",
                    key=f"fix_missing_{first}_{last}",
                    help="Open Fix a section with these frames already selected.",
                ):
                    _open_section_dialog(run, info, cm_per_px, None, (first, last))
        if len(runs) > _MAX_MISSING_PROMPTS:
            st.caption(
                f"{len(runs) - _MAX_MISSING_PROMPTS} more stretches; fix these first or "
                "see Flagged frames above."
            )


def _filtered_results(
    raw: np.ndarray,
    params: FilterParams,
    bandpass_hz: tuple[float, float] | None,
    fps: float,
    cm_per_px: float,
    unit: str,
    sections: tuple[RoiSection, ...] = (),
) -> np.ndarray | None:
    """Metrics, review chart and flag summary; returns the per-frame flags (None on error)."""
    try:
        result = filter_diameters_detailed(raw, params)
    except ValueError as exc:
        st.error(f"Filtering failed: {exc}", icon=":material/error:")
        return None
    filtered = result.filtered

    bandpassed = None
    if bandpass_hz is not None:
        try:
            bandpassed = bandpass(filtered, fps, bandpass_hz)
        except ValueError as exc:
            st.warning(f"Band-pass view unavailable: {exc}", icon=":material/warning:")

    scale = cm_per_px if unit == "cm" else 1.0
    digits = 4 if unit == "cm" else 2
    kept = np.count_nonzero(~np.isnan(filtered))
    frames = np.arange(len(raw))
    time, time_label = (frames / fps, "Time (s)") if fps > 0 else (frames, "Frame")

    if kept == 0:
        st.warning(
            "Every frame was rejected by the filter. Loosen the filter settings.",
            icon=":material/warning:",
        )
    else:
        mean_col, median_col, kept_col, scale_col = st.columns(4)
        mean_col.metric(
            "Mean diameter", f"{np.nanmean(filtered) * scale:.{digits}f} {unit}", border=True
        )
        median_col.metric(
            "Median diameter", f"{np.nanmedian(filtered) * scale:.{digits}f} {unit}", border=True
        )
        kept_col.metric("Frames kept", f"{kept} / {len(raw)}", border=True)
        scale_col.metric("cm per pixel", f"{cm_per_px:.5f}", border=True)

    st.plotly_chart(
        diameter_review_figure(
            time,
            raw,
            result,
            scale=scale,
            unit=unit,
            time_label=time_label,
            diameter_range=params.diameter_range,
            bandpassed=bandpassed,
            sections=sections,
        ),
        key="diameters",
    )
    st.caption(
        ":material/mouse: Right-click the chart to inspect the measurement at a frame "
        "or fix a section around it. Zoom in first (drag across the chart) to fix every "
        "frame in view at once."
    )
    _flag_review(result.flags, raw, time, time_label, scale, unit, digits)
    return result.flags


def _flag_review(
    flags: np.ndarray,
    raw: np.ndarray,
    time: np.ndarray,
    time_label: str,
    scale: float,
    unit: str,
    digits: int,
) -> None:
    """Per-reason counts as colored badges, plus a table of every flagged frame."""
    flagged = flags != filtering.KEPT
    counts = {flag: int(np.count_nonzero(flags == flag)) for flag in filtering.FLAGS}
    badges = " ".join(
        f":{palette.FLAG_COLORS[flag][1]}-badge[{flag.capitalize()} {count}]"
        for flag, count in counts.items()
        if count
    )
    total = int(flagged.sum())
    st.markdown(
        f"{total} of {len(flags)} frames flagged ({total / max(len(flags), 1):.1%}). {badges}"
        if total
        else "No frames flagged."
    )
    with st.expander(f"Flagged frames ({total})", icon=":material/flag:"):
        if total:
            index = np.flatnonzero(flagged)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Frame": index,
                        time_label: time[index],
                        f"Raw ({unit})": np.round(raw[index] * scale, digits),
                        "Flag": flags[index],
                    }
                ),
                hide_index=True,
                height=min(36 * (total + 1) + 3, 280),
            )
        st.caption(
            "**Missing**: no diameter could be measured (shaded). **Out of range**: "
            "outside the allowed diameter range (dashed lines). **Prominent peak**: part "
            "of a peak or dip larger than the prominence limit. **Spike**: sudden "
            "frame-to-frame jump found by the high-pass filter; **spike neighbour**: "
            "padding around it. **Outside band**: beyond median ± k·std (shaded band). "
            "**Truncated**: after the last frame to keep (shaded). Zoom into the raw "
            "chart to inspect a flagged frame."
        )


def _export_section(measurement: Measurement, stem: str) -> None:
    file_stem = st.text_input("File name", stem)
    subject = st.text_input("Subject ID", stem.split(" ")[0])
    try:
        file_stem = safe_name(file_stem)
    except ValueError:
        st.error("Enter a valid file name.", icon=":material/error:")
        return

    with st.container(horizontal=True):
        st.download_button(
            ".npz",
            measurement.to_npz_bytes(),
            file_name=f"{file_stem}.npz",
            mime="application/octet-stream",
            icon=":material/download:",
            width="stretch",
        )
        st.download_button(
            ".mat",
            measurement.to_mat_bytes(),
            file_name=f"{file_stem}.mat",
            mime="application/octet-stream",
            icon=":material/download:",
            width="stretch",
        )
    with st.container(horizontal=True, vertical_alignment="bottom"):
        output_dir = st.text_input("Output folder", "bloodflow_data")
        save = st.button("Save both", icon=":material/save:")
    if save:
        try:
            paths = save_measurement(measurement, Path(output_dir), subject, file_stem)
        except (OSError, ValueError) as exc:
            st.error(f"Could not save: {exc}", icon=":material/error:")
        else:
            st.success("Saved " + ", ".join(f"`{p}`" for p in paths), icon=":material/check:")
