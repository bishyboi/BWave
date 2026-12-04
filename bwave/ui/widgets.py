"""Reusable Streamlit input widgets."""

from __future__ import annotations

import numpy as np
import streamlit as st

from bwave.models import FilterParams

_REVISION_KEY = "filter_revision"


def _key(name: str) -> str:
    # Reset bumps the revision so every filter widget is recreated with its default.
    return f"filter_{st.session_state.get(_REVISION_KEY, 0)}_{name}"


def _reset_filter_params() -> None:
    st.session_state[_REVISION_KEY] = st.session_state.get(_REVISION_KEY, 0) + 1


def _unit_format(unit: str) -> str:
    return "%.4f" if unit == "cm" else "%.1f"


def _unit_range_slider(
    label: str, name: str, bounds_px: tuple[float, float], scale: float, unit: str, help: str
) -> tuple[float, float]:
    """Range slider shown in ``unit`` whose value (returned in px) survives unit switches."""
    low, high = bounds_px[0] * scale, bounds_px[1] * scale
    canonical = _key(f"{name}_px")
    widget_key = _key(f"{name}_{unit}_{low:.6g}_{high:.6g}")
    if widget_key not in st.session_state:
        start, end = st.session_state.get(canonical, bounds_px)
        st.session_state[widget_key] = (
            float(np.clip(start * scale, low, high)),
            float(np.clip(end * scale, low, high)),
        )
    start, end = st.slider(
        label,
        min_value=low,
        max_value=high,
        step=(high - low) / 200,
        format=_unit_format(unit),
        key=widget_key,
        help=help,
    )
    st.session_state[canonical] = (start / scale, end / scale)
    return st.session_state[canonical]


def _unit_number_input(
    label: str, name: str, default_px: float, scale: float, unit: str, help: str
) -> float:
    """Positive number shown in ``unit`` whose value (returned in px) survives unit switches."""
    canonical = _key(f"{name}_px")
    widget_key = _key(f"{name}_{unit}")
    if widget_key not in st.session_state:
        st.session_state[widget_key] = float(st.session_state.get(canonical, default_px) * scale)
    value = st.number_input(
        label,
        min_value=0.0,
        step=float(default_px * scale / 10) or 0.1,
        format=_unit_format(unit),
        key=widget_key,
        help=help,
    )
    st.session_state[canonical] = value / scale
    return st.session_state[canonical]


def filter_params_form(
    raw: np.ndarray, scale: float, unit: str, fps: float
) -> tuple[FilterParams, tuple[float, float] | None]:
    """Compact single-column filter controls with a reset button; values apply live.

    Every stage is off until its checkbox is ticked, so by default no frame is removed.
    ``raw`` is the unfiltered diameter series in px; ``scale`` converts px to ``unit``.
    Returns the filter parameters and the band-pass view's pass band in Hz (or None).
    """
    defaults = FilterParams()
    n_frames = len(raw)
    finite = raw[np.isfinite(raw)]
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.markdown("**:material/tune: Filter**", width="content")
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            type="tertiary",
            on_click=_reset_filter_params,
            help="Restore the default filter settings.",
        )

    st.caption("Gross errors")
    diameter_range = None
    max_peak_prominence = None
    max_peak_width = None
    if finite.size and finite.max() > finite.min():
        if st.checkbox(
            "Diameter range",
            key=_key("range_enabled"),
            help="Keep frames whose diameter falls within this range. Frames that are "
            "too large or too small are excluded.",
        ):
            diameter_range = _unit_range_slider(
                f"Allowed diameter ({unit})",
                "range",
                (float(finite.min()), float(finite.max())),
                scale,
                unit,
                help="Drag the handles in to exclude extreme values.",
            )
        if st.checkbox(
            "Prominent peaks",
            key=_key("peaks_enabled"),
            help="Exclude peaks and dips that stand out from their surroundings by more "
            "than the limit, such as tracking jumps. Frames within each peak's width "
            "at half prominence are removed.",
        ):
            p5, p95 = np.percentile(finite, [5, 95])
            max_peak_prominence = _unit_number_input(
                f"Max prominence ({unit})",
                "prominence",
                float(max(1.5 * (p95 - p5), 1e-6)),
                scale,
                unit,
                help="Peaks or dips more prominent than this are excluded. The default "
                "is 1.5 × the 5–95th percentile spread.",
            )
            max_peak_width = (
                int(
                    st.number_input(
                        "Max peak width (frames)",
                        min_value=0,
                        value=10,
                        key=_key("peak_width"),
                        help="Only peaks at most this wide count, so slow physiological "
                        "changes are kept. 0 = any width.",
                    )
                )
                or None
            )

    st.caption("Statistical outliers")
    cutoff_frequency = defaults.cutoff_frequency
    highpass_std_factor = defaults.highpass_std_factor
    removal_padding = defaults.removal_padding
    band_std_factor = defaults.band_std_factor
    spike_filter = st.checkbox(
        "Spike removal",
        key=_key("spike_enabled"),
        help="Remove sudden frame-to-frame jumps found with a high-pass filter.",
    )
    if spike_filter:
        cutoff_frequency = st.number_input(
            "High-pass cutoff (normalized)",
            min_value=0.001,
            max_value=0.99,
            value=defaults.cutoff_frequency,
            step=0.01,
            format="%.3f",
            key=_key("cutoff_frequency"),
            help="Fraction of the Nyquist frequency used to isolate frame-to-frame spikes.",
        )
        highpass_std_factor = st.number_input(
            "Spike threshold (× std)",
            min_value=0.1,
            value=defaults.highpass_std_factor,
            step=0.1,
            key=_key("highpass_std_factor"),
            help="High-pass samples beyond this many standard deviations are removed.",
        )
        removal_padding = st.number_input(
            "Neighbour padding (frames)",
            min_value=0,
            value=defaults.removal_padding,
            key=_key("removal_padding"),
            help="Frames removed on each side of a detected spike.",
        )
    band_filter = st.checkbox(
        "Outlier band",
        key=_key("band_enabled"),
        help="Remove frames far from the median. The band is shaded on the raw chart.",
    )
    if band_filter:
        band_std_factor = st.number_input(
            "Band half-width (× std)",
            min_value=0.1,
            value=defaults.band_std_factor,
            step=0.1,
            key=_key("band_std_factor"),
            help="Samples outside median ± this many standard deviations are removed.",
        )

    st.caption("Output")
    cutoff_frame = 0
    if n_frames > 1 and st.checkbox(
        "Truncate recording",
        key=_key("truncate_enabled"),
        help="Ignore every frame after a chosen frame.",
    ):
        cutoff_frame = st.number_input(
            "Last frame to keep",
            min_value=1,
            max_value=n_frames,
            value=n_frames,
            # Frame count in the key keeps the bound valid when switching videos.
            key=_key(f"cutoff_frame_{n_frames}"),
        )
    median_filter = st.checkbox(
        "Rolling median smoothing",
        key=_key("median_filter"),
        help=f"Window is 1/{defaults.median_window_divisor} of the recording length.",
    )

    st.caption("View")
    bandpass_hz = None
    nyquist = fps / 2
    if nyquist > 0.2 and st.checkbox(
        "Band-pass filtered view",
        key=_key("bandpass_enabled"),
        help="Show the filtered signal after a zero-phase Butterworth band-pass in a "
        "panel between the raw and filtered views. For viewing only: metrics and "
        "exports are unchanged.",
    ):
        high_limit = round(nyquist * 0.98, 2)
        bandpass_hz = st.slider(
            "Pass band (Hz)",
            min_value=0.05,
            max_value=high_limit,
            value=(0.5, min(5.0, high_limit)),
            step=0.05,
            key=_key("bandpass_hz"),
            help=f"Frequencies kept. The upper limit is just below the Nyquist "
            f"frequency ({nyquist:g} Hz at {fps:g} fps). Heart-rate pulsation is "
            "typically 0.5–3 Hz.",
        )

    params = FilterParams(
        cutoff_frequency=cutoff_frequency,
        spike_filter=spike_filter,
        band_filter=band_filter,
        highpass_std_factor=highpass_std_factor,
        removal_padding=int(removal_padding),
        band_std_factor=band_std_factor,
        cutoff_frame=int(cutoff_frame) or None,
        median_filter=median_filter,
        diameter_range=diameter_range,
        max_peak_prominence=max_peak_prominence,
        max_peak_width=max_peak_width,
    )
    return params, bandpass_hz
