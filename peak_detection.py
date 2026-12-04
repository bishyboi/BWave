"""Peak-detection UI: the reusable peak explorer used by the task pages."""

import warnings
from collections.abc import Mapping

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pages import theme
from utils import beat_quality, file_utils, peak_defaults, plotting
from utils import peak_detection as peak_logic
from utils.columns import BP_ALIASES, ECG_ALIASES, resolve_column_name
from utils.peak_detection import PeakOptions

_PLOT_MAX_POINTS = 4000
_BANDPASS_LIMITS_HZ = (0.5, 100.0)
_LABEL_COLORS = {
    beat_quality.OK: theme.RRI,
    beat_quality.EXTRA: theme.BEAT,
    beat_quality.MISSED: "#E69F00",
    beat_quality.ECTOPIC: theme.VAL_PRESSURE,
    beat_quality.SHORT: "#56B4E9",
    beat_quality.LONG: "#8C564B",
}


def _slider_bounds(time_min: float, time_max: float) -> tuple[float, float]:
    """Widen a zero-span time range so Streamlit sliders get distinct endpoints."""
    if time_max <= time_min:
        return time_min - 0.5, time_max + 0.5
    return time_min, time_max


def _clamp_range(value, low: float, high: float) -> tuple[float, float]:
    """Fit a saved range or single bound to a slider's ``[low, high]`` limits."""
    if isinstance(value, (list, tuple, np.ndarray)):
        start, end = sorted(float(item) for item in value)
    else:
        start, end = float(value), high
    start = min(max(start, low), high)
    end = min(max(end, low), high)
    return start, end


def _seed_peak_state(
    option_key: str,
    initial_options: Mapping,
    height_limits: tuple[float, float],
    other_limits: tuple[float, float],
) -> None:
    """Preload widget state from saved options without overriding existing state.

    Args:
        option_key: Prefix used for the widget keys.
        initial_options: Peak options to show as already enabled.
        height_limits: Slider limits for the height range.
        other_limits: Slider limits for the threshold and prominence ranges.
    """
    state = st.session_state

    def seed(name: str, value, *, enabled: bool = True) -> None:
        if enabled:
            state.setdefault(f"{option_key}_{name}_enabled", True)
        state.setdefault(f"{option_key}_{name}", value)

    for name, value in initial_options.items():
        if name == "height":
            seed(name, _clamp_range(value, *height_limits))
        elif name in ("threshold", "prominence"):
            seed(name, _clamp_range(value, *other_limits))
        elif name in ("distance", "width", "wlen", "plateau_size"):
            seed(name, max(1, int(value)))
        elif name == "rel_height":
            seed(name, min(max(float(value), 0.0), 2.0), enabled=False)
        elif name == "bandpass":
            seed(name, _clamp_range(value, *_BANDPASS_LIMITS_HZ))


def _with_default(key: str, default) -> str:
    """Give a widget key its default in session state and return the key.

    Saved options are seeded into the same keys, so the widgets take their
    values only from session state (passing value= too makes Streamlit warn).
    """
    st.session_state.setdefault(key, default)
    return key


def participant_initial_options(participant: str) -> tuple[PeakOptions, str | None]:
    """Return starting peak options with the participant's remembered distance.

    Returns:
        The options and a caption naming the remembered distance, or ``None``
        when the participant has no saved distances.
    """
    options, count = peak_defaults.participant_peak_defaults(participant)
    if not count:
        return options, None
    plural = "" if count == 1 else "s"
    return options, (
        f"Distance default: {options['distance']} samples "
        f"(median of {count} saved window{plural} for this participant)."
    )


def render_peak_parameters(
    option_key: str,
    signal_min: float,
    signal_max: float,
    initial_options: Mapping | None = None,
    *,
    note: str | None = None,
) -> PeakOptions:
    """Render the SciPy ``find_peaks`` option widgets and return their values.

    Args:
        option_key: Prefix that makes the widget keys unique.
        signal_min: Smallest signal value in the window.
        signal_max: Largest signal value in the window.
        initial_options: Options to start enabled; widgets that already hold
            state keep it. ``None`` uses ``DEFAULT_PEAK_OPTIONS``.
        note: Optional caption shown inside the parameter popover.

    Returns:
        The options enabled by the user.
    """
    if initial_options is None:
        initial_options = peak_logic.DEFAULT_PEAK_OPTIONS
    signal_range = signal_max - signal_min
    # Streamlit sliders require a nonzero range, even for a flat channel.
    amplitude_range = max(signal_range, abs(signal_min) * 0.01, 1e-12)
    height_min = signal_min if signal_range else signal_min - amplitude_range / 2
    height_max = signal_max if signal_range else signal_max + amplitude_range / 2
    amplitude_step = amplitude_range / 100
    peak_options: PeakOptions = {}
    if initial_options:
        _seed_peak_state(
            option_key,
            initial_options,
            (height_min, height_max),
            (0.0, max(signal_range, 1e-12)),
        )

    with st.popover("Peak detection parameters", icon=":material/tune:"):
        if note:
            st.caption(note)
        left_col, right_col = st.columns(2)
        with left_col:
            if st.checkbox(
                "Height",
                help="Keep peaks whose signal value falls within this range.",
                key=f"{option_key}_height_enabled",
            ):
                peak_options["height"] = st.slider(
                    "Height range",
                    min_value=height_min,
                    max_value=height_max,
                    step=amplitude_step,
                    key=_with_default(f"{option_key}_height", (height_min, height_max)),
                )
            if st.checkbox(
                "Threshold",
                help="Keep peaks with neighboring-sample differences in this range.",
                key=f"{option_key}_threshold_enabled",
            ):
                peak_options["threshold"] = st.slider(
                    "Threshold range",
                    min_value=0.0,
                    max_value=max(signal_range, 1e-12),
                    step=max(signal_range / 100, 1e-12),
                    key=_with_default(
                        f"{option_key}_threshold", (0.0, max(signal_range, 1e-12)),
                    ),
                )
            if st.checkbox(
                "Distance",
                help="Require at least this many samples between neighboring peaks.",
                key=f"{option_key}_distance_enabled",
            ):
                peak_options["distance"] = st.number_input(
                    "Minimum distance (samples)",
                    min_value=1,
                    step=1000,
                    key=_with_default(f"{option_key}_distance", 1),
                )
            if st.checkbox(
                "Prominence",
                help="Keep peaks whose prominence falls within this range.",
                key=f"{option_key}_prominence_enabled",
            ):
                peak_options["prominence"] = st.slider(
                    "Prominence range",
                    min_value=0.0,
                    max_value=max(signal_range, 1e-12),
                    step=max(signal_range / 100, 1e-12),
                    key=_with_default(
                        f"{option_key}_prominence", (0.0, max(signal_range, 1e-12)),
                    ),
                )

        with right_col:
            if st.checkbox(
                "Band-pass prefilter (EKG)",
                help=(
                    "Filter the signal to this frequency band before detecting "
                    "peaks, which suppresses T-waves and baseline wander; each "
                    "peak is then moved to the raw R-wave maximum. Height and "
                    "prominence apply to the filtered signal rescaled to the raw "
                    "amplitude. Leave off for blood-pressure channels."
                ),
                key=f"{option_key}_bandpass_enabled",
            ):
                peak_options["bandpass"] = st.slider(
                    "Pass band (Hz)",
                    min_value=_BANDPASS_LIMITS_HZ[0],
                    max_value=_BANDPASS_LIMITS_HZ[1],
                    step=0.5,
                    key=_with_default(
                        f"{option_key}_bandpass", beat_quality.DEFAULT_BANDPASS_HZ,
                    ),
                )
            if st.checkbox(
                "Width",
                help="Keep peaks whose width falls within this sample range.",
                key=f"{option_key}_width_enabled",
            ):
                peak_options["width"] = st.number_input(
                    "Minimum width (samples)",
                    min_value=1,
                    step=1000,
                    key=_with_default(f"{option_key}_width", 1),
                )
                peak_options["rel_height"] = st.slider(
                    "Relative height for width",
                    min_value=0.0,
                    max_value=2.0,
                    step=0.05,
                    key=_with_default(f"{option_key}_rel_height", 0.5),
                )
            if st.checkbox(
                "Prominence window length",
                help=(
                    "Limit the samples used to calculate prominence and width. "
                    "A value of 1 uses no window limit because SciPy requires "
                    "wlen to be greater than 1."
                ),
                key=f"{option_key}_wlen_enabled",
            ):
                window_length = st.number_input(
                    "Window length (samples)",
                    min_value=1,
                    step=1000,
                    key=_with_default(f"{option_key}_wlen", 1),
                )
                # SciPy's wlen must exceed one; one means no local window limit.
                if window_length > 1:
                    peak_options["wlen"] = window_length
            if st.checkbox(
                "Plateau size",
                help="Keep flat peaks whose plateau size falls within this range.",
                key=f"{option_key}_plateau_size_enabled",
            ):
                peak_options["plateau_size"] = st.number_input(
                    "Minimum plateau size (samples)",
                    min_value=1,
                    step=1000,
                    key=_with_default(f"{option_key}_plateau_size", 1),
                )
    return peak_options


def _render_fallback_choice(
    beats: dict | None,
    bp_column: str | None,
    checkbox_key: str,
    fallback_state_key: str | None,
) -> bool:
    """Suggest BP-derived beats for EKG dropout segments and return whether to use them.

    When confirmed, ``fallback_state_key`` receives
    ``{"bp_column": ..., "mode": "fallback"}``; otherwise it is cleared.
    """
    segments = beats["segments"] if beats is not None else []
    if not segments:
        if fallback_state_key is not None:
            st.session_state.pop(fallback_state_key, None)
        return False
    total = sum(end - start for start, end in segments)
    plural = "" if len(segments) == 1 else "s"
    st.warning(
        f"Possible EKG dropout in {len(segments)} segment{plural} "
        f"({total:.1f} s, shaded below). Beats from {bp_column} can replace the "
        "EKG beats there. If the shading covers false detections rather than lost "
        "signal, adjust the peak parameters (for example, the band-pass prefilter) first."
    )
    with st.expander("EKG dropout segments"):
        st.dataframe(
            pd.DataFrame(segments, columns=["Start (s)", "End (s)"]).assign(
                **{"Duration (s)": lambda frame: frame["End (s)"] - frame["Start (s)"]},
            ),
            hide_index=True,
        )
    use_bp = st.checkbox(
        f"Use {bp_column} beats in the EKG dropout segments",
        key=checkbox_key,
        help=(
            "Each pulse is timed at its steepest upstroke, then shifted back by the "
            "median EKG-to-upstroke delay so RRi stays continuous with the EKG beats. "
            "Flat or missing pressure (such as a Physiocal calibration) is skipped."
        ),
    )
    if fallback_state_key is not None:
        if use_bp:
            st.session_state[fallback_state_key] = {"bp_column": bp_column, "mode": "fallback"}
        else:
            st.session_state.pop(fallback_state_key, None)
    return use_bp


def _padded_scale(*columns: pd.Series, padding: float = 0.05) -> alt.Scale:
    """Return a y scale spanning every finite value in ``columns`` plus padding.

    An explicit domain keeps tall R-waves (and deep troughs) inside the panel
    instead of relying on Vega-Lite's automatic domain.
    """
    values = np.concatenate([np.asarray(column, dtype=float) for column in columns])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return alt.Scale(zero=False)
    low, high = float(values.min()), float(values.max())
    pad = (high - low) * padding or max(abs(high) * padding, 0.5)
    return alt.Scale(domain=[low - pad, high + pad], zero=False, nice=False)


def _beat_review_chart(
    column: str,
    view_bounds: tuple[float, float],
    line: pd.DataFrame,
    beats: pd.DataFrame,
    segments: pd.DataFrame,
    bp_panel: tuple[str, pd.DataFrame, pd.DataFrame] | None = None,
) -> alt.VConcatChart:
    """Stack the signal (and BP) panels over the RRi tachogram with a linked x zoom.

    Args:
        column: Name of the signal channel.
        view_bounds: Visible ``(start, end)`` time range.
        line: Reduced ``time_seconds``/``value`` signal for the view.
        beats: Beats in the view: ``time_seconds``, ``value`` (``NaN`` for beats
            not drawn on the signal), ``RRi``, ``median_RRi``, ``label``, ``source``.
        segments: EKG dropout spans with ``start``/``end`` columns.
        bp_panel: Optional BP channel name, reduced signal, and upstroke markers.
    """
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    x_scale = alt.Scale(domain=list(view_bounds), zero=False, nice=False)
    x_axis = alt.X("time_seconds:Q", title=None, scale=x_scale)
    color = alt.Color(
        "label:N",
        title="Beat",
        scale=alt.Scale(domain=list(_LABEL_COLORS), range=list(_LABEL_COLORS.values())),
    )
    tooltip = [
        alt.Tooltip("time_seconds:Q", title="Time (s)", format=".3f"),
        alt.Tooltip("RRi:Q", title="RRi (s)", format=".3f"),
        alt.Tooltip("median_RRi:Q", title="Local median RRi (s)", format=".3f"),
        alt.Tooltip("label:N", title="Flag"),
        alt.Tooltip("source:N", title="Source"),
    ]

    def with_segments(chart):
        if segments.empty:
            return chart
        shading = alt.Chart(segments).mark_rect(
            color=theme.DROPOUT, opacity=theme.DROPOUT_OPACITY,
        ).encode(
            x=alt.X("start:Q", scale=x_scale), x2="end:Q",
        )
        return shading + chart

    def signal_panel(name, signal, markers, marker_layer, trace_color):
        y_axis = alt.Y("value:Q", title=name, scale=_padded_scale(signal["value"], markers["value"]))
        trace = alt.Chart(signal).mark_line(clip=True, color=trace_color).encode(x=x_axis, y=y_axis)
        layer = trace + marker_layer(alt.Chart(markers), y_axis)
        return with_segments(layer).properties(height=220, width="container")

    drawn = beats.dropna(subset=["value"])
    panels = [signal_panel(
        column, line, drawn,
        lambda chart, y_axis: chart.mark_point(filled=True, size=40, clip=True).encode(
            x=x_axis, y=y_axis, color=color, tooltip=tooltip,
        ),
        theme.EKG,
    )]
    if bp_panel is not None:
        bp_name, bp_line, upstrokes = bp_panel
        panels.append(signal_panel(
            bp_name, bp_line, upstrokes,
            lambda chart, y_axis: chart.mark_point(
                shape="triangle-up", color=theme.BP_UPSTROKE, size=40, clip=True,
            ).encode(x=x_axis, y=y_axis),
            theme.BP,
        ))

    # Cap the RRi axis so one long gap does not flatten the rest; capped beats are
    # drawn at the cap as triangles and the tooltip keeps the true value.
    median_rri = beats["median_RRi"].median()
    cap = 3 * median_rri if np.isfinite(median_rri) and median_rri > 0 else np.inf
    beats = beats.assign(
        RRi_plot=beats["RRi"].clip(upper=cap),
        capped=np.where(beats["RRi"] > cap, "above axis", "in range"),
    )
    rri_axis = alt.Y("RRi_plot:Q", title="RRi (s)", scale=alt.Scale(zero=False))
    tachogram = alt.Chart(beats).encode(
        x=alt.X("time_seconds:Q", title="Time (seconds)", scale=x_scale),
    )
    tachogram = (
        tachogram.mark_line(color="lightgray", clip=True).encode(y=rri_axis)
        + tachogram.mark_line(color="gray", strokeDash=[4, 3], clip=True).encode(
            y="median_RRi:Q",
        )
        + tachogram.mark_point(filled=True, size=45, clip=True).encode(
            y=rri_axis, color=color, shape=alt.Shape(
                "capped:N", title="RRi",
                scale=alt.Scale(domain=["in range", "above axis"], range=["circle", "triangle-up"]),
            ),
            tooltip=tooltip,
        )
    )
    panels.append(with_segments(tachogram).properties(height=170, width="container"))
    chart = alt.vconcat(*panels)
    with warnings.catch_warnings():
        # Altair warns while sharing one zoom parameter across the panels, which is intended.
        warnings.filterwarnings("ignore", message="Automatically deduplicated selection")
        chart = chart.add_params(zoom)
    return chart.resolve_scale(x="shared").properties(
        autosize=alt.AutoSizeParams(type="fit-x", contains="padding"),
    ).configure_legend(orient="bottom")


def render_peak_explorer(
    participant: str,
    column: str,
    window: tuple[float, float],
    *,
    prefix: str,
    options_state_key: str | None = None,
    initial_options: Mapping | None = None,
    bp_column: str | None = None,
    fallback_state_key: str | None = None,
) -> PeakOptions | None:
    """Render peak controls and a chart of one committed window.

    Peaks are detected once over the whole window (cached) and the chart shows
    those inside the visible range, so what is displayed is what a later
    calculation over the same window and options will use. Below the signal, an
    RRi tachogram (linked x zoom) shows each beat's interval against the local
    median, with suspected false, missed, and ectopic beats colored; a table
    lists every flagged beat in the window. Flags never change calculations.

    Args:
        participant: Participant directory name under ``data/``.
        column: Signal column to analyze.
        window: Committed ``(start, end)`` window in seconds.
        prefix: Prefix that makes widget keys unique to the calling page.
        options_state_key: Optional session-state key that receives the chosen
            peak options as a plain dict.
        initial_options: Optional saved peak options to enable when the widgets
            for this window are first created; existing widget state wins.
            ``None`` uses the participant's remembered distance with the
            shared defaults (see ``participant_initial_options``).
        bp_column: Arterial pressure channel. When given, EKG dropout segments
            are detected and BP-derived beats are offered as a replacement, and
            a checkbox can switch every beat to the BP channel.
        fallback_state_key: Optional session-state key that holds
            ``{"bp_column": ..., "mode": "fallback" | "bp_only"}`` while BP beats
            are in use.

    Returns:
        The selected SciPy peak options, or ``None`` when the window has no data.
    """
    with st.spinner("Loading signal..."):
        arrays = file_utils.load_signal_window_arrays(
            participant, column, *window, dropna=False,
        )
    times, values = arrays["t"], arrays["y"]
    if times.size == 0 or not np.isfinite(values).any():
        if options_state_key is not None:
            st.session_state.pop(options_state_key, None)
        st.warning("No channel data is available for this window.")
        return None

    time_min, time_max = _slider_bounds(float(times[0]), float(times[-1]))
    time_span = time_max - time_min
    # Range-dependent widgets must reset when the committed window changes.
    data_key = f"{prefix}_{participant}_{column}_{window[0]!r}_{window[1]!r}"

    note = None
    if initial_options is None:
        initial_options, note = participant_initial_options(participant)
    # Toolbar, then notices and the chart, then navigation under the chart: the
    # chart is drawn into its slot after the navigation values are known.
    with st.container(horizontal=True, vertical_alignment="center"):
        peak_options = render_peak_parameters(
            f"{data_key}_peak", float(np.nanmin(values)), float(np.nanmax(values)),
            initial_options, note=note,
        )
        bp_only = False
        if bp_column is not None and bp_column != column:
            bp_only = st.checkbox(
                f"Use only {bp_column} for heartbeats (ignore EKG beats)",
                key=f"{data_key}_bp_only",
                help=(
                    "Every beat comes from the blood-pressure upstrokes, for recordings "
                    "whose EKG is unusable. Where the EKG is clean it is still used to "
                    "measure the EKG-to-upstroke delay, so beat rows stay at the "
                    "estimated R-wave as in EKG mode."
                ),
            )
        summary_slot = st.empty()
    notice_slot = st.container()
    chart_slot = st.container()

    x_col, window_col = st.columns([3, 1], vertical_alignment="bottom")
    window_size = window_col.number_input(
        "Window size (seconds)",
        min_value=0.0,
        max_value=time_span,
        value=time_span,
        step=0.5,
        format="%.3f",
        key=f"{data_key}_peak_window_size",
    )
    center_time = x_col.slider(
        "Time (seconds)",
        min_value=time_min,
        max_value=time_max,
        value=time_min + min(window_size / 2, time_span / 2),
        step=max(time_span / 1000, 0.001),
        format="%.3f",
        key=f"{data_key}_peak_center_time",
    )

    with st.spinner("Detecting peaks..."):
        indices = peak_logic.detect_window_peaks(
            participant, column, *window, peak_options,
        )
        beats = None
        if bp_column is not None and bp_column != column:
            beats = peak_logic.detect_window_beats(
                participant, column, *window, peak_options, bp_column, bp_only=bp_only,
            )
    if bp_only:
        use_bp = True
        if fallback_state_key is not None:
            st.session_state[fallback_state_key] = {"bp_column": bp_column, "mode": "bp_only"}
    else:
        with notice_slot:
            use_bp = _render_fallback_choice(
                beats, bp_column, f"{data_key}_bp_fallback", fallback_state_key,
            )
    if use_bp:
        beat_indices, sources = beats["indices"], beats["sources"]
    else:
        beat_indices = indices
        sources = np.full(indices.size, column, dtype=object)
    review = peak_logic.beat_review(times, times[beat_indices])
    review["source"] = sources
    review["value"] = np.where(sources == "bp", np.nan, values[beat_indices])

    half_window = window_size / 2
    first = int(np.searchsorted(times, max(center_time - half_window, time_min), side="left"))
    last = int(np.searchsorted(times, min(center_time + half_window, time_max), side="right"))
    if last <= first:
        # A zero-width view still shows the sample nearest the slider.
        first = min(int(np.searchsorted(times, center_time)), times.size - 1)
        last = first + 1
    view_bounds = (float(times[first]), float(times[last - 1]))
    if view_bounds[1] <= view_bounds[0]:
        view_bounds = (view_bounds[0] - 0.5, view_bounds[1] + 0.5)

    line = plotting.reduce_signal_for_plot(
        times[first:last], values[first:last], max_points=_PLOT_MAX_POINTS,
    )
    visible_beats = review[
        (review["time_seconds"] >= times[first]) & (review["time_seconds"] <= times[last - 1])
    ]
    segments = pd.DataFrame(
        beats["segments"] if beats is not None and not bp_only else [],
        columns=["start", "end"], dtype=float,
    )
    segments = segments[(segments["end"] >= view_bounds[0]) & (segments["start"] <= view_bounds[1])]
    segments = segments.clip(lower=view_bounds[0], upper=view_bounds[1])
    bp_panel = None
    if use_bp:
        bp_values = file_utils.load_signal_window_arrays(
            participant, bp_column, *window, dropna=False,
        )["y"]
        upstrokes = beats["bp_indices"]
        upstrokes = upstrokes[(upstrokes >= first) & (upstrokes < last)]
        bp_panel = (
            bp_column,
            plotting.reduce_signal_for_plot(
                times[first:last], bp_values[first:last], max_points=_PLOT_MAX_POINTS,
            ),
            pd.DataFrame({"time_seconds": times[upstrokes], "value": bp_values[upstrokes]}),
        )
    chart_slot.altair_chart(
        _beat_review_chart(column, view_bounds, line, visible_beats, segments, bp_panel),
        width="stretch",
        alt="Channel signal with detected peaks and the derived RRi",
    )

    flagged = review[review["label"] != beat_quality.OK]
    with st.expander(f"Flagged beats ({len(flagged)})"):
        if flagged.empty:
            st.write("No beats differ from the local median RRi by more than "
                     f"{beat_quality.DEFAULT_TOLERANCE:.0%}.")
        else:
            st.dataframe(
                flagged[["time_seconds", "RRi", "median_RRi", "label", "source"]].rename(
                    columns={
                        "time_seconds": "Time (s)",
                        "RRi": "RRi (s)",
                        "median_RRi": "Local median RRi (s)",
                        "label": "Flag",
                        "source": "Source",
                    },
                ),
                hide_index=True,
            )
        st.write(
            "Each RRi is compared with the median of the surrounding "
            f"{beat_quality.DEFAULT_MEDIAN_BEATS} beats. **extra**: two short "
            "intervals that add up to one (a false beat between them); **missed**: "
            "about a whole multiple of the median; **ectopic**: short then long "
            "(compensatory pause); **short**/**long**: other outliers. Move the "
            "time slider to a flagged time to inspect it. Flags do not change "
            "calculations."
        )

    summary = f"{len(indices)} peaks detected in the selected window."
    if len(review):
        summary += (
            f" {len(flagged)} of {len(review)} beats flagged "
            f"({len(flagged) / max(len(review), 1):.1%})."
        )
    if use_bp:
        bp_count = int((sources == "bp").sum())
        delay = beats["delay"]
        delay_text = (
            f"measured EKG-to-upstroke delay {delay * 1000:.0f} ms" if delay is not None
            else "default delay "
            f"{beat_quality.DEFAULT_PULSE_DELAY_SECONDS * 1000:.0f} ms (too few clean pairs to measure)"
        )
        summary += f" Using {len(beat_indices)} beats, {bp_count} from {bp_column} ({delay_text})."
    summary_slot.caption(summary)

    if options_state_key is not None:
        st.session_state[options_state_key] = dict(peak_options)
    return peak_options


def bp_fallback_column(columns, column: str) -> str | None:
    """Return the arterial pressure channel that can back up ``column`` if it is the EKG."""
    try:
        if column != resolve_column_name(columns, *ECG_ALIASES):
            return None
        return resolve_column_name(columns, *BP_ALIASES)
    except KeyError:
        return None
