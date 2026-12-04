"""Plotly figures used by the Streamlit app."""

from __future__ import annotations

from collections.abc import Sequence

import cv2 as cv
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bwave.models import Roi, RoiSection
from bwave.processing import filtering
from bwave.processing.diameter import FrameAnalysis
from bwave.processing.filtering import FilterResult
from bwave.ui import palette

_EDGE_RGB = palette.hex_to_rgb(palette.EDGES)
_WALL_RGB = palette.hex_to_rgb(palette.VESSEL)


def _image_figure(rgb: np.ndarray, height: int = 520) -> go.Figure:
    fig = px.imshow(rgb)
    fig.update_layout(height=height, margin={"l": 0, "r": 0, "t": 0, "b": 0}, dragmode="zoom")
    return fig


def _legend_swatch(name: str, color: str, *, dash: str | None = None) -> go.Scatter:
    """Legend-only trace describing a color painted into the image."""
    if dash:
        return go.Scatter(
            x=[None], y=[None], mode="lines", name=name, line={"color": color, "dash": dash}
        )
    return go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        name=name,
        marker={"color": color, "symbol": "square", "size": 10},
    )


def frame_with_rois(
    frame: np.ndarray, rois: Sequence[tuple[Roi, str, str]], height: int = 520
) -> go.Figure:
    """Show a BGR frame with ``(roi, color, label)`` rectangles drawn on top."""
    fig = _image_figure(cv.cvtColor(frame, cv.COLOR_BGR2RGB), height=height)
    for roi, color, label in rois:
        fig.add_shape(
            type="rect",
            x0=roi.x - 0.5,
            y0=roi.y - 0.5,
            x1=roi.x + roi.width - 0.5,
            y1=roi.y + roi.height - 0.5,
            line={"color": color, "width": 2},
            label={"text": label, "textposition": "top left", "font": {"color": color}},
        )
    return fig


def frame_analysis_figure(analysis: FrameAnalysis) -> go.Figure:
    """Enhanced ROI with detected boundaries, selected walls and fitted lines.

    The analysis runs on the transposed ROI; everything is transposed back here
    so the figure has the same orientation as the video.
    """
    gray = analysis.enhanced.T
    height, width = gray.shape
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[analysis.boundaries.T] = _EDGE_RGB
    rgb[analysis.walls.T > 0] = _WALL_RGB

    fig = _image_figure(rgb, height=300)
    fig.add_trace(_legend_swatch("Edges", palette.EDGES))
    fig.add_trace(_legend_swatch("Vessel walls", palette.VESSEL))

    if analysis.fit is not None:
        fit = analysis.fit
        # Fit coordinates refer to the transposed image: swap rows and columns for display.
        last = (width if fit.row_major else height) - 1
        for index, intercept in enumerate(fit.intercepts):
            ends = [intercept, fit.slope * last + intercept]
            x, y = ([0, last], ends) if fit.row_major else (ends, [0, last])
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    name="Fitted walls",
                    legendgroup="fit",
                    line={"color": palette.FIT, "width": 2, "dash": "dash"},
                    showlegend=index == 0,
                    hoverinfo="skip",
                )
            )

    fig.update_xaxes(range=[-0.5, width - 0.5])
    fig.update_yaxes(range=[height - 0.5, -0.5])
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 28, "b": 0},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
    )
    return fig


_MARKER_SYMBOLS = {
    filtering.OUT_OF_RANGE: "diamond",
    filtering.PEAK: "star",
    filtering.SPIKE: "x",
    filtering.NEIGHBOUR: "circle-open",
    filtering.OUTSIDE_BAND: "square",
}
_SHADED_FLAGS = (filtering.MISSING, filtering.TRUNCATED)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, stop)`` index pairs of consecutive True values."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def diameter_review_figure(
    time: np.ndarray,
    raw: np.ndarray,
    result: FilterResult,
    *,
    scale: float,
    unit: str,
    time_label: str,
    diameter_range: tuple[float, float] | None = None,
    bandpassed: np.ndarray | None = None,
    sections: Sequence[RoiSection] = (),
) -> go.Figure:
    """Raw diameters annotated with what the filter removes, above the filtered result.

    With ``bandpassed`` (the filtered series after a band-pass, zero-centred) a
    panel between raw and filtered shows it. ``sections`` (frames measured with
    their own ROI) are outlined on every panel. ``raw``, ``result``,
    ``diameter_range`` and ``bandpassed`` are in px; ``scale`` converts to ``unit``.
    """
    rows = 2 if bandpassed is None else 3
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07 if rows == 2 else 0.05,
        row_heights=[0.56, 0.44] if rows == 2 else [0.42, 0.29, 0.29],
    )
    step = float(time[1] - time[0]) if len(time) > 1 else 1.0
    flags = result.flags

    for flag in _SHADED_FLAGS:
        color = palette.FLAG_COLORS[flag][0]
        for start, stop in _runs(flags == flag):
            fig.add_vrect(
                x0=time[start] - step / 2,
                x1=time[stop - 1] + step / 2,
                fillcolor=color,
                opacity=0.3,
                line_width=0,
                layer="below",
                row="all",
                col=1,
                # Shapes are added before traces; keep them on still-empty subplots.
                exclude_empty_subplots=False,
            )
    for number, section in enumerate(sections, start=1):
        stop = min(section.stop, len(time)) - 1
        if stop < section.start:
            continue
        for row in range(1, rows + 1):
            # Label the section once, on the top panel.
            label = (
                {
                    "annotation_text": f"ROI {number}",
                    "annotation_position": "top left",
                    "annotation_font": {"color": palette.VESSEL, "size": 11},
                }
                if row == 1
                else {}
            )
            fig.add_vrect(
                x0=time[section.start] - step / 2,
                x1=time[stop] + step / 2,
                fillcolor="rgba({}, {}, {}, 0.08)".format(*palette.hex_to_rgb(palette.VESSEL)),
                line={"color": palette.VESSEL, "width": 1, "dash": "dot"},
                layer="below",
                row=row,
                col=1,
                exclude_empty_subplots=False,
                **label,
            )
    if result.band is not None:
        fig.add_hrect(
            y0=result.band[0] * scale,
            y1=result.band[1] * scale,
            fillcolor=palette.FLAG_COLORS[filtering.OUTSIDE_BAND][0],
            opacity=0.14,
            line_width=0,
            layer="below",
            row=1,
            col=1,
            exclude_empty_subplots=False,
        )
    if diameter_range is not None:
        for limit in diameter_range:
            fig.add_hline(
                y=limit * scale,
                line={"color": palette.FLAG_COLORS[filtering.OUT_OF_RANGE][0], "dash": "dash"},
                row=1,
                col=1,
                exclude_empty_subplots=False,
            )

    fig.add_trace(
        go.Scatter(
            x=time,
            y=raw * scale,
            name="Raw",
            mode="lines",
            line={"color": palette.RAW, "width": 1.2},
        ),
        row=1,
        col=1,
    )
    for flag in filtering.FLAGS:
        mask = flags == flag
        count = int(mask.sum())
        if not count:
            continue
        color = palette.FLAG_COLORS[flag][0]
        if flag in _SHADED_FLAGS:
            # Legend-only entry describing the shaded spans.
            trace = go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"color": color, "symbol": "square", "size": 11},
            )
        else:
            trace = go.Scatter(
                x=time[mask],
                y=raw[mask] * scale,
                mode="markers",
                marker={
                    "color": color,
                    "symbol": _MARKER_SYMBOLS[flag],
                    "size": 9,
                    "line": {"width": 1.5, "color": color},
                },
            )
        trace.name = f"{flag.capitalize()} ({count})"
        fig.add_trace(trace, row=1, col=1)

    n = len(result.filtered)
    filtered_row = rows
    fig.add_trace(
        go.Scatter(
            x=time[:n],
            y=result.filtered * scale,
            name="Filtered",
            mode="lines",
            line={"color": palette.VESSEL, "width": 2.5},
        ),
        row=filtered_row,
        col=1,
    )
    if bandpassed is not None:
        fig.add_trace(
            go.Scatter(
                x=time[: len(bandpassed)],
                y=bandpassed * scale,
                name="Band-passed",
                mode="lines",
                line={"color": palette.BANDPASS, "width": 2},
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=0, line={"color": palette.RAW, "width": 1, "dash": "dot"}, row=2, col=1)
        fig.update_yaxes(title_text=f"Band-passed ({unit})", row=2, col=1)

    fig.update_yaxes(title_text=f"Raw ({unit})", row=1, col=1)
    fig.update_yaxes(title_text=f"Filtered ({unit})", row=filtered_row, col=1)
    fig.update_xaxes(title_text=time_label, row=rows, col=1)
    fig.update_layout(
        height=540 if rows == 2 else 650,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        hovermode="x unified",
    )
    return fig
