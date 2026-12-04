"""One color per meaning, shared by the selectors, previews and charts.

Hues are spread around the wheel so they stay distinguishable on grayscale
ultrasound frames and on the dark app theme.
"""

SCALE = "#fbbf24"  # amber: reference-scale selection
VESSEL = "#f472b6"  # pink: vessel selection, detected walls, filtered diameter
FIT = "#a3e635"  # lime: fitted wall lines
EDGES = "#38bdf8"  # sky: all detected edges (context only)
RAW = "#94a3b8"  # slate: raw, unfiltered diameter
BANDPASS = "#5eead4"  # light teal: band-passed view of the filtered diameter
REJECTED = "#f87171"  # red: frames removed by the filter

# Why a frame was removed. Each pairs a chart color with the matching Streamlit
# theme color name (set to the same hex in .streamlit/config.toml) for badges.
FLAG_COLORS = {
    "missing": ("#64748b", "gray"),
    "out of range": ("#fb923c", "orange"),
    "prominent peak": ("#a78bfa", "violet"),
    "spike": (REJECTED, "red"),
    "spike neighbour": ("#fca5a5", "red"),
    "outside band": ("#60a5fa", "blue"),
    "truncated": ("#475569", "gray"),
}


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
