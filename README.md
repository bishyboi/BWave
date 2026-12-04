# BWave

<p align="center">
  <a href="https://github.com/bishyboi/BWave/releases/latest/download/BWave.exe">
    <img src="https://img.shields.io/badge/Download-BWave.exe%20for%20Windows-0f8f82?style=for-the-badge&logo=windows&logoColor=white" alt="Download BWave.exe for Windows">
  </a>
  <br>
  <sub>Windows 10/11 (64-bit) · no installation or Python needed ·
  <a href="https://github.com/bishyboi/BWave/releases/latest">release notes</a> ·
  <a href="https://github.com/bishyboi/BWave/releases">all versions</a></sub>
</p>

BWave measures the **brachial artery diameter** in every frame of an ultrasound video.
You calibrate the depth scale, frame a straight segment of the artery, and BWave detects
both vessel walls in every frame, fits two parallel lines to them, and reports the
distance between them in pixels and centimetres. Outlier filters, review charts and
per-section fixes help you clean up the trace before exporting it to `.npz` / `.mat`.

Version 1.0.0 replaces the original single-file `bwave.py` command-line script with a
browser-based Streamlit app and a tested Python package. See
[Changes from the previous version](#changes-from-the-previous-version) for every change.

**Paper:** Pramanik B, Veith D, Fernandez KA, Asp AJ, Solinsky R. *A translational
open-source flow mediated dilation assessment tool with improved automated edge
detection.* medRxiv (2025). <https://doi.org/10.1101/2025.03.18.25324231>
([full text](https://www.medrxiv.org/content/10.1101/2025.03.18.25324231v1)) — see
[Citation](#citation).

---

## Contents

- [Quick start (Windows executable)](#quick-start-windows-executable)
- [Using BWave](#using-bwave)
- [How the measurement works](#how-the-measurement-works)
- [Filters](#filters)
- [Output files](#output-files)
- [Running from source](#running-from-source)
- [Building the executable](#building-the-executable)
- [Project layout](#project-layout)
- [Changes from the previous version](#changes-from-the-previous-version)
- [Citation](#citation)

---

## Quick start (Windows executable)

1. **[Download BWave.exe](https://github.com/bishyboi/BWave/releases/latest/download/BWave.exe)**
   (~180 MB, latest version). Python is **not** required: the interpreter and every
   dependency (Streamlit, NumPy, OpenCV, scikit-image, SciPy, pandas, Plotly, Altair) are
   bundled. If your browser warns that the file is uncommon, choose **Keep**.
2. Double-click `BWave.exe`. A console window opens and, after a few seconds, the app opens
   in your default browser (usually at <http://localhost:8501>). If the browser does not
   open, copy the **Local URL** shown in the console.
3. Close the console window (or press `Ctrl+C` in it) to stop BWave.

Notes:

- The first launch is slower (roughly 10–60 s) because the executable unpacks itself to a
  temporary folder and antivirus software may scan it. Later launches are faster.
- Windows SmartScreen may warn about an unsigned app; choose **More info → Run anyway**.
- Relative paths typed into the app (the *Local folder* source and the export *Output
  folder*) are relative to the folder you launched `BWave.exe` from.
- Extra Streamlit options can be passed on the command line, e.g.
  `BWave.exe --server.port 8600`.
- Everything runs locally; usage statistics are disabled.

---

## Using BWave

### 1. Select a video (sidebar)

- **Upload**: drag in a video (`.avi`, `.mp4`, `.mov`, `.mkv`, `.wmv`, up to 2 GB). The
  upload is copied to a temporary folder (`%TEMP%\bwave_uploads`) because OpenCV reads
  from a file path; the previous upload of the session is deleted.
- **Local folder**: type a folder path (default `raw_video`) and pick a video from it.

The sidebar then shows the resolution, frame count, frame rate and duration, and a
**Reference frame** slider that chooses the frame used for calibrating and framing.

### 2. Calibrate tab

Draw the **amber** box over a known length of the on-screen depth scale and enter that
length in **Scale length (cm)**. BWave shows the box height in pixels and the resulting
**cm per pixel** (`scale length / box height`).

### 3. Vessel region tab

Draw the **pink** box over a straight segment of the artery with both walls inside it. The
preview on the right shows the analysis for the reference frame: the contrast-enhanced
region, all detected edges (sky blue), the two selected vessel walls (pink) and the fitted
parallel wall lines (lime, dashed), plus the diameter in px and cm. A warning appears when
fewer than two walls are detected.

Box editing (both tabs and the section dialog):

- Drag outside the box to draw a new one, inside it to move it, or its edges/corners to
  resize. A magnifier follows the cursor for pixel-accurate placement.
- Arrow keys nudge the box by 1 px (Shift: 10 px).
- **Exact coordinates** lets you type X, Y, width and height.

### 4. Results tab

- **Measure all frames** (shortcut **M**) measures every frame with a progress bar. After
  a run the button becomes **Re-measure**; an orange badge warns when the vessel region
  has changed since the last run.
- **Units** switches all values between cm and px.
- Metrics: mean and median filtered diameter, frames kept, and cm per pixel.
- **Review chart** (Plotly, zoomable):
  - top panel: the raw diameter with every removed frame marked by reason; missing and
    truncated stretches shaded; the outlier band and diameter-range limits drawn;
  - optional middle panel: the band-pass filtered view;
  - bottom panel: the filtered diameter;
  - frame ranges measured with their own ROI (sections) are outlined on every panel.
- **Right-click the chart** for:
  - *Inspect frame*: the analysis view of that frame, the recorded diameter, its filter
    flag and the ROI used, with **Previous/Next** buttons (←/→ keys);
  - *Fix a section around frame N*;
  - *Fix all frames in view* (available after zooming in).
- **Flag summary**: coloured counts per removal reason and an expandable table of every
  flagged frame.
- **Missing-frame prompts**: each stretch of 3+ consecutive frames without a measurement
  gets a **Draw new ROI** button (up to five are listed).
- **Fix a section**: choose an inclusive frame range, draw a different vessel ROI on a
  preview frame from that range (with a chart of the current raw trace for the range),
  and **Measure** re-measures only those frames. Sections are listed under the chart with
  **Edit** and **Remove** (removing re-measures with the main region). Overlapping sections
  are trimmed or split so every frame belongs to at most one section, and sections are
  re-applied automatically when you press **Re-measure**.
- **Filter panel** (right): see [Filters](#filters). Values apply live; **Reset** restores
  the defaults.
- **Export** (popover): set the file name and subject ID, then download `.npz` / `.mat`
  directly, or **Save both** into `<Output folder>/<Subject ID>/` (default output folder
  `bloodflow_data`).

---

## How the measurement works

For each frame (`bwave/processing`):

1. **Crop** the vessel ROI and **enhance**: grayscale → histogram equalization →
   bilateral filter (d = 9, σ = 75/75). The crop is transposed so the walls run along rows.
2. **Segment**: Sobel edges + multi-Otsu thresholds seed a watershed into lumen (dark) and
   tissue (bright), smoothed with morphological closing and opening. If fewer than three
   lumen regions are found, a single Otsu threshold is used instead. The inner boundaries
   between regions are the wall candidates.
3. **Select walls**: connected boundaries (8-connectivity) longer than ~90 % of the ROI
   width are candidates; if more than two remain, the two straightest (lowest RMS distance
   from their best-fit line) are kept. Fewer than two → the frame is *missing* (NaN).
4. **Fit**: a least-squares pair of parallel lines sharing one slope; the diameter is the
   perpendicular distance between them, `|b₁ − b₂| / √(1 + m²)`. Steep walls are fitted
   with rows and columns swapped so the fit stays well conditioned.
5. Diameter in cm = diameter in px × cm per pixel.

Frames that cannot be segmented at all (e.g. blank frames) are recorded as missing instead
of stopping the run.

---

## Filters

All filters are **off by default**, so no frame is removed until you enable a stage. Each
removed frame is labelled with the first stage that removed it.

| Stage | Flag | What it removes | Settings |
|---|---|---|---|
| *(always)* | Missing | Frames with no measurement | — |
| Diameter range | Out of range | Values outside an allowed min–max | Range slider (in the current unit) |
| Prominent peaks | Prominent peak | Peaks/dips more prominent than a limit, across their width at half prominence | Max prominence (default 1.5 × the 5–95th percentile spread), max peak width (default 10 frames; 0 = any) |
| Spike removal | Spike / Spike neighbour | Samples whose 2nd-order Butterworth high-pass component exceeds k × std, plus padding frames on each side; the first/last 30 frames are ignored to avoid filter ringing | Cutoff (normalized, 0.05), threshold (0.9 × std), padding (1 frame) |
| Outlier band | Outside band | Frames outside median ± k × std | Half-width (2 × std) |
| Truncate recording | Truncated | Every frame after the chosen last frame | Last frame to keep |
| Rolling median smoothing | — | Smooths the filtered series (window = 1/50 of the length) | — |
| Band-pass filtered view | — | **View only**: zero-phase Butterworth band-pass of the filtered series in an extra panel; metrics and exports are unchanged | Pass band in Hz (default 0.5–5 Hz, capped below Nyquist) |

Enabling *Spike removal* and *Outlier band* with their default settings reproduces the
filtering that the old script always applied.

---

## Output files

Both formats contain the **raw, unfiltered** per-frame diameters, so filtering can be
redone later. Key names match files written by the original script.

| Key | Contents |
|---|---|
| `diameters` | Raw diameter per frame in **pixels** (NaN = missing) |
| `roi` | Main vessel ROI as `[x, y, width, height]` (same layout as `cv2.selectROI`) |
| `px_to_cm` | Calibration in **cm per pixel** |
| `roi_sections` | *(only when sections exist)* one row per section: `[start, stop, x, y, width, height]`, `stop` exclusive |

```python
import numpy as np
data = np.load("bloodflow_data/ASCI004/recording.npz")
diameter_cm = data["diameters"] * data["px_to_cm"]
```

```matlab
data = load('bloodflow_data/ASCI004/recording.mat');
diameter_cm = data.diameters * data.px_to_cm;
```

---

## Running from source

Requires Python 3.11+ (tested with 3.13).

```powershell
.\scripts\setup_venv.ps1          # runtime deps; add -Dev for tests, lint and notebooks
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

On macOS/Linux use `./scripts/setup_venv.sh` and `source .venv/bin/activate`.

Development:

```powershell
pytest          # unit, I/O and Streamlit AppTest tests
ruff check .    # lint
```

---

## Building the executable

```powershell
.\scripts\build_exe.ps1           # optional: -Python 3.13
```

The script creates a separate `.venv-build` containing only `requirements.txt` plus
PyInstaller (so notebook and test tooling stay out of the executable) and runs
`pyinstaller --clean bwave.spec`. The result is a single file, `dist\BWave.exe` (~180 MB).

How the build fits together:

- `bwave_launcher.py` is the executable's entry point. It runs the bundled `app.py`
  through Streamlit's CLI with `global.developmentMode=false` (required for frozen apps),
  the file watcher disabled, usage statistics off and a minimal toolbar.
- `bwave.spec` bundles `app.py` and `.streamlit/config.toml` (theme and 2 GB upload
  limit — Streamlit reads the config that sits next to the main script), collects the
  `bwave` package as hidden imports (Streamlit executes `app.py` at runtime, so PyInstaller
  cannot see its imports), collects data files of Streamlit, Altair, Plotly, scikit-image
  and jsonschema-specifications, and copies package metadata that Streamlit queries.

Build outputs (`build/`, `dist/`, `.venv-build/`) are git-ignored.

---

## Project layout

```
app.py                     Streamlit entry point (sidebar, tabs)
bwave_launcher.py          Entry point of the standalone executable
bwave.spec                 PyInstaller build specification
bwave/
  models.py                Roi, RoiSection, FilterParams, section helpers
  io/video.py              Video info, frame reading, whole-video / range / section measurement
  io/export.py             .npz / .mat serialization and safe saving
  processing/preprocessing.py  Contrast enhancement and watershed wall segmentation
  processing/diameter.py   Wall selection, parallel-line fit, per-frame analysis
  processing/filtering.py  Outlier stages with per-frame flags, band-pass, missing runs
  ui/sections.py           Calibrate / Vessel region / Results tabs and dialogs
  ui/roi.py                Interactive ROI selector component (magnifier, keyboard nudge)
  ui/context_menu.py       Right-click menu for the review chart
  ui/plots.py              Plotly figures (frame + ROIs, analysis view, review chart)
  ui/widgets.py            Filter panel
  ui/sources.py            Upload / local-folder video selection
  ui/palette.py            Shared colour meanings
.streamlit/config.toml     Dark theme, 2 GB upload limit, usage stats off
scripts/                   setup_venv.ps1 / .sh, build_exe.ps1
tests/                     pytest suite (42 tests)
bwave_walkthrough.ipynb, bwave_filtering_fmd_walkthrough.ipynb   Method walkthroughs (unchanged)
```

`peak_detection.py` in the repository root is not part of BWave: it imports modules
(`pages`, `utils`) that do not exist in this project, is not used by the app and is not
included in the executable.

---

## Changes from the previous version

The previous version (commit `fad56a0`) consisted of `bwave.py` — an interactive
command-line script — and the two walkthrough notebooks. Everything below is relative to
that script. The notebooks are unchanged.

### Application and workflow

- **Command-line script → browser app.** `bwave.py` is removed. The Streamlit app
  (`app.py`) replaces OpenCV `selectROI` windows, console `input()` prompts and key
  presses (Enter/R/other) with a sidebar and **Calibrate**, **Vessel region** and
  **Results** tabs.
- **Video selection.** The old video was hard-coded in `main()`
  (`raw_video/ASCI004 - post-occ  long diam 20200911125234597.avi`, `.avi` only) and
  editing the source was needed to change it. Videos can now be uploaded (up to 2 GB) or
  picked from any folder, in `.avi`, `.mp4`, `.mov`, `.mkv` or `.wmv`. The *redo* path of
  the old loop also re-opened `raw_video/…` regardless of the `folder` variable; that
  inconsistency is gone.
- **Reference frame choice.** Calibration and framing previously always used frame 0; any
  frame can now be chosen.
- **Video information** (resolution, frame count, fps, duration) is shown; frame times in
  seconds are used throughout.
- **Calibration.** Previously: draw a box in an OpenCV window and type the length into the
  console. Now: interactive amber box with live box height and cm/px readout, editable
  length, magnifier, keyboard nudging and exact coordinates. The formula is unchanged
  (`cm / box height`).
- **Vessel region preview.** Previously a matplotlib window showed the binary wall image
  and fitted lines, and the diameter was printed. Now a live overlay shows the enhanced
  region, all edges, the selected walls and fitted lines, and the diameter in px and cm
  updates as the box is moved.
- **Measuring.** Progress bar instead of printing every frame; keyboard shortcut **M**;
  stale-region warning; units switch between cm and px.
- **Results review** (all new): interactive Plotly chart annotated with why each frame was
  removed, flag counts and flagged-frame table, frame inspector with previous/next
  stepping, right-click context menu, and prompts for stretches of missing frames.
  Previously a single seaborn plot of raw vs. filtered data plus printed mean/median.
- **Per-section ROI fixes** (new): frame ranges that measured badly can be re-measured
  with their own ROI without re-processing the whole video; sections can be edited and
  removed, are outlined on the charts, are re-applied on re-measure, and are exported.
- **Redo.** Previously answering `y` to "Redo ROI" restarted the whole measurement. Any
  setting can now be changed at any time; the main region is re-measured on demand and
  sections re-measure only their frames.
- **Theme.** Dark theme with a consistent colour per meaning (amber = scale, pink = vessel,
  lime = fitted walls, red = rejected, …).

### Measurement algorithm

The pipeline (equalize → bilateral filter → Sobel/multi-Otsu watershed → wall selection →
shared-slope parallel-line fit) and its parameters are kept. Fixes and changes:

- **NumPy 2 compatibility.** The old script used `np.NaN`, which no longer exists in
  NumPy 2, so it crashed whenever a frame had fewer than two walls and every time the
  filter ran. Now `np.nan`.
- **Python version compatibility.** The old script's f-strings nested double quotes
  (`f"{diameter["diameter"]...}"`), a syntax error before Python 3.12. The package now
  runs on Python 3.11+.
- **Blank or low-contrast frames** made `threshold_multiotsu` raise and aborted the entire
  run; such frames are now recorded as missing (NaN) and measuring continues.
- **Multi-Otsu fallback.** The old fallback re-used the multi-Otsu marker array without
  clearing it, so pixels exactly at the Otsu threshold kept stale markers. Fresh markers
  are now created for each watershed.
- **Choosing the two straightest walls** when more than two candidates exist:
  - residuals were stored in an integer array (`np.empty_like` of the label array), so
    they were truncated; they are now floats;
  - residuals were raw sums of squares, which favoured short boundaries; they are now RMS
    distances normalised by point count;
  - the line was always regressed one way, which is ill-conditioned for steep boundaries;
    it now regresses along the dominant direction;
  - degenerate fits (e.g. a single point) no longer break the ranking.
- **Steep walls.** The parallel-line fit now swaps axes for steep walls (`row_major`),
  instead of fitting a nearly vertical line as `y = m·x + b`.
- **Frame count.** The old array was sized from the container's frame count with
  `np.empty`, leaving garbage values when fewer frames were readable and failing when more
  were. Frames are now appended as read, so the result always matches the frames decoded.
- **Diagnostics.** Each frame's analysis (enhanced image, boundaries, walls, fit) is
  available for inspection instead of only a debug plot.
- Leftover `global test_num` removed; video handles are always released (context
  manager), and unreadable videos produce an error message instead of `exit()`.

### Filtering

The old `filter_diameter` always ran a fixed chain (spline NaN fill → high-pass spike
removal with ±1 neighbours and 30-frame edge guard → median ± 2·std band) and printed the
NaN percentage. Now:

- **Opt-in and configurable.** Every stage has a checkbox, and the high-pass cutoff, spike
  threshold, neighbour padding and band width are editable in the app (filter order and
  edge guard are `FilterParams` fields). With all stages off no frame is removed; enabling
  *Spike removal* + *Outlier band* with default settings reproduces the old chain.
- **New stages:** diameter range (gross min/max) and prominent peak/dip removal with
  optional maximum width.
- **Per-frame flags** record why each frame was removed (missing, out of range, prominent
  peak, spike, spike neighbour, outside band, truncated).
- **Band-pass view** (zero-phase Butterworth, in Hz using the video's fps) for visualising
  pulsatility; view only.
- **Bug fixes:**
  - the spline NaN fill modified its input in place; it now works on a copy;
  - it failed with an obscure SciPy error with fewer than 4 valid samples; it now raises a
    clear error that the app displays;
  - the rolling-median window was `len // 50`, which is 0 (an error) for recordings under
    50 frames; it is now at least 1;
  - the filtered series stays frame-aligned (removed frames are NaN).
- **Truncation and smoothing** (`cutoff_frame`, rolling median) are available in the UI;
  previously they were function arguments the script never set.

### Export

- **Correct file extension.** The old script wrote `np.savez` (zip) data to a file named
  `.npy`; files are now written as `.npz`. Rename old `.npy` files to `.npz` (or open them
  with `np.load`, which detects the format).
- **Same keys** (`diameters`, `roi`, `px_to_cm`) and the same raw pixel diameters, so
  existing analysis code keeps working. New optional `roi_sections` key.
- **Download buttons** for `.npz` and `.mat`, plus **Save both** to a folder.
- **Subject folder.** Previously the first 7 characters of the file name; now the first
  word of the file name by default, and editable.
- **Safe names.** File and subject names are sanitised and cannot escape the output folder.
- Saving was previously a yes/no prompt after the plot window closed; it can now be done
  any time, as often as needed.

### Code structure, tooling and distribution

- **Package.** The single script is split into `bwave.models`, `bwave.io`,
  `bwave.processing` and `bwave.ui` with type hints and docstrings; plotting
  (matplotlib/seaborn) is no longer mixed into the processing code.
- **Dependencies.** `requirements.txt` (runtime) and `requirements-dev.txt` (tests, lint,
  notebooks) replace undocumented imports. Runtime no longer needs matplotlib or seaborn;
  it adds Streamlit, Plotly and Altair.
- **Tests.** 42 pytest tests covering segmentation and wall fitting, filtering stages and
  flags, band-pass, I/O round trips, section handling, plots and the Streamlit app
  (AppTest).
- **Tooling.** `pyproject.toml` (project metadata, pytest and ruff config), setup scripts
  for Windows and macOS/Linux, and `.gitignore` for environments, caches, data and build
  output.
- **Performance.** Video info and frames are cached between interactions.
- **Standalone executable.** `BWave.exe` bundles Python and all dependencies so the app
  runs without installing anything (`bwave_launcher.py`, `bwave.spec`,
  `scripts/build_exe.ps1`).

---

## Citation

If you use BWave in your research, please cite:

> Pramanik B, Veith D, Fernandez KA, Asp AJ, Solinsky R. A translational open-source flow
> mediated dilation assessment tool with improved automated edge detection. *medRxiv*.
> 2025. doi:[10.1101/2025.03.18.25324231](https://doi.org/10.1101/2025.03.18.25324231)

```bibtex
@article{pramanik2025bwave,
  title   = {A translational open-source flow mediated dilation assessment tool with improved automated edge detection},
  author  = {Pramanik, B. and Veith, D. and Fernandez, K. A. and Asp, A. J. and Solinsky, R.},
  journal = {medRxiv},
  year    = {2025},
  doi     = {10.1101/2025.03.18.25324231},
  url     = {https://www.medrxiv.org/content/10.1101/2025.03.18.25324231v1}
}
```
