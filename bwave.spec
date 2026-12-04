# PyInstaller spec for the standalone BWave executable.
# Build with:  .\scripts\build_exe.ps1   (or: pyinstaller --noconfirm --clean bwave.spec)
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

datas = [
    ("app.py", "."),
    # Script-level Streamlit config (theme, upload limit), read from next to app.py.
    (".streamlit/config.toml", ".streamlit"),
]
binaries = []
# app.py is executed by Streamlit at runtime, so PyInstaller cannot see its imports;
# collecting the bwave package pulls in everything it depends on.
hiddenimports = collect_submodules("bwave")

# Packages that ship static assets, JSON schemas or lazy-loader stubs.
for package in ("streamlit", "altair", "plotly", "skimage", "jsonschema_specifications"):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

# Streamlit and friends query installed package versions via importlib.metadata.
for package in (
    "streamlit",
    "altair",
    "plotly",
    "pandas",
    "numpy",
    "pyarrow",
    "scikit-image",
    "scipy",
    "opencv-python-headless",
):
    datas += copy_metadata(package)

a = Analysis(
    ["bwave_launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Notebook and test tooling is not needed by the app.
    excludes=["tkinter", "matplotlib", "seaborn", "IPython", "ipykernel", "jupyter", "pytest"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="BWave",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    # Keep the console: it shows the app URL and closing it stops the server.
    console=True,
    disable_windowed_traceback=False,
)
