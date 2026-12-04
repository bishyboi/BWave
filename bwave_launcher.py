"""Entry point for the standalone BWave executable built with PyInstaller.

Starts the bundled Streamlit app and opens it in the default browser. Also works
unfrozen:  python bwave_launcher.py
"""

from __future__ import annotations

import sys
from pathlib import Path


def _bundle_dir() -> Path:
    # PyInstaller unpacks data files to sys._MEIPASS; unfrozen, use this file's folder.
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def main() -> int:
    from streamlit.web import cli

    app = _bundle_dir() / "app.py"
    sys.argv = [
        "streamlit",
        "run",
        str(app),
        # Frozen builds are not in site-packages, which Streamlit would mistake for a
        # development checkout and try to proxy a frontend dev server.
        "--global.developmentMode=false",
        "--server.headless=false",
        "--server.fileWatcherType=none",
        "--server.runOnSave=false",
        "--browser.gatherUsageStats=false",
        # Hide developer-only toolbar items such as "Deploy".
        "--client.toolbarMode=minimal",
        *sys.argv[1:],
    ]
    return cli.main()


if __name__ == "__main__":
    sys.exit(main())
