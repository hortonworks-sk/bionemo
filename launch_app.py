#!/usr/bin/env python
"""Launch the Streamlit app for a Cloudera AI Application.

CAI gives an Application a port in ``CDSW_APP_PORT`` and proxies to it, so the
server must bind to ``127.0.0.1`` on exactly that port. Set this file as the
Application's script.

Locally, ``CDSW_APP_PORT`` is unset and it falls back to 8501, so the same
command works on a laptop:

    python launch_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_PORT = 8501
APP = Path(__file__).parent / "app.py"


def main() -> int:
    port = os.environ.get("CDSW_APP_PORT", str(DEFAULT_PORT))
    address = os.environ.get("CDSW_APP_ADDRESS", "127.0.0.1")

    argv = [
        "streamlit",
        "run",
        str(APP),
        "--server.port", str(port),
        "--server.address", address,
        # CAI proxies the app; without these, Streamlit's own CORS/XSRF checks
        # and usage prompt get in the way of the embedded iframe.
        "--server.headless", "true",
        "--server.enableCORS", "false",
        "--server.enableXsrfProtection", "false",
        "--browser.gatherUsageStats", "false",
    ]

    print(f"Starting Streamlit on {address}:{port}", flush=True)

    from streamlit.web import cli as stcli

    sys.argv = argv
    return int(stcli.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
