#!/usr/bin/env python3
from __future__ import annotations

import runpy
from pathlib import Path


REAL_SCRIPT = Path(__file__).resolve().parents[2] / "PRPROJ-READER" / "tool_calls_to_ae_jsx.py"


if __name__ == "__main__":
    runpy.run_path(str(REAL_SCRIPT), run_name="__main__")
