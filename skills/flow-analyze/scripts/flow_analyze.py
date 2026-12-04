#!/usr/bin/env python3
"""Entry point for the flow-analyze package when run from a checkout."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flow_analyze.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
