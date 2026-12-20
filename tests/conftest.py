"""Pytest setup: make the project importable and activate stubs if needed."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests.fakes  # noqa: E402,F401  (installs stand-ins for missing modules)
