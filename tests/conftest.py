"""Pytest configuration: make the package importable and share fixtures."""

import os
import sys

# Allow running tests without installing the package (src layout).
_SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fixtures import tmp_db  # noqa: E402,F401  (re-exported fixture)
