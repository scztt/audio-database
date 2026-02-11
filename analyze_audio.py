"""Legacy shim — use `audio-db` or `python -m audiodb` instead.

This file is kept for backwards compatibility. All functionality
has moved to the `audiodb` package.
"""

import sys
import warnings

warnings.warn(
    "analyze_audio.py is deprecated. Use `audio-db` or `python -m audiodb` instead.",
    DeprecationWarning,
    stacklevel=2,
)

from audiodb.cli import app

if __name__ == '__main__':
    app()
