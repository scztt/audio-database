"""Legacy shim — use `audio-db run-server` or `python -m audiodb run-server` instead.

This file is kept for backwards compatibility. All functionality
has moved to the `audiodb` package.
"""

import sys
import warnings

warnings.warn(
    "osc_server.py is deprecated. Use `audio-db run-server` instead.",
    DeprecationWarning,
    stacklevel=2,
)

from audiodb.cli import app

if __name__ == '__main__':
    sys.argv = [sys.argv[0], 'run-server'] + sys.argv[1:]
    app()
